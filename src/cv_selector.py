"""
Smart CV selection using:
- Full CV text analysis (LLM-extracted skills, projects, experience)
- Query expansion (structured job requirements)
- Skill overlap scoring
- Language matching
"""
from pathlib import Path

import yaml

from src.cv_reader import extract_text, extract_all_cvs, deep_analyze_cv, deep_analyze_all_cvs
from src.query_expander import expand_job_posting, compute_skill_overlap

ROLES = [
    "ai dev",
    "web dev",
    "full stack",
    "backend",
    "frontend",
    "software engineer",
    "data science",
    "data engineering",
    "mlops",
    "devops",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CVS_DIR = PROJECT_ROOT / "cvs"


def _list_cv_files() -> list[Path]:
    if not CVS_DIR.exists():
        return []
    files = []
    for p in CVS_DIR.iterdir():
        if p.is_file() and p.suffix.lower() == ".pdf":
            try:
                p.resolve().relative_to(CVS_DIR.resolve())
            except ValueError:
                continue
            files.append(p)
    return sorted(files)


def _load_cv_metadata() -> dict:
    config_path = PROJECT_ROOT / "config.yaml"
    if not config_path.exists():
        return {}
    try:
        with open(config_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data.get("cvs") or {}
    except (yaml.YAMLError, IOError):
        return {}


def _detect_language(text: str) -> str:
    fr_markers = [
        "exp\u00e9rience", "comp\u00e9tences", "formation", "projet",
        "d\u00e9veloppeur", "ing\u00e9nieur", "actuellement", "responsable",
        "r\u00e9alisation", "objectif", "poste", "dipl\u00f4me",
    ]
    lower = text.lower()
    fr_count = sum(1 for m in fr_markers if m in lower)
    return "fr" if fr_count >= 2 else "en"


def select_cv(job_posting: str, role: str) -> tuple[Path | None, str, dict]:
    """
    Select the best CV for a job posting.
    Uses: query expansion + deep CV analysis + skill overlap + LLM ranking.
    Returns (cv_path, reason, details_dict).
    """
    from src.llm import call_llm, has_llm

    candidates = _list_cv_files()
    if not candidates:
        return None, "No CVs found in cvs/", {}
    if len(candidates) == 1:
        return candidates[0], "Only one CV available", {}

    job_reqs = expand_job_posting(job_posting)
    post_lang = job_reqs.get("language", "en")
    metadata = _load_cv_metadata()
    all_analyses = deep_analyze_all_cvs()
    all_text = extract_all_cvs()

    scored: list[tuple[float, Path, str, dict]] = []

    for p in candidates:
        fname = p.name
        analysis = all_analyses.get(fname, {})
        text = all_text.get(fname, "")
        meta = metadata.get(fname, {})
        score = 0.0
        reasons = []

        # 1. Language match (high weight)
        cv_lang = meta.get("language") or _detect_language(text) if text else "en"
        if cv_lang == post_lang:
            score += 30
            reasons.append(f"language match ({cv_lang})")

        # 2. Skill overlap (highest weight)
        overlap = compute_skill_overlap(job_reqs, analysis)
        ratio = overlap.get("match_ratio", 0)
        score += ratio * 50
        matched_count = len(overlap.get("matched", []))
        if matched_count:
            reasons.append(f"{matched_count} skills matched ({', '.join(overlap['matched'][:5])})")

        # 3. Domain match from metadata
        cv_domain = meta.get("domain", "").lower()
        if role.lower() in cv_domain:
            score += 10
            reasons.append(f"domain match ({cv_domain})")

        # 4. Role keywords in full CV text
        role_words = role.lower().split()
        text_lower = text.lower()
        kw_hits = sum(1 for w in role_words if w in text_lower)
        score += kw_hits * 2

        # 5. Relevant projects
        project_count = len(analysis.get("projects", []))
        if project_count:
            score += min(project_count, 3) * 2
            reasons.append(f"{project_count} projects found")

        details = {
            "language": cv_lang,
            "skill_overlap": overlap,
            "score": round(score, 1),
            "reasons": reasons,
            "analysis_summary": analysis.get("summary", ""),
        }
        scored.append((score, p, "; ".join(reasons) if reasons else "No specific match", details))

    scored.sort(key=lambda x: -x[0])

    if has_llm() and len(scored) >= 2 and scored[0][0] - scored[1][0] < 10:
        # Close scores: ask LLM to break the tie
        top2 = scored[:2]
        try:
            winner_path, winner_reason, winner_details = _llm_tiebreak(
                job_posting, role, top2, all_text, all_analyses
            )
            if winner_path:
                return winner_path, winner_reason, winner_details
        except Exception:
            pass

    best = scored[0]
    return best[1], best[2], best[3]


def _llm_tiebreak(
    job_posting: str,
    role: str,
    top2: list,
    all_text: dict,
    all_analyses: dict,
) -> tuple[Path | None, str, dict]:
    from src.llm import call_llm

    summaries = []
    for _, p, _, details in top2:
        fname = p.name
        analysis = all_analyses.get(fname, {})
        text = all_text.get(fname, "")
        summaries.append(
            f"**{fname}** (score: {details['score']}):\n"
            f"  Summary: {analysis.get('summary', 'N/A')}\n"
            f"  Skills: {', '.join(analysis.get('skills', []) + analysis.get('technologies', []))}\n"
            f"  Projects: {len(analysis.get('projects', []))}\n"
            f"  Full text (first 1500 chars): {text[:1500]}"
        )

    system = (
        "You are choosing between two CVs for a job application. "
        "Pick the one that best matches the job posting. Consider skills, experience, projects, and language.\n\n"
        "Reply with EXACTLY:\n"
        "FILENAME: <exact filename>\n"
        "REASON: <one sentence>"
    )
    user_msg = (
        f"Role: {role}\n\n"
        f"Job posting:\n---\n{job_posting[:2000]}\n---\n\n"
        f"CV 1:\n{summaries[0]}\n\nCV 2:\n{summaries[1]}"
    )

    raw = call_llm(system, user_msg, temperature=0.1)
    filename = None
    reason = "LLM tiebreak"
    for line in raw.strip().split("\n"):
        line = line.strip()
        if line.upper().startswith("FILENAME:"):
            filename = line.split(":", 1)[1].strip().strip("*").strip()
        elif line.upper().startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()

    for _, p, _, details in top2:
        if p.name == filename or (filename and filename.lower() in p.name.lower()):
            details["reasons"].append(f"LLM tiebreak: {reason}")
            return p, reason, details

    return None, "", {}


def get_cv_path_for_role(role: str, job_posting: str = "") -> tuple[Path | None, str, dict]:
    """
    Return (cv_path, reason, details) for the given role and job posting.
    """
    candidates = _list_cv_files()
    if not candidates:
        return None, "No CVs in cvs/", {}
    if len(candidates) == 1:
        return candidates[0], "Only one CV available", {}
    if not job_posting:
        return candidates[0], "No job posting to compare", {}
    return select_cv(job_posting, role)


def list_available_cvs() -> list[str]:
    return [p.name for p in _list_cv_files()]
