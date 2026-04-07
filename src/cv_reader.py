"""
CV reading and deep analysis.
- Extracts full text from PDFs (pdfplumber)
- LLM-based deep analysis: skills, projects, experience, education, languages
- Caches analysis results to disk so we don't re-analyze on every run
"""
import functools
import json
import hashlib
from pathlib import Path

import pdfplumber

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CVS_DIR = PROJECT_ROOT / "cvs"
CACHE_DIR = PROJECT_ROOT / ".cache"


@functools.lru_cache(maxsize=32)
def extract_text(pdf_path: str) -> str:
    """Extract all text from a PDF. Returns empty string on failure."""
    p = Path(pdf_path)
    if not p.is_file():
        return ""
    try:
        p.resolve().relative_to(CVS_DIR.resolve())
    except ValueError:
        return ""
    try:
        pages = []
        with pdfplumber.open(p) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages.append(text.strip())
        return "\n\n".join(pages)
    except Exception:
        return ""


def extract_all_cvs() -> dict[str, str]:
    """Return {filename: extracted_text} for every PDF in cvs/."""
    if not CVS_DIR.exists():
        return {}
    result = {}
    for p in sorted(CVS_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() == ".pdf":
            try:
                p.resolve().relative_to(CVS_DIR.resolve())
            except ValueError:
                continue
            text = extract_text(str(p))
            if text:
                result[p.name] = text
    return result


def _cache_key(cv_text: str) -> str:
    return hashlib.sha256(cv_text.encode("utf-8")).hexdigest()[:16]


def _load_cached_analysis(key: str) -> dict | None:
    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / f"cv_analysis_{key}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, IOError):
            pass
    return None


def _save_cached_analysis(key: str, analysis: dict) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / f"cv_analysis_{key}.json"
    try:
        cache_file.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    except IOError:
        pass


def deep_analyze_cv(cv_text: str, filename: str = "") -> dict:
    """
    Use LLM to deeply analyze CV content and extract structured info.
    Returns dict with: skills, projects, experience, education, languages, summary.
    Uses disk cache to avoid re-analyzing the same CV.
    """
    from src.llm import call_llm, has_llm

    if not cv_text:
        return _empty_analysis()

    key = _cache_key(cv_text)
    cached = _load_cached_analysis(key)
    if cached:
        return cached

    if not has_llm():
        analysis = _regex_extract(cv_text)
        _save_cached_analysis(key, analysis)
        return analysis

    system = """You are a CV/resume parser. Extract structured information from the candidate's CV text.

Reply in EXACTLY this JSON format (no markdown, no code fences, just raw JSON):
{
  "skills": ["skill1", "skill2", ...],
  "technologies": ["tech1", "tech2", ...],
  "projects": [
    {"name": "Project Name", "description": "Brief desc", "technologies": ["tech1"]}
  ],
  "experience": [
    {"title": "Job Title", "company": "Company", "duration": "dates", "highlights": ["key achievement"]}
  ],
  "education": [
    {"degree": "Degree", "institution": "School", "year": "year"}
  ],
  "languages": ["French", "English"],
  "summary": "2-3 sentence summary of the candidate's profile and strongest areas"
}

Extract ONLY what is explicitly in the CV. Do not invent or assume anything."""

    user_msg = f"CV filename: {filename}\n\nFull CV text:\n---\n{cv_text[:4000]}\n---"

    try:
        raw = call_llm(system, user_msg, temperature=0.1)
        raw = raw.strip()
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:])
            if raw.endswith("```"):
                raw = raw[:-3]
        analysis = json.loads(raw)
        analysis.setdefault("skills", [])
        analysis.setdefault("technologies", [])
        analysis.setdefault("projects", [])
        analysis.setdefault("experience", [])
        analysis.setdefault("education", [])
        analysis.setdefault("languages", [])
        analysis.setdefault("summary", "")
        _save_cached_analysis(key, analysis)
        return analysis
    except (json.JSONDecodeError, Exception):
        analysis = _regex_extract(cv_text)
        _save_cached_analysis(key, analysis)
        return analysis


def _empty_analysis() -> dict:
    return {
        "skills": [], "technologies": [], "projects": [],
        "experience": [], "education": [], "languages": [], "summary": "",
    }


def _regex_extract(cv_text: str) -> dict:
    """Fallback: header-based extraction when no LLM available."""
    lines = cv_text.split("\n")
    skills_lines: list[str] = []
    project_lines: list[str] = []
    current_section = None

    skill_headers = {
        "skills", "competences", "comp\u00e9tences", "technologies",
        "tech stack", "technical skills", "hard skills",
    }
    project_headers = {
        "projects", "projets", "personal projects", "portfolio",
        "r\u00e9alisations", "side projects", "key projects",
    }

    for line in lines:
        stripped = line.strip().lower().rstrip(":")
        if stripped in skill_headers:
            current_section = "skills"
            continue
        if stripped in project_headers:
            current_section = "projects"
            continue
        if stripped and any(stripped.startswith(h) for h in (
            "education", "formation", "experience", "exp\u00e9rience",
            "certif", "languages", "langues", "contact", "hobbies", "interests",
        )):
            current_section = None
            continue
        if current_section == "skills" and line.strip():
            skills_lines.append(line.strip())
        elif current_section == "projects" and line.strip():
            project_lines.append(line.strip())

    return {
        "skills": [s for s in skills_lines if s],
        "technologies": [],
        "projects": [{"name": p, "description": "", "technologies": []} for p in project_lines if p],
        "experience": [],
        "education": [],
        "languages": [],
        "summary": "",
    }


def deep_analyze_all_cvs() -> dict[str, dict]:
    """Analyze all CVs in cvs/. Returns {filename: analysis_dict}."""
    all_text = extract_all_cvs()
    results = {}
    for filename, text in all_text.items():
        results[filename] = deep_analyze_cv(text, filename)
    return results


def format_analysis_for_prompt(analysis: dict) -> dict[str, str]:
    """Convert structured analysis to strings suitable for prompts."""
    skills = ", ".join(analysis.get("skills", []) + analysis.get("technologies", []))

    projects_parts = []
    for p in analysis.get("projects", []):
        if isinstance(p, dict):
            name = p.get("name", "")
            desc = p.get("description", "")
            tech = ", ".join(p.get("technologies", []))
            projects_parts.append(f"- {name}: {desc}" + (f" ({tech})" if tech else ""))
        elif isinstance(p, str):
            projects_parts.append(f"- {p}")
    projects = "\n".join(projects_parts)

    experience_parts = []
    for e in analysis.get("experience", []):
        if isinstance(e, dict):
            title = e.get("title", "")
            company = e.get("company", "")
            dur = e.get("duration", "")
            highlights = "; ".join(e.get("highlights", []))
            experience_parts.append(f"- {title} at {company} ({dur}): {highlights}")
    experience = "\n".join(experience_parts)

    return {
        "skills": skills,
        "projects": projects,
        "experience": experience,
        "summary": analysis.get("summary", ""),
    }
