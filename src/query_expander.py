"""
Query expansion: extract structured requirements from a job posting
so the CV selector and email composer can match more precisely.
"""
import json

from src.llm import call_llm, has_llm


def expand_job_posting(job_posting: str) -> dict:
    """
    Expand a job posting into structured requirements.
    Returns dict with: required_skills, nice_to_have, domain, seniority, language, key_responsibilities.
    Falls back to simple keyword extraction if no LLM.
    """
    if not has_llm():
        return _keyword_expand(job_posting)

    system = """You extract structured requirements from job postings.

Reply in EXACTLY this JSON format (no markdown, no code fences, just raw JSON):
{
  "required_skills": ["skill1", "skill2", ...],
  "nice_to_have": ["skill1", ...],
  "domain": "e.g. web development, data engineering, AI/ML",
  "seniority": "junior/mid/senior/lead",
  "language": "fr or en (language the posting is written in)",
  "key_responsibilities": ["resp1", "resp2", ...],
  "company_values": ["value1", ...],
  "tech_stack": ["tech1", "tech2", ...]
}

Extract ONLY what is explicitly stated. Do not assume or invent requirements."""

    user_msg = f"Job posting:\n---\n{job_posting.strip()[:3000]}\n---"

    try:
        raw = call_llm(system, user_msg, temperature=0.1)
        raw = raw.strip()
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:])
            if raw.endswith("```"):
                raw = raw[:-3]
        result = json.loads(raw)
        for key in ("required_skills", "nice_to_have", "key_responsibilities", "company_values", "tech_stack"):
            result.setdefault(key, [])
        result.setdefault("domain", "")
        result.setdefault("seniority", "")
        result.setdefault("language", "en")
        return result
    except (json.JSONDecodeError, Exception):
        return _keyword_expand(job_posting)


def _keyword_expand(job_posting: str) -> dict:
    """Simple keyword-based extraction when no LLM."""
    text = job_posting.lower()
    tech_keywords = [
        "python", "javascript", "typescript", "react", "vue", "angular", "node",
        "django", "flask", "fastapi", "spring", "java", "c++", "c#", "go", "rust",
        "docker", "kubernetes", "aws", "azure", "gcp", "terraform", "ci/cd",
        "sql", "postgresql", "mongodb", "redis", "kafka", "spark", "airflow",
        "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy",
        "git", "linux", "rest", "graphql", "microservices",
        "html", "css", "tailwind", "next.js", "nuxt",
    ]
    found = [k for k in tech_keywords if k in text]

    fr_markers = ["exp\u00e9rience", "comp\u00e9tences", "poste", "mission"]
    lang = "fr" if sum(1 for m in fr_markers if m in text) >= 2 else "en"

    return {
        "required_skills": found[:10],
        "nice_to_have": [],
        "domain": "",
        "seniority": "",
        "language": lang,
        "key_responsibilities": [],
        "company_values": [],
        "tech_stack": found[:10],
    }


def compute_skill_overlap(job_requirements: dict, cv_analysis: dict) -> dict:
    """
    Compare expanded job requirements against CV analysis.
    Returns overlap metrics.
    """
    job_skills = set(
        s.lower() for s in
        job_requirements.get("required_skills", []) +
        job_requirements.get("tech_stack", [])
    )
    cv_skills = set(
        s.lower() for s in
        cv_analysis.get("skills", []) +
        cv_analysis.get("technologies", [])
    )

    if not job_skills:
        return {"match_ratio": 0, "matched": [], "missing": [], "extra": []}

    matched = job_skills & cv_skills
    missing = job_skills - cv_skills
    extra = cv_skills - job_skills

    return {
        "match_ratio": len(matched) / len(job_skills) if job_skills else 0,
        "matched": sorted(matched),
        "missing": sorted(missing),
        "extra": sorted(extra),
    }
