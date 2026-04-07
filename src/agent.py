"""
Agent pipeline:
1. Expand job posting (query expansion → structured requirements)
2. Classify role
3. Deep-analyze all CVs (LLM → skills, projects, experience)
4. Smart CV selection (skill overlap + language + domain scoring)
5. Compose email with RAG (full CV content + analysis as context)
6. Verify email quality
7. Faithfulness check (hallucination detection)
8. Auto-fix if score is low
9. Log everything
"""
import time

from src.prompts import (
    load_profile,
    system_classify_role,
    user_classify_role,
    system_compose_email,
    user_compose_email,
    system_verify_email,
    user_verify_email,
    system_judge_email,
    user_judge_email,
    subject_line_prompt,
)
from src.cv_selector import ROLES, get_cv_path_for_role
from src.cv_reader import extract_text, deep_analyze_cv, format_analysis_for_prompt
from src.query_expander import expand_job_posting
from src.eval_logger import log_run, check_faithfulness
from src.llm import call_llm, call_ollama_only, has_llm


def _normalize_role(raw: str) -> str:
    raw = raw.strip().lower()
    for r in ROLES:
        if r in raw or raw in r:
            return r
    slug = raw.replace(" ", "_").replace("-", "_")
    for r in ROLES:
        if slug == r.replace(" ", "_"):
            return r
    return ROLES[0]


def classify_role(job_posting: str) -> str:
    if not has_llm():
        return _keyword_fallback_role(job_posting)
    profile = load_profile()
    raw = call_llm(
        system_classify_role(profile),
        user_classify_role(job_posting),
        temperature=0.2,
    )
    return _normalize_role(raw)


def _keyword_fallback_role(job_posting: str) -> str:
    text = job_posting.lower()
    scores = []
    for r in ROLES:
        score = sum(1 for w in r.split() if w in text)
        scores.append((score, r))
    scores.sort(key=lambda x: (-x[0], x[1]))
    return scores[0][1] if scores else ROLES[0]


def compose_email(
    job_posting: str,
    job_title: str,
    company_name: str,
    role: str,
    cv_text: str,
    skills: str,
    projects: str,
) -> tuple[str, str]:
    profile = load_profile()
    subject = subject_line_prompt(job_title, company_name)

    if not has_llm():
        body = _template_fallback_email(profile, job_title, company_name)
        return subject, body

    body = call_llm(
        system_compose_email(profile, cv_text, skills, projects),
        user_compose_email(job_posting, job_title, company_name, role),
        temperature=0.5,
    )
    if body.lower().startswith("subject:"):
        lines = body.split("\n")
        for i, line in enumerate(lines):
            if line.strip() and not line.strip().lower().startswith("subject:"):
                body = "\n".join(lines[i:]).strip()
                break
    return subject, body


def verify_email(job_posting: str, cv_text: str, email_body: str) -> dict:
    if not has_llm():
        return {"overall": 0, "scores": {}, "issues": "No LLM", "suggestion": ""}
    raw = call_llm(
        system_verify_email(),
        user_verify_email(job_posting, cv_text, email_body),
        temperature=0.1,
    )
    return _parse_verification(raw)


def _parse_verification(raw: str) -> dict:
    scores = {}
    issues = "None"
    suggestion = "None"
    overall = 0.0

    for line in raw.strip().split("\n"):
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip().upper()
        val = val.strip()

        if key in ("RELEVANCE", "ACCURACY", "STRUCTURE", "TONE", "LANGUAGE"):
            try:
                scores[key.lower()] = float(val.split("/")[0].strip())
            except (ValueError, IndexError):
                pass
        elif key == "OVERALL":
            try:
                overall = float(val.split("/")[0].strip())
            except (ValueError, IndexError):
                pass
        elif key == "ISSUES":
            issues = val
        elif key == "SUGGESTION":
            suggestion = val

    if not overall and scores:
        overall = sum(scores.values()) / len(scores)

    return {"overall": overall, "scores": scores, "issues": issues, "suggestion": suggestion}


def _template_fallback_email(profile: str, job_title: str, company_name: str) -> str:
    return f"""Dear Hiring Manager,

I am writing to apply for the position{f' of {job_title}' if job_title else ''}{f' at {company_name}' if company_name else ''}.

{profile or 'I believe my background is a strong match for this role.'}

I have attached my CV for your review. I look forward to discussing how I can contribute to your team.

Best regards"""


def run_agent(
    job_posting: str,
    job_title: str = "",
    company_name: str = "",
) -> dict:
    """
    Full pipeline with deep analysis, query expansion, faithfulness check, and logging.
    """
    start = time.time()

    # 1. Classify role
    role = classify_role(job_posting)

    # 2. Select best CV (uses query expansion + deep analysis internally)
    cv_path, cv_reason, cv_details = get_cv_path_for_role(role, job_posting)

    # 3. Deep-analyze selected CV for email composition
    cv_text = ""
    skills = ""
    projects = ""
    experience = ""
    cv_analysis = {}
    if cv_path:
        cv_text = extract_text(str(cv_path))
        cv_analysis = deep_analyze_cv(cv_text, cv_path.name)
        formatted = format_analysis_for_prompt(cv_analysis)
        skills = formatted["skills"]
        projects = formatted["projects"]
        experience = formatted["experience"]

    # 4. Compose email with full RAG context
    subject, body = compose_email(
        job_posting, job_title, company_name, role,
        cv_text, skills, projects,
    )

    # 5. Verify email
    verification = verify_email(job_posting, cv_text, body)

    # 6. Faithfulness check
    faithfulness = check_faithfulness(body, cv_text)

    # 7. Auto-fix if quality or faithfulness is low
    needs_rewrite = (
        has_llm()
        and (
            verification.get("overall", 0) < 7
            or (faithfulness.get("score", 1) < 0.8 and faithfulness.get("verdict") != "skipped")
        )
    )
    if needs_rewrite:
        feedback_parts = []
        if verification.get("overall", 0) < 7:
            feedback_parts.append(
                f"Verification score: {verification['overall']}/10. "
                f"Issues: {verification.get('issues', 'None')}. "
                f"Suggestion: {verification.get('suggestion', '')}."
            )
        if faithfulness.get("hallucinated_claims"):
            hallucinations = ", ".join(faithfulness["hallucinated_claims"][:3])
            feedback_parts.append(
                f"Hallucinated claims found: {hallucinations}. "
                "Remove these — they are NOT in the CV."
            )
        feedback = "\n".join(feedback_parts)
        feedback_prompt = (
            f"{feedback}\n\n"
            f"Rewrite the email fixing these issues. Use ONLY facts from the CV. No hallucinations."
        )
        profile = load_profile()
        improved_body = call_llm(
            system_compose_email(profile, cv_text, skills, projects),
            user_compose_email(job_posting, job_title, company_name, role) + "\n\n" + feedback_prompt,
            temperature=0.4,
        )
        if improved_body.lower().startswith("subject:"):
            lines = improved_body.split("\n")
            for i, line in enumerate(lines):
                if line.strip() and not line.strip().lower().startswith("subject:"):
                    improved_body = "\n".join(lines[i:]).strip()
                    break
        body = improved_body
        verification = verify_email(job_posting, cv_text, body)
        faithfulness = check_faithfulness(body, cv_text)

    # Local LLM judge: assess if email is too long or has unnecessary content (params: query + generated email)
    judge_feedback = None
    try:
        judge_feedback = call_ollama_only(
            system_judge_email(),
            user_judge_email(job_posting, body),
            temperature=0.2,
        )
    except Exception:
        judge_feedback = "(Local judge skipped: Ollama not available or error.)"

    duration_ms = int((time.time() - start) * 1000)

    result = {
        "role": role,
        "cv_path": cv_path,
        "cv_reason": cv_reason,
        "cv_details": cv_details,
        "cv_analysis": cv_analysis,
        "subject": subject,
        "body": body,
        "verification": verification,
        "faithfulness": faithfulness,
        "judge_feedback": judge_feedback,
        "duration_ms": duration_ms,
    }

    # 8. Log everything
    log_run({
        **result,
        "cv_path": str(cv_path) if cv_path else "",
        "cv_selected": cv_path.name if cv_path else "",
        "job_posting": job_posting,
        "job_title": job_title,
        "company_name": company_name,
        "skill_overlap": cv_details.get("skill_overlap", {}),
    })

    return result
