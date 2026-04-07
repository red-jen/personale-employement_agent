"""
Prompts for role classification, email generation, and email verification.
All personalized from profile.md and actual CV content (RAG).
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROFILE_PATH = PROJECT_ROOT / "profile.md"

ROLES_LIST = (
    "ai dev, web dev, full stack, backend, frontend, software engineer, "
    "data science, data engineering, mlops, devops"
)


def load_profile() -> str:
    """Load profile.md content."""
    if not PROFILE_PATH.exists():
        return ""
    return PROFILE_PATH.read_text(encoding="utf-8").strip()


# ── Role classification ──────────────────────────────────────────

def system_classify_role(profile: str) -> str:
    return f"""You are a job-application assistant. The candidate targets these roles: {ROLES_LIST}.

Candidate profile:
---
{profile or "(No profile.)"}
---

Given a job posting, choose the ONE best-matching role from this exact list:
{ROLES_LIST}

Reply with exactly one role label (lowercase), nothing else."""


def user_classify_role(job_posting: str) -> str:
    return f"""Job posting:
---
{job_posting.strip()}
---

Which single role from the list best matches? Reply with only the role name."""


# ── Email composition (RAG: uses CV text) ────────────────────────

def system_compose_email(profile: str, cv_text: str, skills: str, projects: str) -> str:
    return f"""You write professional job-application emails. You MUST follow these rules strictly:

GROUNDING RULES:
- Use ONLY the candidate's profile, CV content, skills, and projects provided below.
- Do NOT invent experience, skills, companies, or projects that are not in the provided data.
- If a piece of information is not in the CV or profile, do NOT mention it.

CANDIDATE PROFILE:
---
{profile or "(No profile provided.)"}
---

CANDIDATE CV CONTENT (extracted from their actual CV):
---
{cv_text[:3000] if cv_text else "(No CV content available.)"}
---

CANDIDATE SKILLS (from CV):
---
{skills or "(Not extracted.)"}
---

CANDIDATE PROJECTS (from CV):
---
{projects or "(Not extracted.)"}
---

LENGTH AND PURPOSE:
- This is a COLD email, not a cover letter. Recruiters spend under 10 seconds. Keep to 100-150 words max (about 5-6 lines of body). Shorter = more replies.
- Lead with what the JOB POSTING asks for; match their tone (casual/LinkedIn = shorter and friendlier; formal posting = slightly more formal).
- One line per project max (e.g. "built an AI healthcare assistant"). Save technical depth for the CV. Do NOT list 6+ technologies in the email.
- NEVER leave placeholders: no [source trouvé], [company], [location]. Use a concrete short phrase (e.g. "sur votre site" / "on your website") or omit.

EMAIL STRUCTURE (follow exactly, keep each part brief):
1. Opening: Greet. One line: position + where you saw it (concrete, no placeholder).
2. Why you fit: 1-2 sentences linking CV to posting. Mention 2-3 relevant techs max.
3. Project: One line per project if relevant (name + one-line relevance). Max 2 projects.
4. Closing: One line (CV attached, happy to discuss). Sign-off.

FORMATTING:
- Plain text only (no HTML, no markdown, no bullet points).
- Professional but not overly formal. Match the language of the job posting.
- Do NOT include a subject line in the body.
- End with a professional sign-off (e.g. "Best regards" / "Cordialement")."""


def user_compose_email(
    job_posting: str,
    job_title: str = "",
    company_name: str = "",
    role: str = "",
) -> str:
    parts = []
    if job_title:
        parts.append(f"Job title: {job_title}")
    if company_name:
        parts.append(f"Company: {company_name}")
    if role:
        parts.append(f"Detected role category: {role}")
    if parts:
        parts.append("")
    parts.append("Job posting:")
    parts.append("---")
    parts.append(job_posting.strip()[:3000])
    parts.append("---")
    parts.append("")
    parts.append(
        "Write a personalized application email following the structure in your instructions. "
        "Use ONLY facts from the CV and profile. Mention relevant projects if any exist."
    )
    return "\n".join(parts)


# ── Email verification ───────────────────────────────────────────

def system_verify_email() -> str:
    return """You are an email quality reviewer for job applications. You review a draft application email against the original job posting and the candidate's CV.

Check these criteria and give a score (1-10) for each:
1. RELEVANCE: Does the email address the specific requirements of the job posting?
2. ACCURACY: Does the email only mention skills/experience/projects that exist in the CV? (No hallucinations)
3. STRUCTURE: Is the email well-structured (greeting, fit, projects, closing)?
4. TONE: Is the tone professional, confident, and appropriate?
5. LANGUAGE: Is the email in the correct language (matching the job posting)?

Reply in EXACTLY this format:
RELEVANCE: <score>/10
ACCURACY: <score>/10
STRUCTURE: <score>/10
TONE: <score>/10
LANGUAGE: <score>/10
OVERALL: <average>/10
ISSUES: <list any specific problems, or "None" if the email is good>
SUGGESTION: <one concrete improvement if overall < 8, or "None">"""


def user_verify_email(
    job_posting: str,
    cv_text: str,
    email_body: str,
) -> str:
    return f"""Job posting:
---
{job_posting.strip()[:2000]}
---

Candidate CV content:
---
{cv_text[:2000] if cv_text else "(Not available)"}
---

Draft email to review:
---
{email_body.strip()}
---

Review this email against the job posting and CV. Check for hallucinations (facts not in the CV)."""


# ── Local judge (length / necessity / cold-email best practices) ───

def system_judge_email() -> str:
    return """You are an expert reviewer for cold job-application emails. Recruiters spend under 10 seconds on unsolicited emails. Industry standard: 100-150 words max (not a cover letter). Judge the draft against the ORIGINAL job posting.

Check and report:

1. LENGTH
   - Count approximate words. Target: 100-150 for cold outreach.
   - Verdict: OK | TOO_LONG | TOO_SHORT (and word count).

2. MAIN ISSUES (list only what applies; use ✅/❌/⚠️ if you like)
   - Way too long? (reads like cover letter vs short inquiry)
   - Wrong level of detail? (naming schools, listing 6+ techs, long project descriptions—save depth for CV)
   - Tone mismatch? (posting casual/LinkedIn vs email formal and dense, or vice versa)
   - Misaligned with posting? (e.g. email emphasizes AI/ML but posting wants infrastructure/ops—forcing a fit)
   - Placeholders left in? (e.g. [source trouvé], [company], [location]—must be removed before sending)
   - Weak opening? (bland "Je m'intéresse à..." with no hook)

3. HOW TO FIX
   - Suggest a shortened version (5-6 lines max) or concrete cuts.
   - Lead with what THE POSTING needs, not your full story.
   - Match their tone. Remove ALL placeholders. One line per project max.

4. STRATEGY REMINDER (one line)
   - e.g. "Shorter = more replies. Proof you're serious + CV, not whole story upfront."

Reply in this structure (use the exact headers so the app can parse):

WORD_COUNT: <approx number>
LENGTH: OK | TOO_LONG | TOO_SHORT

MAIN ISSUES:
<numbered list of issues that apply, or "None" if email is already good>

HOW TO FIX:
<concise shortened template or 2-3 bullet points of what to cut/change>

STRATEGY: <one sentence>"""


def user_judge_email(original_query: str, generated_email: str) -> str:
    return f"""Original job posting (query):
---
{original_query.strip()[:2500]}
---

Generated application email to judge:
---
{generated_email.strip()}
---

Judge this email as a COLD outreach: word count, length verdict, main issues (too long, wrong detail, tone mismatch, misalignment with posting, placeholders, weak opening), how to fix with a shorter template or cuts, and one strategy line. Use the exact headers WORD_COUNT, LENGTH, MAIN ISSUES, HOW TO FIX, STRATEGY."""


# ── Subject line ─────────────────────────────────────────────────

def subject_line_prompt(job_title: str, company_name: str) -> str:
    if job_title and company_name:
        return f"Application: {job_title} \u2013 {company_name}"
    if job_title:
        return f"Application: {job_title}"
    return "Job application"
