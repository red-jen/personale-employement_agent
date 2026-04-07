"""
Structured logging and evaluation for every agent run.
- JSON-line log file (one entry per run)
- Faithfulness check (does email only contain facts from CV?)
- Prometheus-compatible metrics
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOGS_DIR / "agent_runs.jsonl"
METRICS_FILE = LOGS_DIR / "metrics.json"


def _ensure_logs():
    LOGS_DIR.mkdir(exist_ok=True)


def log_run(run_data: dict) -> dict:
    """
    Log a complete agent run. Appends to agent_runs.jsonl.
    run_data should have: role, cv_path, cv_reason, subject, body, verification,
    job_posting, job_title, company_name, etc.
    Returns the log entry with id and timestamp.
    """
    _ensure_logs()
    entry = {
        "id": f"run_{int(time.time() * 1000)}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "job_title": run_data.get("job_title", ""),
        "company_name": run_data.get("company_name", ""),
        "job_posting_preview": run_data.get("job_posting", "")[:200],
        "role": run_data.get("role", ""),
        "cv_selected": run_data.get("cv_path", ""),
        "cv_reason": run_data.get("cv_reason", ""),
        "cv_details": run_data.get("cv_details", {}),
        "subject": run_data.get("subject", ""),
        "body_preview": run_data.get("body", "")[:300],
        "body_length": len(run_data.get("body", "")),
        "verification": run_data.get("verification", {}),
        "faithfulness": run_data.get("faithfulness", {}),
        "judge_feedback": run_data.get("judge_feedback"),
        "skill_overlap": run_data.get("skill_overlap", {}),
        "email_sent": run_data.get("email_sent", False),
        "to_email": run_data.get("to_email", ""),
        "duration_ms": run_data.get("duration_ms", 0),
    }

    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except IOError:
        pass

    _update_metrics(entry)
    return entry


def check_faithfulness(email_body: str, cv_text: str) -> dict:
    """
    Check if the email only contains claims supported by the CV.
    Uses LLM to identify any hallucinated claims.
    Returns dict with: score (0-1), hallucinated_claims, supported_claims.
    """
    from src.llm import call_llm, has_llm

    if not has_llm() or not cv_text:
        return {"score": 0, "hallucinated_claims": [], "supported_claims": [], "verdict": "skipped"}

    system = """You are a faithfulness checker. Compare an application email against the candidate's CV.

For EACH factual claim in the email (skills, technologies, projects, companies, degrees, achievements),
determine if it is SUPPORTED by the CV text or HALLUCINATED (not in the CV).

Reply in EXACTLY this JSON format (no markdown, no code fences):
{
  "supported_claims": ["claim1 from email that IS in the CV", ...],
  "hallucinated_claims": ["claim1 from email that is NOT in the CV", ...],
  "score": 0.95,
  "verdict": "faithful" or "has_hallucinations"
}

Score is: supported_count / total_claims. If no claims found, score = 1.0."""

    user_msg = (
        f"CV content:\n---\n{cv_text[:3000]}\n---\n\n"
        f"Email to check:\n---\n{email_body.strip()}\n---"
    )

    try:
        raw = call_llm(system, user_msg, temperature=0.1)
        raw = raw.strip()
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:])
            if raw.endswith("```"):
                raw = raw[:-3]
        result = json.loads(raw)
        result.setdefault("supported_claims", [])
        result.setdefault("hallucinated_claims", [])
        result.setdefault("score", 1.0)
        result.setdefault("verdict", "faithful" if not result["hallucinated_claims"] else "has_hallucinations")
        return result
    except (json.JSONDecodeError, Exception):
        return {"score": 0, "hallucinated_claims": [], "supported_claims": [], "verdict": "error"}


def _update_metrics(entry: dict) -> None:
    """Update aggregate metrics file for Prometheus/dashboard."""
    _ensure_logs()
    try:
        if METRICS_FILE.exists():
            metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        else:
            metrics = _empty_metrics()
    except (json.JSONDecodeError, IOError):
        metrics = _empty_metrics()

    metrics["total_runs"] += 1
    v = entry.get("verification", {})
    if v.get("overall"):
        metrics["total_verified"] += 1
        metrics["avg_overall_score"] = (
            (metrics["avg_overall_score"] * (metrics["total_verified"] - 1) + v["overall"])
            / metrics["total_verified"]
        )
        for key in ("relevance", "accuracy", "structure", "tone", "language"):
            s = v.get("scores", {}).get(key)
            if s is not None:
                prev = metrics["avg_scores"].get(key, 0)
                count = metrics["total_verified"]
                metrics["avg_scores"][key] = round((prev * (count - 1) + s) / count, 2)

    f = entry.get("faithfulness", {})
    if f.get("score") is not None and f.get("verdict") != "skipped":
        metrics["total_faithfulness_checks"] += 1
        metrics["avg_faithfulness_score"] = (
            (metrics["avg_faithfulness_score"] * (metrics["total_faithfulness_checks"] - 1) + f["score"])
            / metrics["total_faithfulness_checks"]
        )
        if f.get("hallucinated_claims"):
            metrics["total_hallucinations"] += len(f["hallucinated_claims"])

    if entry.get("email_sent"):
        metrics["total_sent"] += 1

    role = entry.get("role", "")
    if role:
        metrics["roles_distribution"][role] = metrics["roles_distribution"].get(role, 0) + 1

    cv = entry.get("cv_selected", "")
    if cv:
        metrics["cvs_used"][cv] = metrics["cvs_used"].get(cv, 0) + 1

    metrics["last_updated"] = datetime.now(timezone.utc).isoformat()

    try:
        METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    except IOError:
        pass


def _empty_metrics() -> dict:
    return {
        "total_runs": 0,
        "total_verified": 0,
        "total_sent": 0,
        "total_faithfulness_checks": 0,
        "total_hallucinations": 0,
        "avg_overall_score": 0,
        "avg_faithfulness_score": 0,
        "avg_scores": {},
        "roles_distribution": {},
        "cvs_used": {},
        "last_updated": "",
    }


def load_metrics() -> dict:
    """Load aggregate metrics for dashboard."""
    _ensure_logs()
    if not METRICS_FILE.exists():
        return _empty_metrics()
    try:
        return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, IOError):
        return _empty_metrics()


def load_run_history(limit: int = 50) -> list[dict]:
    """Load recent run logs for dashboard."""
    _ensure_logs()
    if not LOG_FILE.exists():
        return []
    entries = []
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except IOError:
        return []
    return entries[-limit:]


def export_prometheus_metrics() -> str:
    """Export metrics in Prometheus text format."""
    m = load_metrics()
    lines = [
        "# HELP agent_total_runs Total agent runs",
        "# TYPE agent_total_runs counter",
        f"agent_total_runs {m['total_runs']}",
        "",
        "# HELP agent_total_sent Total emails sent",
        "# TYPE agent_total_sent counter",
        f"agent_total_sent {m['total_sent']}",
        "",
        "# HELP agent_avg_overall_score Average verification score",
        "# TYPE agent_avg_overall_score gauge",
        f"agent_avg_overall_score {m['avg_overall_score']:.2f}",
        "",
        "# HELP agent_avg_faithfulness Average faithfulness score",
        "# TYPE agent_avg_faithfulness gauge",
        f"agent_avg_faithfulness {m['avg_faithfulness_score']:.2f}",
        "",
        "# HELP agent_total_hallucinations Total hallucinated claims detected",
        "# TYPE agent_total_hallucinations counter",
        f"agent_total_hallucinations {m['total_hallucinations']}",
    ]

    for key, val in m.get("avg_scores", {}).items():
        lines.extend([
            f"",
            f"# HELP agent_avg_{key}_score Average {key} score",
            f"# TYPE agent_avg_{key}_score gauge",
            f"agent_avg_{key}_score {val:.2f}",
        ])

    for role, count in m.get("roles_distribution", {}).items():
        safe_role = role.replace(" ", "_")
        lines.append(f'agent_role_count{{role="{safe_role}"}} {count}')

    return "\n".join(lines) + "\n"
