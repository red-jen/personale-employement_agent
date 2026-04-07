"""Streamlit UI for the job application email agent with evaluation dashboard."""
import json
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.agent import run_agent
from src.email_sender import send_email
from src.cv_selector import list_available_cvs
from src.cv_reader import deep_analyze_all_cvs
from src.eval_logger import load_metrics, load_run_history, export_prometheus_metrics, log_run
from src.llm import has_llm

load_dotenv()

st.set_page_config(page_title="Job Application Email Agent", layout="wide")

page = st.sidebar.radio("Navigation", ["Generate Email", "CV Analysis", "Evaluation Dashboard"])

with st.sidebar:
    st.divider()
    st.subheader("Status")
    cvs = list_available_cvs()
    if cvs:
        st.success(f"{len(cvs)} CV(s): {', '.join(cvs)}")
    else:
        st.warning("No PDFs in cvs/.")
    if has_llm():
        st.success("LLM connected")
    else:
        st.warning("No LLM key. Template fallback.")


# ── Page: Generate Email ─────────────────────────────────────────

if page == "Generate Email":
    st.title("Job Application Email Agent")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Job posting")
        job_posting = st.text_area(
            "Paste the full job description",
            placeholder="Paste the full job description here...",
            height=250,
            label_visibility="collapsed",
        )
        job_title = st.text_input("Job title (optional)", placeholder="e.g. Senior Backend Engineer")
        company_name = st.text_input("Company name (optional)", placeholder="e.g. Acme Inc.")
        to_email = st.text_input("Recipient email (To)", placeholder="recruiter@company.com")
        generate = st.button("Generate email", type="primary", use_container_width=True)

    if "result" not in st.session_state:
        st.session_state.result = None

    if generate:
        if not job_posting.strip():
            st.error("Please paste the job posting.")
        else:
            with st.spinner("Analyzing posting, reading CVs, composing and verifying email..."):
                try:
                    result = run_agent(
                        job_posting=job_posting.strip(),
                        job_title=job_title.strip(),
                        company_name=company_name.strip(),
                    )
                    st.session_state.result = result
                except Exception as e:
                    st.error(f"Error: {e}")
                    st.session_state.result = None

    with col2:
        if st.session_state.result:
            r = st.session_state.result
            st.subheader("Generated email")

            st.markdown(f"**Role:** `{r['role']}`")
            cv_name = r["cv_path"].name if r["cv_path"] else "None"
            st.markdown(f"**CV:** `{cv_name}` -- {r.get('cv_reason', '')}")

            # Skill overlap
            overlap = r.get("cv_details", {}).get("skill_overlap", {})
            if overlap and overlap.get("matched"):
                st.markdown(f"**Skills matched:** {', '.join(overlap['matched'][:8])}")
            if overlap and overlap.get("missing"):
                st.caption(f"Missing from CV: {', '.join(overlap['missing'][:5])}")

            # Verification scores
            v = r.get("verification", {})
            if v and v.get("scores"):
                st.divider()
                st.markdown("**Quality check**")
                score_cols = st.columns(len(v["scores"]))
                for i, (name, score) in enumerate(v["scores"].items()):
                    with score_cols[i]:
                        st.metric(name.capitalize(), f"{score}/10")
                overall = v.get("overall", 0)
                if overall >= 8:
                    st.success(f"Overall: {overall}/10")
                elif overall >= 6:
                    st.warning(f"Overall: {overall}/10")
                else:
                    st.error(f"Overall: {overall}/10")
                if v.get("issues") and v["issues"] != "None":
                    st.caption(f"Issues: {v['issues']}")

            # Faithfulness
            f = r.get("faithfulness", {})
            if f and f.get("verdict") != "skipped":
                st.divider()
                st.markdown("**Faithfulness check**")
                fscore = f.get("score", 0)
                if fscore >= 0.9:
                    st.success(f"Faithfulness: {fscore:.0%} -- {f.get('verdict', '')}")
                elif fscore >= 0.7:
                    st.warning(f"Faithfulness: {fscore:.0%} -- {f.get('verdict', '')}")
                else:
                    st.error(f"Faithfulness: {fscore:.0%} -- {f.get('verdict', '')}")
                if f.get("hallucinated_claims"):
                    st.error(f"Hallucinated: {', '.join(f['hallucinated_claims'][:3])}")
                if f.get("supported_claims"):
                    st.caption(f"Supported: {', '.join(f['supported_claims'][:5])}")

            st.divider()
            st.caption(f"Generated in {r.get('duration_ms', 0)}ms")
            subject = st.text_input("Subject", value=r["subject"], key="subject")
            body = st.text_area("Body (edit before sending)", value=r["body"], height=300, key="body")

            if st.button("Send email", type="primary", use_container_width=True):
                if not to_email.strip():
                    st.warning("Enter recipient email (To) to send.")
                else:
                    try:
                        send_email(
                            to_email=to_email.strip(),
                            subject=subject,
                            body=body,
                            cv_path=r["cv_path"],
                        )
                        log_run({
                            "email_sent": True,
                            "to_email": to_email.strip(),
                            "role": r["role"],
                            "cv_selected": cv_name,
                            "subject": subject,
                            "body": body,
                        })
                        st.success(f"Email sent to {to_email.strip()} with CV: {cv_name}")
                    except Exception as e:
                        st.error(f"Send failed: {e}")


# ── Page: CV Analysis ────────────────────────────────────────────

elif page == "CV Analysis":
    st.title("CV Deep Analysis")
    st.caption("The agent reads each CV and extracts skills, projects, experience, and education using AI.")

    if not cvs:
        st.warning("No CVs in cvs/. Add PDFs to see analysis.")
    else:
        with st.spinner("Analyzing CVs..."):
            analyses = deep_analyze_all_cvs()

        for filename, analysis in analyses.items():
            with st.expander(f"{filename}", expanded=True):
                if analysis.get("summary"):
                    st.markdown(f"**Summary:** {analysis['summary']}")
                col_a, col_b = st.columns(2)
                with col_a:
                    if analysis.get("skills"):
                        st.markdown("**Skills:** " + ", ".join(analysis["skills"]))
                    if analysis.get("technologies"):
                        st.markdown("**Technologies:** " + ", ".join(analysis["technologies"]))
                    if analysis.get("languages"):
                        st.markdown("**Languages:** " + ", ".join(analysis["languages"]))
                with col_b:
                    if analysis.get("projects"):
                        st.markdown("**Projects:**")
                        for p in analysis["projects"]:
                            if isinstance(p, dict):
                                name = p.get("name", "")
                                desc = p.get("description", "")
                                st.caption(f"- {name}: {desc}")
                            else:
                                st.caption(f"- {p}")
                    if analysis.get("experience"):
                        st.markdown("**Experience:**")
                        for e in analysis["experience"]:
                            if isinstance(e, dict):
                                st.caption(f"- {e.get('title', '')} at {e.get('company', '')} ({e.get('duration', '')})")
                    if analysis.get("education"):
                        st.markdown("**Education:**")
                        for e in analysis["education"]:
                            if isinstance(e, dict):
                                st.caption(f"- {e.get('degree', '')} -- {e.get('institution', '')} ({e.get('year', '')})")


# ── Page: Evaluation Dashboard ───────────────────────────────────

elif page == "Evaluation Dashboard":
    st.title("Evaluation Dashboard")
    st.caption("Track agent performance, faithfulness, and email quality over time.")

    metrics = load_metrics()
    history = load_run_history(50)

    # KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total runs", metrics["total_runs"])
    c2.metric("Emails sent", metrics["total_sent"])
    c3.metric("Avg quality", f"{metrics['avg_overall_score']:.1f}/10")
    c4.metric("Avg faithfulness", f"{metrics['avg_faithfulness_score']:.0%}")
    c5.metric("Hallucinations", metrics["total_hallucinations"])

    st.divider()

    # Score breakdown
    if metrics.get("avg_scores"):
        st.subheader("Average scores")
        cols = st.columns(len(metrics["avg_scores"]))
        for i, (name, val) in enumerate(metrics["avg_scores"].items()):
            with cols[i]:
                st.metric(name.capitalize(), f"{val:.1f}/10")

    # Distributions
    col_left, col_right = st.columns(2)
    with col_left:
        if metrics.get("roles_distribution"):
            st.subheader("Roles distribution")
            st.bar_chart(metrics["roles_distribution"])
    with col_right:
        if metrics.get("cvs_used"):
            st.subheader("CVs used")
            st.bar_chart(metrics["cvs_used"])

    # Run history
    st.divider()
    st.subheader("Recent runs")
    if history:
        for entry in reversed(history[-10:]):
            with st.expander(
                f"{entry.get('timestamp', '')[:19]} | {entry.get('role', '')} | "
                f"{entry.get('cv_selected', 'N/A')} | "
                f"Quality: {entry.get('verification', {}).get('overall', 'N/A')}/10 | "
                f"Faithful: {entry.get('faithfulness', {}).get('score', 'N/A')}"
            ):
                st.caption(f"**Job:** {entry.get('job_title', '')} at {entry.get('company_name', '')}")
                st.caption(f"**Post preview:** {entry.get('job_posting_preview', '')}")
                st.caption(f"**CV reason:** {entry.get('cv_reason', '')}")
                st.caption(f"**Email preview:** {entry.get('body_preview', '')}")
                v = entry.get("verification", {})
                if v.get("scores"):
                    st.caption(f"**Scores:** {v['scores']}")
                f = entry.get("faithfulness", {})
                if f.get("hallucinated_claims"):
                    st.caption(f"**Hallucinations:** {f['hallucinated_claims']}")
                st.caption(f"**Duration:** {entry.get('duration_ms', 0)}ms")
    else:
        st.info("No runs yet. Generate an email to see data here.")

    # Prometheus endpoint info
    st.divider()
    st.subheader("Prometheus metrics")
    st.caption("To scrape with Prometheus, expose this via a small HTTP endpoint or read the file directly.")
    if st.button("Show Prometheus format"):
        st.code(export_prometheus_metrics(), language="text")
