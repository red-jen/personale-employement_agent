# Job Application Email Agent

An intelligent agent that reads your actual CVs, picks the best one for each job posting (by language and domain), writes a personalized email grounded in your real skills and projects (no hallucination), verifies quality, and sends via SMTP.

## How it works

1. You paste a job posting in the web UI.
2. The agent **classifies the role** (AI dev, full stack, backend, data science, etc.).
3. It **reads all your CVs** (extracts text from PDFs) and **picks the best match** based on:
   - **Language**: French posting → French CV, English → English CV.
   - **Domain/skills**: Matches CV content and metadata to the job requirements.
4. It **composes a personalized email** using your real CV content as context (RAG):
   - Mentions your actual skills, technologies, and projects from the CV.
   - Follows professional email structure companies expect.
   - Never invents experience or skills.
5. A **verification step** checks the email for accuracy, relevance, structure, tone, and language (scores 1-10).
6. If the score is low, the agent **automatically rewrites** with feedback.
7. You review, edit if needed, and click Send.

## Setup

1. **Install dependencies:**

   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   pip install -r requirements.txt
   ```

2. **Configure environment:**

   ```bash
   copy .env.example .env
   ```

   Set one LLM (see below): **Ollama** (local, no key), or a cloud API key.

3. **Add your CVs** to `cvs/` and edit `config.yaml` (see [CV setup](#cv-setup)).

4. **Edit `profile.md`** with your target roles and key points about yourself.

5. **Run:**

   ```bash
   streamlit run app.py
   ```

## LLM options

First configured option is used: **Ollama** (local) → Gemini → Groq → OpenAI.

| Provider | Cost | Env vars |
|----------|------|----------|
| **Ollama** (local) | Free, no key | `OLLAMA_MODEL=llama3.2` (optional: `OLLAMA_BASE_URL=http://localhost:11434/v1`). Run `ollama run llama3.2` first. |
| **Google Gemini** | Free tier | `GEMINI_API_KEY`, optional `GEMINI_MODEL=gemini-2.5-flash` |
| **Groq** | Free tier | `GROQ_API_KEY`, optional `GROQ_MODEL=llama-3.1-70b-versatile` |
| **OpenAI** | Paid | `OPENAI_API_KEY`, optional `OPENAI_MODEL=gpt-4o-mini` |

To use **only** local Ollama, set `OLLAMA_MODEL` and leave cloud keys unset. Add API keys in `.env` later when you want to switch to Gemini/Groq/OpenAI.

## CV setup

Put your CV PDFs in `cvs/`. The agent reads them and picks the best match per posting.

**Your CVs might look like:**

| File | Language | Domain |
|------|----------|--------|
| `cv_fr_ai_fullstack.pdf` | French | AI, Full Stack |
| `cv_en_ai_fullstack.pdf` | English | AI, Full Stack |
| `cv_data_engineering.pdf` | English | Data Engineering, Data Science |
| `cv_web.pdf` | French | Web Dev, Frontend, Backend |

**Edit `config.yaml`** to match your filenames and add metadata (language, domain). The agent also detects language from content, but explicit metadata is more reliable.

If you have only one CV, just put it in `cvs/` and the agent will use it for all postings.

## SMTP configuration

Set in `.env`:

| Variable | Example |
|----------|---------|
| `SMTP_HOST` | `smtp.gmail.com` |
| `SMTP_PORT` | `587` |
| `SMTP_USER` | `you@gmail.com` |
| `SMTP_PASSWORD` | Gmail: use an [App Password](https://support.google.com/accounts/answer/185833) |
| `SMTP_USE_TLS` | `true` |
| `FROM_EMAIL` | `you@gmail.com` |
| `FROM_NAME` | `Your Name` |

Works with Gmail, Outlook (`smtp.office365.com`), or any SMTP provider.

## Architecture

```
Job posting → Classify role → Read all CVs (PDF → text)
           → Smart CV selection (language + domain + LLM)
           → Compose email with RAG (CV text as context)
           → Verify email (accuracy, no hallucination)
           → Auto-fix if low score → Preview → Send
```
