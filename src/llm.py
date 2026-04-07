"""LLM calls: Gemini, Groq, OpenAI, or local Ollama (no API key required)."""
import os


def _call_ollama(system: str, user: str, temperature: float) -> str:
    """Call local Ollama. No API key needed. Requires Ollama running (e.g. ollama run qwen2.5)."""
    from openai import OpenAI
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").strip().rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = base_url + "/v1"
    # Default to a Qwen model as a strong local general-purpose fallback.
    model = os.environ.get("OLLAMA_MODEL", "qwen2.5:latest").strip()
    client = OpenAI(base_url=base_url, api_key="ollama")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
    )
    raw = (response.choices[0].message.content or "").strip()
    if not raw:
        raise RuntimeError("Ollama returned empty response")
    return raw


def _call_gemini(system: str, user: str, temperature: float) -> str:
    import google.generativeai as genai

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set")

    genai.configure(api_key=api_key)
    raw = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
    # Normalize to API format: lowercase, hyphens (e.g. "Gemini 2.5 Pro" -> "gemini-2.5-pro")
    model_name = raw.lower().replace(" ", "-").replace("_", "-")
    # Map deprecated/unavailable models to current ones (avoid 404)
    if "1.5-flash" in model_name or "1.5-pro" in model_name:
        model_name = "gemini-2.5-flash"
    if model_name == "gemini-2-flash" or model_name == "gemini-2.0-flash":
        model_name = "gemini-2.5-flash"
    if model_name == "gemini-2-pro" or model_name == "gemini-2.0-pro":
        model_name = "gemini-2.5-pro"

    try:
        # SDK adds "models/" prefix if missing
        model = genai.GenerativeModel(model_name, system_instruction=system)
        response = model.generate_content(
            user,
            generation_config={"temperature": temperature},
        )
        if not response.text:
            raise RuntimeError("Gemini returned empty response")
        return response.text.strip()
    except Exception as e:
        # If Gemini fails due to quota / rate / token limits, fall back to local Qwen via Ollama.
        msg = str(e).lower()
        quota_like = any(
            key in msg
            for key in (
                "quota",
                "rate limit",
                "exceeded",
                "billing",
                "resource exhausted",
            )
        )
        token_like = any(
            key in msg
            for key in (
                "token",
                "context length",
                "too many tokens",
                "maximum context",
            )
        )
        if quota_like or token_like:
            # Ensure we have a default Qwen model even if OLLAMA_MODEL is not set.
            if not os.environ.get("OLLAMA_MODEL", "").strip():
                os.environ["OLLAMA_MODEL"] = "qwen2.5:latest"
            return _call_ollama(system, user, temperature)
        raise


def _call_groq(system: str, user: str, temperature: float) -> str:
    from openai import OpenAI
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY not set")
    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
    model = os.environ.get("GROQ_MODEL", "llama-3.1-70b-versatile").strip()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
    )
    raw = (response.choices[0].message.content or "").strip()
    if not raw:
        raise RuntimeError("Groq returned empty response")
    return raw


def _call_openai(system: str, user: str, temperature: float) -> str:
    from openai import OpenAI
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set")
    client = OpenAI(api_key=api_key)
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
    )
    raw = (response.choices[0].message.content or "").strip()
    if not raw:
        raise RuntimeError("OpenAI returned empty response")
    return raw


def call_llm(system: str, user: str, temperature: float = 0.3) -> str:
    """
    Call an LLM. Provider chosen by env (first match wins):
    - GEMINI_API_KEY → Google Gemini (free tier)
    - GROQ_API_KEY → Groq (free tier)
    - OPENAI_API_KEY → OpenAI (paid)
    - OLLAMA_MODEL → local Ollama (no key; set OLLAMA_MODEL=llama3.2 etc.)
    """
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return _call_gemini(system, user, temperature)
    if os.environ.get("GROQ_API_KEY", "").strip():
        return _call_groq(system, user, temperature)
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return _call_openai(system, user, temperature)
    if os.environ.get("OLLAMA_MODEL", "").strip():
        return _call_ollama(system, user, temperature)
    raise ValueError(
        "No LLM configured. Set OLLAMA_MODEL=llama3.2 for local Ollama (no key), "
        "or set GEMINI_API_KEY / GROQ_API_KEY / OPENAI_API_KEY."
    )


def has_llm() -> bool:
    """True if any LLM provider is configured (including local Ollama)."""
    return bool(
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GROQ_API_KEY", "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
        or os.environ.get("OLLAMA_MODEL", "").strip()
    )


def call_ollama_only(system: str, user: str, temperature: float = 0.2) -> str:
    """
    Call only the local Ollama model (no Gemini/Groq/OpenAI). Used for the local judge step
    so we don't burn cloud quota. Uses OLLAMA_JUDGE_MODEL if set, else OLLAMA_MODEL, else qwen2.5:latest.
    """
    prev = os.environ.get("OLLAMA_MODEL", "").strip()
    judge_model = os.environ.get("OLLAMA_JUDGE_MODEL", "").strip()
    if judge_model:
        os.environ["OLLAMA_MODEL"] = judge_model
    elif not prev:
        os.environ["OLLAMA_MODEL"] = "qwen2.5:latest"
    try:
        return _call_ollama(system, user, temperature)
    finally:
        if not prev:
            os.environ.pop("OLLAMA_MODEL", None)
        else:
            os.environ["OLLAMA_MODEL"] = prev
