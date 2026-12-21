"""Chat-model factory. LangChain makes the provider a one-line config switch."""

import logging

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import Settings

logger = logging.getLogger(__name__)

DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",  # free tier, very fast (llama-3.3-70b was retired Aug 2026)
    "google": "gemini-2.5-flash",  # free tier
    "anthropic": "claude-sonnet-5-5",
    "openai": "gpt-4o",
}


def build_llm(settings: Settings) -> BaseChatModel | None:
    """Return the configured chat model, or None when its API key is missing so the
    app still boots (documents can be browsed; chat answers 503 with a clear message)."""
    provider = settings.llm_provider
    model = settings.llm_model or DEFAULT_MODELS[provider]
    common = {"temperature": 0, "max_retries": 2}
    # Pass the key explicitly: pydantic loads `.env` into Settings, not into os.environ,
    # so the provider SDKs would not see a key that only lives in `.env`.
    key = getattr(settings, f"{provider}_api_key")
    if key:
        common["api_key"] = key

    try:
        if provider == "groq":
            from langchain_groq import ChatGroq

            return ChatGroq(model=model, max_tokens=settings.llm_max_tokens, **common)
        if provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model=model, max_output_tokens=settings.llm_max_tokens, **common)
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(model=model, max_tokens=settings.llm_max_tokens, **common)
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, max_tokens=settings.llm_max_tokens, **common)
    except Exception as exc:  # missing key / provider package
        logger.warning("LLM '%s:%s' unavailable: %s", provider, model, exc)
        return None


def llm_label(settings: Settings) -> str:
    return f"{settings.llm_provider}:{settings.llm_model or DEFAULT_MODELS[settings.llm_provider]}"
