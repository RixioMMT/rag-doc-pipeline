"""Google Gemini provider built on langchain-google-genai v4 (google-genai SDK)."""

from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from rag_pipeline.config import Settings
from rag_pipeline.providers.base import ProviderBundle


def build_gemini_provider(settings: Settings) -> ProviderBundle:
    """Instantiate Gemini chat and embedding clients from a single GOOGLE_API_KEY."""
    if settings.google_api_key is None or not settings.google_api_key.get_secret_value().strip():
        raise ValueError("GOOGLE_API_KEY must be set when LLM_PROVIDER='gemini'.")

    api_key = settings.google_api_key.get_secret_value()

    chat_model = ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        google_api_key=api_key,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=api_key,
        output_dimensionality=settings.embedding_dimensions,
    )

    return ProviderBundle(
        provider_name="gemini",
        chat_model=chat_model,
        embeddings=embeddings,
    )
