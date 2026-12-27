"""Provider factory mapping LLM_PROVIDER to a concrete ProviderBundle builder."""

from __future__ import annotations

from rag_pipeline.config import Settings
from rag_pipeline.providers.base import ProviderBuilder, ProviderBundle
from rag_pipeline.providers.gemini import build_gemini_provider

# Additional providers (e.g., openai, ollama) can be registered here without altering
# ingestion, retrieval, or LCEL orchestration code.
_PROVIDER_REGISTRY: dict[str, ProviderBuilder] = {
    "gemini": build_gemini_provider,
}


def build_provider_bundle(settings: Settings) -> ProviderBundle:
    """Build the configured LLM and embedding provider bundle."""
    provider_key = settings.llm_provider.strip().lower()
    builder = _PROVIDER_REGISTRY.get(provider_key)
    if builder is None:
        supported = ", ".join(sorted(_PROVIDER_REGISTRY))
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider_key}'. Supported providers: {supported}."
        )
    return builder(settings)
