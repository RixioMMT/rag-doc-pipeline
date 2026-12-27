"""Base provider types shared across LLM and embedding backends."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from rag_pipeline.config import Settings


@dataclass(frozen=True, slots=True)
class ProviderBundle:
    """Paired chat model and embedding client produced by a provider backend."""

    provider_name: str
    chat_model: BaseChatModel
    embeddings: Embeddings


ProviderBuilder = Callable[[Settings], ProviderBundle]
