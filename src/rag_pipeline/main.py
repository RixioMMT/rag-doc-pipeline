"""FastAPI application factory, lifespan wiring, and safe error handling."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from rag_pipeline import __version__
from rag_pipeline.api.routes import router
from rag_pipeline.config import Settings
from rag_pipeline.logging_config import configure_logging
from rag_pipeline.providers import ProviderBundle, build_provider_bundle
from rag_pipeline.services.ingestion import IngestionService
from rag_pipeline.services.rag import RagService
from rag_pipeline.storage import PgVectorStore, VectorStoreProtocol

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    vector_store: VectorStoreProtocol | None = None,
    provider_bundle: ProviderBundle | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with lifespan-managed resources."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        resolved_settings = settings or Settings()
        configure_logging(resolved_settings.log_level)

        store = vector_store or PgVectorStore(
            dsn=resolved_settings.resolved_database_url,
            embedding_dimensions=resolved_settings.embedding_dimensions,
        )
        store.initialize()

        bundle = provider_bundle or build_provider_bundle(resolved_settings)

        application.state.settings = resolved_settings
        application.state.vector_store = store
        application.state.provider_bundle = bundle
        application.state.ingestion_service = IngestionService(
            settings=resolved_settings,
            vector_store=store,
            embeddings=bundle.embeddings,
        )
        application.state.rag_service = RagService(
            settings=resolved_settings,
            vector_store=store,
            embeddings=bundle.embeddings,
            chat_model=bundle.chat_model,
        )

        logger.info(
            "RAG API started",
            extra={
                "provider": bundle.provider_name,
                "chat_model": resolved_settings.gemini_chat_model,
                "embedding_model": resolved_settings.gemini_embedding_model,
            },
        )
        try:
            yield
        finally:
            store.close()
            logger.info("RAG API stopped")

    application = FastAPI(
        title="Enterprise RAG Document Pipeline",
        version=__version__,
        description=(
            "Production-ready Retrieval-Augmented Generation API powered by FastAPI, "
            "LangChain LCEL, Gemini, and PostgreSQL/pgvector."
        ),
        lifespan=lifespan,
    )

    @application.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        # Surface transient upstream LLM/embedding outages as 503 rather than opaque 500s.
        exc_name = type(exc).__name__
        exc_text = str(exc)
        if exc_name in {"GoogleAPIError", "ChatGoogleGenerativeAIError"} or any(
            marker in exc_text for marker in ("503 UNAVAILABLE", "429 RESOURCE_EXHAUSTED")
        ):
            logger.warning(
                "Upstream LLM provider unavailable",
                extra={"method": request.method, "path": request.url.path, "error_type": exc_name},
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "detail": (
                        "Upstream LLM provider is temporarily unavailable or rate-limited. "
                        "Please retry shortly or configure an alternate model."
                    )
                },
            )

        logger.exception(
            "Unhandled server error",
            extra={"method": request.method, "path": request.url.path},
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error."},
        )

    application.include_router(router)
    return application


app = create_app()
