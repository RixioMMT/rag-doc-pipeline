"""Modern LangChain LCEL RAG orchestration with strict grounding and citations."""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from rag_pipeline.config import Settings
from rag_pipeline.models import Citation, QueryResponse, RetrievedChunk
from rag_pipeline.storage.base import VectorStoreProtocol

logger = logging.getLogger(__name__)

UNGROUNDED_ANSWER = (
    "The uploaded documents do not contain enough information to answer this question."
)

_REFUSAL_PATTERNS = (
    "do not contain enough information",
    "does not contain enough information",
    "do not contain information",
    "does not contain information",
    "do not contain the answer",
    "does not contain the answer",
    "not mentioned in the provided",
    "not covered in the provided",
    "cannot answer this question based on the provided",
    "cannot be answered from the provided",
    "no relevant information in the uploaded documents",
)

_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an enterprise operations assistant answering questions strictly from "
                "the retrieved document excerpts below.\n"
                "Rules:\n"
                "1. Use ONLY facts explicitly stated in the provided context excerpts.\n"
                "2. Never invent policies, timelines, numbers, or external knowledge.\n"
                "3. Keep answers clear, concise, and factual.\n"
                "4. If the provided excerpts do not contain enough information to answer the "
                "question, reply with exactly:\n"
                f'"{UNGROUNDED_ANSWER}"'
            ),
        ),
        (
            "human",
            "Context excerpts:\n{context}\n\nQuestion: {question}",
        ),
    ]
)

_WHITESPACE_RE = re.compile(r"\s+")


def _extract_answer_text(output: BaseMessage | str) -> str:
    """Extract clean text from either string or structured-block LangChain model responses."""
    if isinstance(output, str):
        return output.strip()

    content = output.content
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts).strip()

    return str(content).strip()


def _format_context(payload: dict[str, Any]) -> str:
    """Format retrieved chunks into labeled context blocks for the prompt."""
    chunks: list[RetrievedChunk] = payload["chunks"]
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        location_parts = [f"source={chunk.source}"]
        if chunk.page is not None:
            location_parts.append(f"page={chunk.page}")
        if chunk.section:
            location_parts.append(f"section={chunk.section}")
        location_parts.append(f"chunk={chunk.chunk_index}")
        header = f"[{idx}] ({', '.join(location_parts)})"
        blocks.append(f"{header}\n{chunk.content}")
    return "\n\n".join(blocks)


def _make_excerpt(text: str, max_chars: int = 240) -> str:
    """Collapse whitespace and trim a chunk into a clean citation excerpt."""
    compact = _WHITESPACE_RE.sub(" ", text).strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def _is_ungrounded_refusal(answer: str) -> bool:
    """Detect whether the model declined to answer due to missing document evidence."""
    normalized = answer.strip().lower()
    if not normalized:
        return True
    return any(pattern in normalized for pattern in _REFUSAL_PATTERNS)


class RagService:
    """Retrieve relevant chunks from pgvector and generate strictly grounded answers via LCEL."""

    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStoreProtocol,
        embeddings: Embeddings,
        chat_model: BaseChatModel,
    ) -> None:
        self._settings = settings
        self._vector_store = vector_store
        self._embeddings = embeddings
        self._chain: Runnable[dict[str, Any], str] = (
            RunnablePassthrough.assign(context=RunnableLambda(_format_context))
            | _RAG_PROMPT
            | chat_model
            | RunnableLambda(_extract_answer_text)
        )

    def answer_question(self, question: str, top_k: int = 4) -> QueryResponse:
        """Run retrieval + LCEL generation and return a groundedness-flagged response."""
        query_vector = self._embeddings.embed_query(question)
        chunks = self._vector_store.search_similar(
            query_embedding=query_vector,
            top_k=top_k,
            min_score=self._settings.min_similarity_score,
        )

        if not chunks:
            logger.info(
                "Query returned no chunks above similarity threshold",
                extra={"top_k": top_k, "min_score": self._settings.min_similarity_score},
            )
            return QueryResponse(
                answer=UNGROUNDED_ANSWER,
                grounded=False,
                citations=[],
            )

        answer = self._chain.invoke({"question": question, "chunks": chunks})

        if _is_ungrounded_refusal(answer):
            logger.info(
                "Model declined ungrounded query",
                extra={"chunks_considered": len(chunks)},
            )
            return QueryResponse(
                answer=answer or UNGROUNDED_ANSWER,
                grounded=False,
                citations=[],
            )

        citations = [
            Citation(
                doc_id=chunk.doc_id,
                source=chunk.source,
                page=chunk.page,
                section=chunk.section,
                chunk_index=chunk.chunk_index,
                score=round(chunk.score, 4),
                excerpt=_make_excerpt(chunk.content),
            )
            for chunk in chunks
        ]
        return QueryResponse(
            answer=answer,
            grounded=True,
            citations=citations,
        )
