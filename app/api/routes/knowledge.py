# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

"""
Knowledge management routes.

Endpoints:
    POST /upload-knowledge          — Ingest text, URL, or PDF path into a bot's knowledge base.
    POST /upload-knowledge/file     — Upload a PDF file directly via multipart form.
    GET  /knowledge/{bot_id}/stats  — Return knowledge base statistics for a bot.
"""

from __future__ import annotations

import logging
import os
import tempfile
from typing import Any, Dict

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.api.schemas import UploadKnowledgeRequest, UploadKnowledgeResponse
from app.core.knowledge_manager import KnowledgeManager
from app.storage.bot_registry import BotRegistry

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Knowledge"])

_registry = BotRegistry()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_bot_or_404(bot_id: str):
    """Retrieve a BotInstance or raise a 404 HTTPException."""
    instance = _registry.get_bot(bot_id)
    if instance is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bot '{bot_id}' not found. Register it first via POST /create-bot.",
        )
    return instance


# ---------------------------------------------------------------------------
# POST /upload-knowledge
# ---------------------------------------------------------------------------


@router.post(
    "/upload-knowledge",
    response_model=UploadKnowledgeResponse,
    status_code=status.HTTP_200_OK,
    summary="Ingest knowledge into a bot's knowledge base",
    description=(
        "Ingest a piece of knowledge (raw text, URL, or PDF file path) into the "
        "specified bot's vector store. The bot must have the 'rag' capability "
        "enabled, or the ingestion will still proceed but queries won't use RAG "
        "unless the capability is active."
    ),
)
async def upload_knowledge(request: UploadKnowledgeRequest) -> UploadKnowledgeResponse:
    """
    Ingest content into a bot's ChromaDB knowledge base.

    - ``source_type = "text"``  → ingests the raw string directly.
    - ``source_type = "url"``   → fetches the URL and ingests visible text.
    - ``source_type = "pdf"``   → interprets ``content`` as a file path and ingests it.
    """
    _get_bot_or_404(request.bot_id)

    try:
        km = KnowledgeManager(bot_id=request.bot_id)
    except Exception as exc:
        logger.error(
            "upload_knowledge: failed to init KnowledgeManager for bot='%s' — %s",
            request.bot_id,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not initialise knowledge manager: {exc}",
        )

    chunks_added = 0
    try:
        if request.source_type == "text":
            chunks_added = km.ingest_text(
                request.content,
                metadata={"source": "api-upload", "source_type": "text"},
            )
        elif request.source_type == "url":
            chunks_added = km.ingest_url(request.content)
        elif request.source_type == "pdf":
            chunks_added = km.ingest_pdf(request.content)
        else:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Unknown source_type '{request.source_type}'.",
            )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error(
            "upload_knowledge: ingestion failed for bot='%s' type='%s' — %s",
            request.bot_id,
            request.source_type,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Knowledge ingestion failed: {exc}",
        )

    logger.info(
        "upload_knowledge: ingested %d chunk(s) for bot='%s' via source_type='%s'.",
        chunks_added,
        request.bot_id,
        request.source_type,
    )
    return UploadKnowledgeResponse(
        bot_id=request.bot_id,
        message=f"Knowledge ingested successfully via '{request.source_type}'.",
        chunks_added=chunks_added,
    )


# ---------------------------------------------------------------------------
# POST /upload-knowledge/file
# ---------------------------------------------------------------------------


@router.post(
    "/upload-knowledge/file",
    response_model=UploadKnowledgeResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload a PDF file for knowledge ingestion",
    description=(
        "Accept a multipart form upload containing a ``bot_id`` field and a PDF "
        "file.  The file is saved to a temporary path, ingested into the bot's "
        "vector store, and the temp file is cleaned up afterwards."
    ),
)
async def upload_knowledge_file(
    bot_id: str = Form(..., description="The bot_id to ingest the PDF into."),
    file: UploadFile = File(..., description="The PDF file to upload and ingest."),
) -> UploadKnowledgeResponse:
    """
    Ingest an uploaded PDF file into the specified bot's knowledge base.

    The file is streamed to a temporary directory, ingested, then deleted
    regardless of success or failure.
    """
    _get_bot_or_404(bot_id)

    # Validate content type loosely.
    filename = file.filename or "upload.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are accepted by this endpoint.",
        )

    # Write upload to a temp file.
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".pdf", prefix=f"bot_{bot_id}_"
        ) as tmp:
            contents = await file.read()
            tmp.write(contents)
            tmp_path = tmp.name

        logger.debug(
            "upload_knowledge_file: saved upload '%s' to temp path '%s'.",
            filename,
            tmp_path,
        )

        km = KnowledgeManager(bot_id=bot_id)
        chunks_added = km.ingest_pdf(tmp_path)

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except Exception as exc:
        logger.error(
            "upload_knowledge_file: ingestion failed for bot='%s' file='%s' — %s",
            bot_id,
            filename,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"PDF ingestion failed: {exc}",
        )
    finally:
        # Always clean up the temp file.
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.unlink(tmp_path)
                logger.debug(
                    "upload_knowledge_file: removed temp file '%s'.", tmp_path
                )
            except OSError as exc:
                logger.warning(
                    "upload_knowledge_file: could not remove temp file '%s' — %s",
                    tmp_path,
                    exc,
                )

    logger.info(
        "upload_knowledge_file: ingested %d chunk(s) from '%s' for bot='%s'.",
        chunks_added,
        filename,
        bot_id,
    )
    return UploadKnowledgeResponse(
        bot_id=bot_id,
        message=f"PDF '{filename}' ingested successfully.",
        chunks_added=chunks_added,
    )


# ---------------------------------------------------------------------------
# GET /knowledge/{bot_id}/stats
# ---------------------------------------------------------------------------


@router.get(
    "/knowledge/{bot_id}/stats",
    summary="Get knowledge base statistics",
    description=(
        "Return the number of stored document chunks and collection metadata "
        "for the specified bot's knowledge base."
    ),
)
async def get_knowledge_stats(bot_id: str) -> Dict[str, Any]:
    """Return ChromaDB collection statistics for a bot's knowledge base."""
    _get_bot_or_404(bot_id)

    try:
        km = KnowledgeManager(bot_id=bot_id)
        stats = km.get_stats()
    except Exception as exc:
        logger.error(
            "get_knowledge_stats: failed for bot='%s' — %s", bot_id, exc
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve knowledge stats: {exc}",
        )

    return stats
