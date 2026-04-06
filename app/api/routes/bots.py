# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

"""
Bot management routes.

Endpoints:
    POST   /create-bot          — Register a new bot.
    GET    /list-bots           — List all registered bots.
    GET    /bots/{bot_id}       — Get details for a specific bot.
    DELETE /bots/{bot_id}       — Remove a bot from the registry.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, status

from app.api.schemas import CreateBotRequest, CreateBotResponse, ListBotsResponse
from app.core.agent_builder import AgentBuilder
from app.core.config_parser import ConfigParser
from app.core.knowledge_manager import KnowledgeManager
from app.models.bot import BotInstance
from app.storage.bot_registry import BotRegistry

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Bots"])

# Module-level singletons — safe because FastAPI runs in a single process.
_config_parser = ConfigParser()
_agent_builder = AgentBuilder()
_registry = BotRegistry()


# ---------------------------------------------------------------------------
# POST /create-bot
# ---------------------------------------------------------------------------


@router.post(
    "/create-bot",
    response_model=CreateBotResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new bot",
    description=(
        "Parse the supplied configuration dict into a BotConfig, build an "
        "agent specification, optionally initialise a KnowledgeManager for "
        "RAG-enabled bots, and persist the bot in the registry."
    ),
)
async def create_bot(request: CreateBotRequest) -> CreateBotResponse:
    """Register a new custom bot from a raw configuration dict."""

    # 1. Parse and validate the raw config dict.
    try:
        config = _config_parser.parse(request.config)
    except (TypeError, ValueError) as exc:
        logger.warning("create_bot: config validation failed — %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )

    # 2. Build the agent specification (used at chat time).
    try:
        agent_spec = _agent_builder.build(config)
    except Exception as exc:
        logger.error("create_bot: AgentBuilder.build failed — %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to build agent spec: {exc}",
        )

    # 3. Create and register the BotInstance.
    instance = BotInstance(bot_id=config.bot_id, config=config)
    try:
        _registry.register_bot(instance)
    except ValueError as exc:
        # Bot ID already exists.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )

    # 4. If "rag" is in capabilities, eagerly initialise the KnowledgeManager
    #    so that the ChromaDB collection is created and any inline knowledge
    #    sources are ingested immediately.
    if "rag" in config.capabilities:
        try:
            km = KnowledgeManager(bot_id=config.bot_id)
            for source in config.knowledge_sources:
                if source.type == "text":
                    km.ingest_text(source.value, metadata={"source": "config"})
                elif source.type == "url":
                    km.ingest_url(source.value)
                elif source.type == "pdf":
                    km.ingest_pdf(source.value)
            logger.info(
                "create_bot: KnowledgeManager initialised for bot '%s'.",
                config.bot_id,
            )
        except Exception as exc:  # pylint: disable=broad-except
            # Knowledge ingestion failure is non-fatal — the bot is still
            # registered and can be used once knowledge is uploaded separately.
            logger.warning(
                "create_bot: knowledge ingestion partially failed for bot "
                "'%s' — %s",
                config.bot_id,
                exc,
            )

    logger.info("create_bot: bot '%s' registered successfully.", config.bot_id)
    return CreateBotResponse(
        bot_id=config.bot_id,
        name=config.name,
        message=f"Bot '{config.name}' registered successfully.",
        created_at=instance.created_at,
    )


# ---------------------------------------------------------------------------
# GET /list-bots
# ---------------------------------------------------------------------------


@router.get(
    "/list-bots",
    response_model=ListBotsResponse,
    summary="List all registered bots",
    description="Return a summary list of every bot currently in the registry.",
)
async def list_bots() -> ListBotsResponse:
    """Return all registered bots with their summary metadata."""
    instances = _registry.list_bots()
    bots_summary = [
        {
            "bot_id": inst.bot_id,
            "name": inst.config.name,
            "domain": inst.config.domain,
            "capabilities": list(inst.config.capabilities),
            "model": inst.config.model,
            "memory_type": inst.config.memory_type,
            "is_active": inst.is_active,
            "created_at": inst.created_at.isoformat(),
        }
        for inst in instances
    ]
    return ListBotsResponse(bots=bots_summary)


# ---------------------------------------------------------------------------
# GET /bots/{bot_id}
# ---------------------------------------------------------------------------


@router.get(
    "/bots/{bot_id}",
    summary="Get bot details",
    description="Retrieve full configuration and metadata for a specific bot.",
)
async def get_bot(bot_id: str) -> Dict[str, Any]:
    """Return the full BotInstance details for *bot_id*."""
    instance = _registry.get_bot(bot_id)
    if instance is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bot '{bot_id}' not found.",
        )

    return {
        "bot_id": instance.bot_id,
        "name": instance.config.name,
        "domain": instance.config.domain,
        "personality": instance.config.personality,
        "capabilities": list(instance.config.capabilities),
        "knowledge_sources": [
            {"type": ks.type, "value": ks.value}
            for ks in instance.config.knowledge_sources
        ],
        "memory_type": instance.config.memory_type,
        "output_style": instance.config.output_style,
        "model": instance.config.model,
        "temperature": instance.config.temperature,
        "is_active": instance.is_active,
        "created_at": instance.created_at.isoformat(),
    }


# ---------------------------------------------------------------------------
# DELETE /bots/{bot_id}
# ---------------------------------------------------------------------------


@router.delete(
    "/bots/{bot_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a bot",
    description="Remove a bot from the registry and delete its persisted config.",
)
async def delete_bot(bot_id: str) -> Dict[str, str]:
    """Delete the bot identified by *bot_id*."""
    deleted = _registry.delete_bot(bot_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bot '{bot_id}' not found.",
        )
    logger.info("delete_bot: bot '%s' deleted.", bot_id)
    return {"message": f"Bot '{bot_id}' deleted successfully."}
