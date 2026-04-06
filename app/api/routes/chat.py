# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

"""
Chat routes.

Endpoints:
    POST /chat — Send a user message to a registered bot and receive a reply.
"""

from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, HTTPException, status

from app.api.schemas import ChatRequest, ChatResponse
from app.core.agent_builder import AgentBuilder
from app.core.execution_engine import ExecutionEngine
from app.core.knowledge_manager import KnowledgeManager
from app.core.memory_manager import MemoryManager
from app.storage.bot_registry import BotRegistry

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Chat"])

# Module-level singletons shared across requests.
_registry = BotRegistry()
_agent_builder = AgentBuilder()
_execution_engine = ExecutionEngine()


# ---------------------------------------------------------------------------
# POST /chat
# ---------------------------------------------------------------------------


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Send a message to a bot",
    description=(
        "Route a user message to the specified bot. The engine will apply "
        "conversational memory, optional RAG context, and optional tool use "
        "before returning the assistant's reply."
    ),
)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Process a chat turn for the given bot and session.

    Steps:
    1. Validate the bot exists in the registry.
    2. Resolve or create a session_id.
    3. Initialise and hydrate MemoryManager for this session.
    4. Optionally initialise KnowledgeManager if the bot has RAG.
    5. Build the agent spec from the bot config.
    6. Run ExecutionEngine to get the response.
    7. Return ChatResponse.
    """

    # ------------------------------------------------------------------
    # Step 1: Resolve bot
    # ------------------------------------------------------------------
    instance = _registry.get_bot(request.bot_id)
    if instance is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bot '{request.bot_id}' not found. Register it first via POST /create-bot.",
        )

    if not instance.is_active:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Bot '{request.bot_id}' is currently inactive.",
        )

    # ------------------------------------------------------------------
    # Step 2: Resolve or create session_id
    # ------------------------------------------------------------------
    session_id: str = (
        request.session_id.strip()
        if request.session_id and request.session_id.strip()
        else str(uuid.uuid4())
    )

    # ------------------------------------------------------------------
    # Step 3: Initialise MemoryManager and load persisted history
    # ------------------------------------------------------------------
    try:
        memory_manager = MemoryManager(
            bot_id=request.bot_id,
            session_id=session_id,
            memory_type=instance.config.memory_type,
        )
        memory_manager.load_from_disk()
    except Exception as exc:
        logger.error(
            "chat: failed to initialise MemoryManager for bot='%s' "
            "session='%s' — %s",
            request.bot_id,
            session_id,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to initialise session memory: {exc}",
        )

    # ------------------------------------------------------------------
    # Step 4: Initialise KnowledgeManager if bot has RAG
    # ------------------------------------------------------------------
    knowledge_manager: KnowledgeManager | None = None
    if "rag" in instance.config.capabilities:
        try:
            knowledge_manager = KnowledgeManager(bot_id=request.bot_id)
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning(
                "chat: KnowledgeManager init failed for bot='%s' — %s. "
                "Proceeding without RAG.",
                request.bot_id,
                exc,
            )

    # ------------------------------------------------------------------
    # Step 5: Build agent spec
    # ------------------------------------------------------------------
    try:
        agent_spec = _agent_builder.build(instance.config)
    except Exception as exc:
        logger.error("chat: AgentBuilder.build failed for bot='%s' — %s", request.bot_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to build agent spec: {exc}",
        )

    # ------------------------------------------------------------------
    # Step 6: Run execution engine
    # ------------------------------------------------------------------
    try:
        result = _execution_engine.run(
            agent_spec=agent_spec,
            user_message=request.message,
            memory_manager=memory_manager,
            knowledge_manager=knowledge_manager,
        )
    except Exception as exc:
        logger.error(
            "chat: ExecutionEngine.run raised for bot='%s' — %s",
            request.bot_id,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Execution engine error: {exc}",
        )

    # ------------------------------------------------------------------
    # Step 7: Return response
    # ------------------------------------------------------------------
    return ChatResponse(
        bot_id=request.bot_id,
        session_id=session_id,
        response=result["response"],
        sources=result.get("sources") or None,
    )
