# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

"""
AgentBuilder: orchestrates the construction of a complete agent specification.

The ``agent_spec`` dict is the single source of truth consumed by the
ExecutionEngine for every LLM call.  It is assembled by delegating to:

- :class:`~app.core.prompt_builder.PromptBuilder` — for the system prompt.
- :class:`~app.core.tool_manager.ToolManager`    — for tool definitions.

Schema of the returned ``agent_spec``::

    {
        "bot_id":        str,
        "system_prompt": str,
        "tools":         List[dict],  # OpenAI function-calling format
        "model":         str,
        "temperature":   float,
        "memory_type":   str,
        "has_rag":       bool,
    }
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from app.models.bot import BotConfig
from app.core.prompt_builder import PromptBuilder
from app.core.tool_manager import ToolManager

logger = logging.getLogger(__name__)


class AgentBuilder:
    """
    Constructs a complete agent specification dict from a :class:`BotConfig`.

    This class orchestrates :class:`PromptBuilder` and :class:`ToolManager`
    so the caller only needs to provide a validated config.

    Usage::

        builder = AgentBuilder()
        agent_spec = builder.build(config)
    """

    def __init__(self) -> None:
        self._prompt_builder = PromptBuilder()
        self._tool_manager = ToolManager()

    def build(self, config: BotConfig) -> Dict[str, Any]:
        """
        Build and return a complete agent specification dictionary.

        Steps:
        1. Delegates to :meth:`PromptBuilder.build_system_prompt` to generate
           a dynamic system prompt from the config fields.
        2. Delegates to :meth:`ToolManager.get_tools_for_config` to assemble
           OpenAI-compatible tool definitions for the bot's capabilities.
        3. Packages all fields into the ``agent_spec`` dict.

        Args:
            config: A validated :class:`~app.models.bot.BotConfig` instance.

        Returns:
            An ``agent_spec`` dict with the following keys:

            - ``bot_id``        (str)        — Unique bot identifier.
            - ``system_prompt`` (str)        — Dynamic system prompt.
            - ``tools``         (List[dict]) — OpenAI tool definitions.
            - ``model``         (str)        — LLM model identifier.
            - ``temperature``   (float)      — Sampling temperature.
            - ``memory_type``   (str)        — Memory strategy.
            - ``has_rag``       (bool)       — Whether RAG is enabled.

        Raises:
            TypeError: If *config* is not a :class:`BotConfig` instance.
        """
        if not isinstance(config, BotConfig):
            raise TypeError(
                f"AgentBuilder.build expects a BotConfig instance; "
                f"got {type(config).__name__}."
            )

        capabilities: List[str] = list(config.capabilities)
        has_rag: bool = "rag" in capabilities

        # ---- Build system prompt via PromptBuilder ----------------------
        system_prompt: str = self._prompt_builder.build_system_prompt(config)

        # ---- Append tool instructions if "tools" capability is active --
        if "tools" in capabilities:
            tool_names = ["web_search", "calculator", "datetime_tool", "summarizer"]
            tool_instructions = self._prompt_builder.build_tool_instructions(tool_names)
            if tool_instructions:
                system_prompt = f"{system_prompt}\n\n{tool_instructions}"

        # ---- Get tool definitions via ToolManager ----------------------
        tools: List[Dict[str, Any]] = self._tool_manager.get_tools_for_config(capabilities)

        logger.debug(
            "AgentBuilder.build: attached %d tool(s) to bot '%s'.",
            len(tools),
            config.bot_id,
        )

        # ---- Assemble the agent spec -----------------------------------
        agent_spec: Dict[str, Any] = {
            "bot_id":        config.bot_id,
            "system_prompt": system_prompt,
            "tools":         tools,
            "model":         config.model,
            "temperature":   config.temperature,
            "memory_type":   config.memory_type,
            "has_rag":       has_rag,
        }

        logger.info(
            "AgentBuilder.build: agent_spec built for bot_id='%s' "
            "(model=%s, has_rag=%s, tools=%d, memory=%s).",
            config.bot_id,
            config.model,
            has_rag,
            len(tools),
            config.memory_type,
        )
        return agent_spec
