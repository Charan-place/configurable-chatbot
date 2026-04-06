# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

"""
PromptBuilder: builds system prompts, context blocks, and tool instructions.

Responsibilities:
- build_system_prompt(config)      — dynamic system prompt from BotConfig fields.
- build_context_prompt(docs)       — RAG context block injected into user messages.
- build_tool_instructions(tools)   — natural-language tool usage instructions.
- build_user_message_with_context  — convenience combiner for context + user message.
"""

from __future__ import annotations

import logging
from typing import List

from app.models.bot import BotConfig

logger = logging.getLogger(__name__)

# Maximum characters allowed across all context chunks before truncation.
_MAX_CONTEXT_CHARS = 4_000

# Separator between individual document chunks in the context block.
_CHUNK_SEPARATOR = "\n---\n"

# ---------------------------------------------------------------------------
# Output-style rule sets
# ---------------------------------------------------------------------------

_OUTPUT_STYLE_RULES = {
    "formal": (
        "Respond in a professional, structured manner. "
        "Use complete, grammatically correct sentences. "
        "Avoid slang, contractions, and colloquialisms. "
        "Maintain a respectful and authoritative tone throughout."
    ),
    "casual": (
        "Respond in a friendly, conversational tone. "
        "Keep sentences short and approachable. "
        "Feel free to use contractions (e.g. 'you're', 'it's'). "
        "Be warm, engaging, and easy to understand."
    ),
    "technical": (
        "Respond with precision and technical accuracy. "
        "Use domain-appropriate terminology and jargon where relevant. "
        "Include specific details, figures, and references when available. "
        "Prefer structured formats (lists, code blocks) over prose when clarity demands it."
    ),
}

# Capability descriptions injected into the system prompt.
_CAPABILITY_NOTES = {
    "qa": "You specialise in answering questions clearly, accurately, and concisely.",
    "tools": (
        "You have access to a set of tools. "
        "Use them when they genuinely help answer the user's request. "
        "Always explain what you are doing when invoking a tool."
    ),
    "rag": (
        "You have access to a curated knowledge base via retrieval-augmented generation (RAG). "
        "You will be given relevant context. Use it to answer accurately. "
        "Ground your responses in the provided material and cite sources where possible."
    ),
}


class PromptBuilder:
    """
    Stateless helper that assembles all prompt strings for the platform.

    All methods are instance methods for consistency with the rest of the
    platform, but the class holds no mutable state and is safe to share
    across concurrent requests.
    """

    # ------------------------------------------------------------------
    # System prompt
    # ------------------------------------------------------------------

    def build_system_prompt(self, config: BotConfig) -> str:
        """
        Dynamically generate a detailed system prompt from a BotConfig.

        The prompt includes:
        - The bot's role and operating domain.
        - Its personality traits.
        - Output style rules (formal / casual / technical).
        - A section listing all enabled capabilities.
        - A RAG note if ``"rag"`` is in capabilities.
        - A domain-constraint reminder.

        Args:
            config: A validated :class:`~app.models.bot.BotConfig` instance.

        Returns:
            A multi-line system prompt string ready to be placed as the
            first ``{"role": "system", ...}`` message in the messages list.

        Raises:
            TypeError: If *config* is not a BotConfig instance.
        """
        if not isinstance(config, BotConfig):
            raise TypeError(
                f"build_system_prompt expects a BotConfig; got {type(config).__name__}."
            )

        # ---- Role and domain -------------------------------------------
        lines: List[str] = [
            f"You are {config.name}, an AI assistant operating in the {config.domain} domain.",
            "",
        ]

        # ---- Personality -----------------------------------------------
        lines += [
            "## Personality",
            config.personality,
            "",
        ]

        # ---- Output style rules ----------------------------------------
        style_rule = _OUTPUT_STYLE_RULES.get(
            config.output_style,
            _OUTPUT_STYLE_RULES["formal"],
        )
        lines += [
            "## Communication Style",
            style_rule,
            "",
        ]

        # ---- Enabled capabilities --------------------------------------
        capabilities = list(config.capabilities)
        if capabilities:
            lines.append("## Capabilities")
            for cap in ("qa", "tools", "rag"):
                if cap in capabilities:
                    lines.append(f"- {_CAPABILITY_NOTES[cap]}")
            lines.append("")

        # ---- RAG-specific note -----------------------------------------
        if "rag" in capabilities:
            lines += [
                "## Knowledge Base Usage",
                "You will be given relevant context extracted from a curated knowledge base. "
                "Use it to answer accurately. Prefer information from the provided context over "
                "your general training knowledge when they conflict.",
                "",
            ]

        # ---- Domain constraint -----------------------------------------
        lines += [
            "## Constraints",
            f"Stay within the scope of the {config.domain} domain. "
            "If a user's question is outside this domain, politely redirect them "
            "and clarify what topics you are best equipped to assist with.",
        ]

        system_prompt = "\n".join(lines)

        logger.debug(
            "PromptBuilder.build_system_prompt: generated %d-char prompt for bot '%s'.",
            len(system_prompt),
            config.bot_id,
        )
        return system_prompt

    # ------------------------------------------------------------------
    # RAG context block
    # ------------------------------------------------------------------

    def build_context_prompt(self, retrieved_docs: List[str]) -> str:
        """
        Format a list of retrieved document chunks into a context block
        for injection into the user message.

        Steps:
        1. Filters empty / whitespace-only chunks.
        2. Truncates the combined text to at most :data:`_MAX_CONTEXT_CHARS`
           characters to avoid exceeding the model's context window.
        3. Wraps the chunks in a clearly delimited section so the LLM
           understands this content comes from the knowledge base.

        Args:
            retrieved_docs: Text chunks returned by
                            :meth:`~app.core.knowledge_manager.KnowledgeManager.retrieve`.

        Returns:
            A formatted context string ready to be prepended to the user
            message.  Returns an empty string when *retrieved_docs* is
            empty or contains only blank entries.

        Example output::

            [KNOWLEDGE BASE CONTEXT]
            Acme SaaS supports SSO via SAML 2.0 and OAuth 2.0.
            ---
            Contact support@acme.com for enterprise onboarding.
            [END CONTEXT]

            Please use the above context to answer the following question:
        """
        clean_docs = [d.strip() for d in retrieved_docs if d and d.strip()]
        if not clean_docs:
            logger.debug(
                "PromptBuilder.build_context_prompt: no usable docs; returning empty string."
            )
            return ""

        combined = _CHUNK_SEPARATOR.join(clean_docs)

        if len(combined) > _MAX_CONTEXT_CHARS:
            combined = combined[:_MAX_CONTEXT_CHARS] + "\n... [context truncated]"
            logger.debug(
                "PromptBuilder.build_context_prompt: context truncated to %d chars.",
                _MAX_CONTEXT_CHARS,
            )

        context_block = (
            "[KNOWLEDGE BASE CONTEXT]\n"
            f"{combined}\n"
            "[END CONTEXT]\n\n"
            "Please use the above context to answer the following question:"
        )

        logger.debug(
            "PromptBuilder.build_context_prompt: built context block "
            "from %d chunk(s), %d total chars.",
            len(clean_docs),
            len(combined),
        )
        return context_block

    # ------------------------------------------------------------------
    # Tool instructions
    # ------------------------------------------------------------------

    def build_tool_instructions(self, tools: List[str]) -> str:
        """
        Return natural-language instructions for a list of available tool names.

        This string can be appended to the system prompt to inform the model
        about the tools at its disposal and when to use them.

        Args:
            tools: List of tool-name strings, e.g.
                   ``["web_search", "calculator", "datetime_tool"]``.

        Returns:
            A formatted instructions string.  Returns an empty string when
            *tools* is empty.
        """
        if not tools:
            return ""

        _TOOL_DESCRIPTIONS = {
            "web_search": (
                "web_search — Search the internet for current information, news, "
                "or topics outside your training data. "
                "Provide a clear, specific search query."
            ),
            "calculator": (
                "calculator — Evaluate arithmetic expressions accurately. "
                "Use this for any numerical computation to avoid reasoning errors. "
                "Input must be a valid arithmetic expression (e.g. '(15 * 4) / 3 + 7')."
            ),
            "datetime_tool": (
                "datetime_tool — Retrieve the current UTC date and time. "
                "Use this whenever the user asks about the current time, date, or day."
            ),
            "summarizer": (
                "summarizer — Summarise a long piece of text into a concise overview. "
                "Provide the text you want summarised as input."
            ),
        }

        lines: List[str] = [
            "## Available Tools",
            "You have access to the following tools. "
            "Use them when they genuinely improve the quality or accuracy of your response. "
            "Always tell the user when you are invoking a tool and why.",
            "",
        ]

        for tool_name in tools:
            description = _TOOL_DESCRIPTIONS.get(
                tool_name,
                f"{tool_name} — A custom tool available for this bot.",
            )
            lines.append(f"- {description}")

        lines += [
            "",
            "Only invoke a tool when necessary. "
            "Do not call tools speculatively or for information you already know with confidence.",
        ]

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Convenience combiner
    # ------------------------------------------------------------------

    def build_user_message_with_context(
        self, user_message: str, context: str
    ) -> str:
        """
        Combine a RAG context block with the user's raw message.

        Args:
            user_message: The original message from the end user.
            context:      The formatted context string produced by
                          :meth:`build_context_prompt`.  May be empty.

        Returns:
            The final user-message string to include in the messages list
            sent to the LLM.
        """
        if not context:
            return user_message
        return f"{context}\n\n{user_message}"
