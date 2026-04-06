# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

"""
ExecutionEngine: the central LLM orchestration layer.

Responsibilities:
- Build a full messages list from the agent spec, memory context, optional RAG
  context, and the user's input.
- Call the OpenAI Chat Completions API (openai >= 1.0.0 client interface).
- Handle tool_calls: when the model requests a tool, dispatch via ToolManager,
  append the result, and make a second completion call.
- Persist the user turn and assistant reply via MemoryManager.
- Return a structured result dict with the response text, source references,
  and the list of any tool calls made.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

from app.core.knowledge_manager import KnowledgeManager
from app.core.memory_manager import MemoryManager
from app.core.prompt_builder import PromptBuilder
from app.core.tool_manager import ToolManager

logger = logging.getLogger(__name__)


class ExecutionEngine:
    """
    Orchestrates a single conversational turn for a registered bot.

    One instance can be shared across requests (it is thread-safe as long as
    the OpenAI client itself is thread-safe, which it is for the default
    ``httpx``-backed implementation).

    Args:
        openai_api_key: Optional API key override.  When omitted the key is
                        read from the ``OPENAI_API_KEY`` environment variable.
    """

    def __init__(self, openai_api_key: Optional[str] = None) -> None:
        try:
            from openai import OpenAI  # type: ignore

            api_key = openai_api_key or os.environ.get("OPENAI_API_KEY", "")
            self._client = OpenAI(api_key=api_key)
            logger.info("ExecutionEngine: OpenAI client initialised.")
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required. "
                "Install it with: pip install openai>=1.0.0"
            ) from exc

        self._tool_manager = ToolManager()
        self._prompt_builder = PromptBuilder()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        agent_spec: Dict[str, Any],
        user_message: str,
        memory_manager: MemoryManager,
        knowledge_manager: Optional[KnowledgeManager] = None,
    ) -> Dict[str, Any]:
        """
        Execute a single conversational turn and return the result.

        Workflow:
        1. Optionally retrieve RAG context and build an enriched user message.
        2. Assemble the full messages list for the completion call.
        3. Call OpenAI chat completions.
        4. If the model requests tool calls, execute each via ToolManager and
           make a second completion call with the tool results appended.
        5. Persist the turn in MemoryManager and save to disk.
        6. Return a result dict.

        Args:
            agent_spec:        The agent specification produced by
                               :class:`~app.core.agent_builder.AgentBuilder`.
            user_message:      The raw input from the end user.
            memory_manager:    The :class:`MemoryManager` for this session.
            knowledge_manager: An optional :class:`KnowledgeManager` instance.
                               When ``agent_spec["has_rag"]`` is ``True`` and
                               this argument is provided, relevant documents are
                               retrieved and injected as context.

        Returns:
            A dict with the following keys:

            ``response``
                The assistant's reply as a plain string.
            ``sources``
                List of source strings retrieved from the knowledge base
                (empty when RAG is not active).
            ``tool_calls_made``
                List of tool names invoked during this turn (empty when no
                tools were called).
        """
        sources: List[str] = []
        tool_calls_made: List[str] = []

        # ------------------------------------------------------------------
        # Step 1: RAG context injection
        # ------------------------------------------------------------------
        user_message_with_context = user_message
        if agent_spec.get("has_rag") and knowledge_manager is not None:
            try:
                docs = knowledge_manager.retrieve(user_message)
                if docs:
                    sources = docs
                    context = self._prompt_builder.build_context_prompt(docs)
                    user_message_with_context = (
                        self._prompt_builder.build_user_message_with_context(
                            user_message, context
                        )
                    )
                    logger.debug(
                        "ExecutionEngine.run: injected %d RAG chunk(s).", len(docs)
                    )
            except Exception as exc:  # pylint: disable=broad-except
                logger.warning(
                    "ExecutionEngine.run: RAG retrieval failed — %s. "
                    "Proceeding without context.",
                    exc,
                )

        # ------------------------------------------------------------------
        # Step 2: Build messages list
        # ------------------------------------------------------------------
        system_prompt: str = agent_spec.get("system_prompt", "You are a helpful assistant.")
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt}
        ]
        messages.extend(memory_manager.get_context_messages())
        messages.append({"role": "user", "content": user_message_with_context})

        # ------------------------------------------------------------------
        # Step 3: First completion call
        # ------------------------------------------------------------------
        model: str = agent_spec.get("model", "gpt-3.5-turbo")
        temperature: float = float(agent_spec.get("temperature", 0.7))
        tools: List[Dict[str, Any]] = agent_spec.get("tools", [])

        try:
            completion_kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
            }
            if tools:
                completion_kwargs["tools"] = tools
                completion_kwargs["tool_choice"] = "auto"

            response = self._client.chat.completions.create(**completion_kwargs)
            assistant_message = response.choices[0].message

        except Exception as exc:  # pylint: disable=broad-except
            logger.error("ExecutionEngine.run: OpenAI API call failed — %s", exc)
            return {
                "response": (
                    f"I'm sorry, I encountered an error while processing your request. "
                    f"Please try again. (Error: {exc})"
                ),
                "sources": sources,
                "tool_calls_made": tool_calls_made,
            }

        # ------------------------------------------------------------------
        # Step 4: Handle tool calls
        # ------------------------------------------------------------------
        if assistant_message.tool_calls:
            # Append the assistant's message (with tool_calls) to the thread.
            messages.append(assistant_message.model_dump(exclude_none=True))

            for tc in assistant_message.tool_calls:
                tool_name = tc.function.name
                tool_calls_made.append(tool_name)

                try:
                    tool_args: Dict[str, Any] = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    tool_args = {}

                logger.info(
                    "ExecutionEngine.run: calling tool '%s' with args=%s",
                    tool_name,
                    tool_args,
                )
                tool_result = self._tool_manager.execute_tool(tool_name, tool_args)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_result,
                    }
                )

            # Second completion call incorporating tool results.
            try:
                second_kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                }
                if tools:
                    second_kwargs["tools"] = tools
                    second_kwargs["tool_choice"] = "auto"

                second_response = self._client.chat.completions.create(
                    **second_kwargs
                )
                assistant_message = second_response.choices[0].message

            except Exception as exc:  # pylint: disable=broad-except
                logger.error(
                    "ExecutionEngine.run: second OpenAI call failed — %s", exc
                )
                return {
                    "response": (
                        f"I retrieved tool results but encountered an error while "
                        f"formulating a response. (Error: {exc})"
                    ),
                    "sources": sources,
                    "tool_calls_made": tool_calls_made,
                }

        # ------------------------------------------------------------------
        # Step 5 & 6: Persist turn in memory and save to disk
        # ------------------------------------------------------------------
        final_response: str = (
            assistant_message.content or ""
        ).strip()

        try:
            memory_manager.add_message("user", user_message)
            memory_manager.add_message("assistant", final_response)
            memory_manager.save_to_disk()
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning(
                "ExecutionEngine.run: failed to persist memory — %s", exc
            )

        # ------------------------------------------------------------------
        # Step 7: Return result
        # ------------------------------------------------------------------
        return {
            "response": final_response,
            "sources": sources,
            "tool_calls_made": tool_calls_made,
        }
