# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

"""
MemoryManager: per-session conversation memory for the custom-bot platform.

Supports three memory strategies:

* ``buffer``  — keeps the full history but returns only the last 10 messages
                as context.
* ``summary`` — returns the last 3 messages prefixed with a truncated summary
                of earlier turns.  (A real summarisation LLM call can replace
                the mock implementation later.)
* ``none``    — no conversation history is injected into the prompt.

Each instance is tied to a single (bot_id, session_id) pair and should
be created fresh per session — it is *not* a singleton.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, List

logger = logging.getLogger(__name__)

# Supported memory strategy identifiers.
_VALID_TYPES = frozenset({"buffer", "summary", "none"})

# Maximum messages returned by the buffer strategy.
_BUFFER_WINDOW = 10

# Number of recent messages kept verbatim in the summary strategy.
_SUMMARY_RECENT = 3

# Global in-memory store:  {(bot_id, session_id): [{"role": ..., "content": ...}, ...]}
_STORE: Dict[tuple, List[dict]] = {}


class MemoryManager:
    """
    Manages conversation history for a single bot session.

    Args:
        bot_id:      Unique identifier for the bot.
        session_id:  Unique identifier for the session within that bot.
        memory_type: One of ``"buffer"``, ``"summary"``, or ``"none"``.

    Raises:
        ValueError: If *memory_type* is not one of the supported values.
    """

    def __init__(
        self,
        bot_id: str,
        session_id: str,
        memory_type: str = "buffer",
    ) -> None:
        if not bot_id or not isinstance(bot_id, str):
            raise ValueError("bot_id must be a non-empty string.")
        if not session_id or not isinstance(session_id, str):
            raise ValueError("session_id must be a non-empty string.")
        if memory_type not in _VALID_TYPES:
            raise ValueError(
                f"memory_type must be one of {sorted(_VALID_TYPES)}; "
                f"got '{memory_type}'."
            )

        self.bot_id = bot_id
        self.session_id = session_id
        self.memory_type = memory_type
        self._key: tuple = (bot_id, session_id)

        # Ensure a history list exists in the global store for this session.
        if self._key not in _STORE:
            _STORE[self._key] = []

        logger.debug(
            "MemoryManager: initialised (bot_id=%s, session_id=%s, type=%s).",
            bot_id,
            session_id,
            memory_type,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @property
    def _history(self) -> List[dict]:
        """Direct reference to this session's history list in _STORE."""
        return _STORE[self._key]

    @staticmethod
    def _validated_message(role: str, content: str) -> dict:
        """Return a sanitised message dict, raising on bad input."""
        if not isinstance(role, str) or not role.strip():
            raise ValueError("role must be a non-empty string.")
        if not isinstance(content, str):
            raise ValueError("content must be a string.")
        return {"role": role.strip(), "content": content}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_message(self, role: str, content: str) -> None:
        """
        Append a message to the session history.

        Args:
            role:    Speaker role (e.g. ``"user"``, ``"assistant"``,
                     ``"system"``).
            content: Message body.  May be an empty string.
        """
        msg = self._validated_message(role, content)
        self._history.append(msg)
        logger.debug(
            "add_message: [%s/%s] role=%s len=%d",
            self.bot_id,
            self.session_id,
            role,
            len(content),
        )

    def get_history(self) -> List[dict]:
        """
        Return the complete message history for this session.

        Returns:
            Shallow copy of the full history list so callers cannot mutate
            the internal store directly.
        """
        return list(self._history)

    def get_context_messages(self) -> List[dict]:
        """
        Return the subset of history to inject into the next LLM prompt.

        Strategy behaviour:

        * ``buffer``  — last :data:`_BUFFER_WINDOW` messages (default 10).
        * ``summary`` — last :data:`_SUMMARY_RECENT` messages (default 3)
                        preceded by a synthetic summary message that
                        condenses earlier turns.
        * ``none``    — empty list.

        Returns:
            List of ``{"role": str, "content": str}`` dicts.
        """
        if self.memory_type == "none":
            return []

        history = self._history

        if self.memory_type == "buffer":
            return list(history[-_BUFFER_WINDOW:])

        # --- summary strategy ---
        if len(history) <= _SUMMARY_RECENT:
            # Not enough history to summarise; return everything.
            return list(history)

        recent = history[-_SUMMARY_RECENT:]
        older = history[:-_SUMMARY_RECENT]

        summary_text = self._mock_summarise(older)
        summary_message = {
            "role": "system",
            "content": f"Earlier summary: {summary_text}",
        }
        return [summary_message] + list(recent)

    def clear(self) -> None:
        """
        Reset the session history to an empty list.

        The (bot_id, session_id) key is kept in the global store so the
        instance remains usable after clearing.
        """
        _STORE[self._key] = []
        logger.info(
            "MemoryManager.clear: history cleared for [%s/%s].",
            self.bot_id,
            self.session_id,
        )

    def save_to_disk(self, base_dir: str = "data/bots") -> str:
        """
        Persist the session history as a JSON file.

        The file is written to::

            {base_dir}/{bot_id}/sessions/{session_id}.json

        Args:
            base_dir: Root directory for bot data (default ``"data/bots"``).

        Returns:
            Absolute path of the written file.

        Raises:
            OSError: If the directory cannot be created or the file cannot
                     be written.
        """
        session_dir = os.path.join(base_dir, self.bot_id, "sessions")
        os.makedirs(session_dir, exist_ok=True)

        file_path = os.path.join(session_dir, f"{self.session_id}.json")
        payload = {
            "bot_id": self.bot_id,
            "session_id": self.session_id,
            "memory_type": self.memory_type,
            "history": self._history,
        }

        try:
            with open(file_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
        except OSError as exc:
            logger.error(
                "save_to_disk: failed to write '%s' — %s", file_path, exc
            )
            raise

        logger.info(
            "save_to_disk: session [%s/%s] saved to '%s'.",
            self.bot_id,
            self.session_id,
            file_path,
        )
        return os.path.abspath(file_path)

    def load_from_disk(self, base_dir: str = "data/bots") -> bool:
        """
        Load session history from disk, replacing the current in-memory state.

        If the file does not exist the current (possibly empty) history is
        left unchanged and the method returns ``False``.

        Args:
            base_dir: Root directory for bot data (default ``"data/bots"``).

        Returns:
            ``True`` if history was successfully loaded, ``False`` if the
            session file was not found.

        Raises:
            ValueError: If the JSON file is structurally invalid.
            OSError:    If the file exists but cannot be read.
        """
        file_path = os.path.join(
            base_dir, self.bot_id, "sessions", f"{self.session_id}.json"
        )

        if not os.path.isfile(file_path):
            logger.info(
                "load_from_disk: no saved session found at '%s'.", file_path
            )
            return False

        try:
            with open(file_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except OSError as exc:
            logger.error(
                "load_from_disk: cannot read '%s' — %s", file_path, exc
            )
            raise
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"load_from_disk: '{file_path}' contains invalid JSON: {exc}"
            ) from exc

        history = payload.get("history")
        if not isinstance(history, list):
            raise ValueError(
                f"load_from_disk: 'history' key missing or not a list in '{file_path}'."
            )

        # Validate individual messages before committing to the store.
        validated: List[dict] = []
        for idx, item in enumerate(history):
            if not isinstance(item, dict):
                raise ValueError(
                    f"load_from_disk: message at index {idx} is not a dict."
                )
            role = item.get("role")
            content = item.get("content")
            if not isinstance(role, str) or not role.strip():
                raise ValueError(
                    f"load_from_disk: message at index {idx} has invalid 'role'."
                )
            if not isinstance(content, str):
                raise ValueError(
                    f"load_from_disk: message at index {idx} has invalid 'content'."
                )
            validated.append({"role": role.strip(), "content": content})

        _STORE[self._key] = validated
        logger.info(
            "load_from_disk: loaded %d message(s) for [%s/%s] from '%s'.",
            len(validated),
            self.bot_id,
            self.session_id,
            file_path,
        )
        return True

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _mock_summarise(messages: List[dict]) -> str:
        """
        Produce a lightweight text summary of *messages*.

        This is a placeholder implementation that concatenates truncated
        message snippets.  Replace this method with a real LLM summarisation
        call (e.g. via the OpenAI chat completions API) when available.

        Args:
            messages: List of ``{"role": str, "content": str}`` dicts to
                      summarise.

        Returns:
            A single summary string.
        """
        if not messages:
            return "(no prior context)"

        _MAX_SNIPPET = 80  # characters per message in the summary

        parts: List[str] = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            snippet = content[:_MAX_SNIPPET]
            if len(content) > _MAX_SNIPPET:
                snippet += "..."
            parts.append(f"{role}: {snippet}")

        return " | ".join(parts)
