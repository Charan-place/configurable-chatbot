# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

"""
ConfigParser: validates and constructs a BotConfig from a raw dict.

Responsibilities:
- Parse a raw dict into a typed, validated BotConfig instance.
- Raise clear ValueError messages for missing or disallowed values.
- Validate capabilities and memory_type against allowed sets.
- Auto-generate a unique bot_id from a bot name when one is not supplied.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Dict, List

from pydantic import ValidationError

from app.models.bot import BotConfig, KnowledgeSource

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Allowed value sets
# ---------------------------------------------------------------------------

_ALLOWED_CAPABILITIES: frozenset = frozenset({"qa", "tools", "rag"})
_ALLOWED_MEMORY_TYPES: frozenset = frozenset({"buffer", "summary", "none"})
_ALLOWED_OUTPUT_STYLES: frozenset = frozenset({"formal", "casual", "technical"})

# Regex for stripping non-slug characters when building auto-generated IDs.
_SLUG_RE = re.compile(r"[^a-z0-9\-]")

# Required top-level fields that must be present and non-empty.
_REQUIRED_FIELDS: tuple = ("name", "domain", "personality")


class ConfigParser:
    """
    Parses and validates raw configuration dictionaries into :class:`BotConfig`
    instances.

    Usage::

        parser = ConfigParser()
        config = parser.parse({
            "name": "Acme Support Bot",
            "domain": "customer-support",
            "personality": "Helpful and concise.",
            "capabilities": ["qa", "rag"],
        })
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, raw_config: Dict[str, Any]) -> BotConfig:
        """
        Validate *raw_config* and return a fully populated :class:`BotConfig`.

        Args:
            raw_config: Arbitrary dict, typically from an API request body or
                        a YAML/JSON configuration file.

        Returns:
            A validated :class:`~app.models.bot.BotConfig` instance.

        Raises:
            TypeError:  If *raw_config* is not a dict.
            ValueError: If any required field is missing, empty, or carries an
                        unsupported value.
        """
        if not isinstance(raw_config, dict):
            raise TypeError(
                f"raw_config must be a dict; got {type(raw_config).__name__}."
            )

        # Work on a shallow copy to avoid mutating the caller's data.
        data: Dict[str, Any] = dict(raw_config)

        # ---- Required fields -------------------------------------------
        for field in _REQUIRED_FIELDS:
            value = data.get(field)
            if not value or not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Missing or empty required field: '{field}'. "
                    f"A non-empty string is required."
                )

        name: str = data["name"].strip()
        domain: str = data["domain"].strip()
        personality: str = data["personality"].strip()

        # ---- Capabilities ----------------------------------------------
        capabilities: List[str] = data.get("capabilities", [])
        self.validate_capabilities(capabilities)

        # ---- Memory type -----------------------------------------------
        memory_type: str = data.get("memory_type", "buffer")
        self.validate_memory_type(memory_type)

        # ---- Output style ----------------------------------------------
        output_style: str = data.get("output_style", "formal")
        if output_style not in _ALLOWED_OUTPUT_STYLES:
            raise ValueError(
                f"Invalid output_style '{output_style}'. "
                f"Allowed values: {sorted(_ALLOWED_OUTPUT_STYLES)}."
            )

        # ---- Model -----------------------------------------------------
        model: str = data.get("model", "gpt-3.5-turbo")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("'model' must be a non-empty string.")
        model = model.strip()

        # ---- Temperature -----------------------------------------------
        raw_temp = data.get("temperature", 0.7)
        try:
            temperature = float(raw_temp)
        except (TypeError, ValueError):
            raise ValueError(
                f"'temperature' must be a number; got {raw_temp!r}."
            )
        if not (0.0 <= temperature <= 2.0):
            raise ValueError(
                f"'temperature' must be between 0.0 and 2.0; got {temperature}."
            )

        # ---- bot_id: use provided value or auto-generate ---------------
        bot_id: str = str(data.get("bot_id", "")).strip()
        if not bot_id:
            bot_id = self.generate_bot_id(name)
            logger.info(
                "ConfigParser.parse: auto-generated bot_id='%s' for bot '%s'.",
                bot_id,
                name,
            )

        # ---- knowledge_sources -----------------------------------------
        raw_sources = data.get("knowledge_sources", [])
        if not isinstance(raw_sources, list):
            raise ValueError("'knowledge_sources' must be a list.")

        knowledge_sources: List[KnowledgeSource] = []
        for idx, src in enumerate(raw_sources):
            if not isinstance(src, dict):
                raise ValueError(
                    f"knowledge_sources[{idx}] must be a dict with 'type' and 'value'."
                )
            src_type = str(src.get("type", "")).strip()
            src_value = str(src.get("value", "")).strip()
            if not src_type:
                raise ValueError(
                    f"knowledge_sources[{idx}]: 'type' is required and must be non-empty."
                )
            if not src_value:
                raise ValueError(
                    f"knowledge_sources[{idx}]: 'value' is required and must be non-empty."
                )
            knowledge_sources.append(KnowledgeSource(type=src_type, value=src_value))

        # ---- Assemble and validate via Pydantic ------------------------
        try:
            config = BotConfig(
                bot_id=bot_id,
                name=name,
                domain=domain,
                personality=personality,
                capabilities=capabilities,
                knowledge_sources=knowledge_sources,
                memory_type=memory_type,
                output_style=output_style,
                model=model,
                temperature=temperature,
            )
        except ValidationError as exc:
            logger.error(
                "ConfigParser.parse: Pydantic validation failed for bot_id='%s': %s",
                bot_id,
                exc,
            )
            raise ValueError(
                f"BotConfig validation error for bot '{name}': {exc}"
            ) from exc

        logger.info(
            "ConfigParser.parse: successfully parsed config for bot '%s' (id=%s).",
            name,
            bot_id,
        )
        return config

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def validate_capabilities(self, capabilities: list) -> None:
        """
        Ensure every entry in *capabilities* is a supported capability flag.

        Args:
            capabilities: List of capability strings to validate.

        Raises:
            ValueError: If *capabilities* is not a list, or contains any
                        unsupported value.
        """
        if not isinstance(capabilities, list):
            raise ValueError(
                f"'capabilities' must be a list; got {type(capabilities).__name__}."
            )
        unsupported = [c for c in capabilities if c not in _ALLOWED_CAPABILITIES]
        if unsupported:
            raise ValueError(
                f"Unsupported capabilities: {unsupported}. "
                f"Allowed values: {sorted(_ALLOWED_CAPABILITIES)}."
            )

    def validate_memory_type(self, memory_type: str) -> None:
        """
        Ensure *memory_type* is one of the supported memory strategies.

        Args:
            memory_type: Memory strategy string to validate.

        Raises:
            ValueError: If *memory_type* is not in the allowed set.
        """
        if memory_type not in _ALLOWED_MEMORY_TYPES:
            raise ValueError(
                f"Invalid memory_type '{memory_type}'. "
                f"Allowed values: {sorted(_ALLOWED_MEMORY_TYPES)}."
            )

    # ------------------------------------------------------------------
    # ID generation
    # ------------------------------------------------------------------

    @staticmethod
    def generate_bot_id(name: str) -> str:
        """
        Generate a unique bot_id derived from *name*.

        The ID is constructed as ``<slugified_name>-<short_uuid>``, where the
        short UUID is the first 8 characters of a UUID4 hex string.  This
        produces IDs that are human-readable and collision-resistant.

        Args:
            name: Human-readable bot name used as the ID prefix.

        Returns:
            A lowercase, hyphen-separated unique identifier string,
            e.g. ``"acme-support-bot-a3f7c2b1"``.

        Raises:
            ValueError: If *name* is empty or not a string.
        """
        if not name or not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string to generate a bot_id.")

        slug = _SLUG_RE.sub("", name.strip().lower().replace(" ", "-")).strip("-")
        short_suffix = uuid.uuid4().hex[:8]
        return f"{slug}-{short_suffix}"
