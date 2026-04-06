# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from app.models.bot import BotConfig, BotInstance, KnowledgeSource

logger = logging.getLogger(__name__)

_DATA_DIR = os.environ.get("DATA_DIR", "./data")
_BOTS_DIR = Path(_DATA_DIR) / "bots"


class _BotRegistryMeta(type):
    """Thread-safe singleton metaclass for BotRegistry."""

    _instance: Optional["BotRegistry"] = None
    _lock: threading.Lock = threading.Lock()

    def __call__(cls, *args, **kwargs):  # type: ignore[override]
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__call__(*args, **kwargs)
        return cls._instance


class BotRegistry(metaclass=_BotRegistryMeta):
    """
    Singleton registry that manages all registered bot instances.

    Responsibilities:
    - In-memory storage of BotInstance objects keyed by bot_id.
    - Disk persistence of bot configs under data/bots/{bot_id}/config.json.
    - Automatic hydration from disk on first instantiation.
    """

    def __init__(self) -> None:
        # Guard against re-initialisation on subsequent singleton calls.
        if hasattr(self, "_initialised"):
            return
        self._initialised = True

        self._store: Dict[str, BotInstance] = {}
        self._lock = threading.RLock()

        # Ensure the bots directory exists.
        _BOTS_DIR.mkdir(parents=True, exist_ok=True)
        logger.info("BotRegistry: data directory ready at '%s'.", _BOTS_DIR)

        # Hydrate from any previously saved configs.
        self.load_from_disk()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register_bot(self, instance: BotInstance) -> BotInstance:
        """
        Register a BotInstance in memory and persist its config to disk.

        Args:
            instance: A fully constructed BotInstance.

        Returns:
            The registered BotInstance (same object).

        Raises:
            ValueError: If a bot with the same bot_id already exists.
        """
        with self._lock:
            if instance.bot_id in self._store:
                raise ValueError(
                    f"A bot with bot_id '{instance.bot_id}' is already registered. "
                    "Use delete_bot() first if you want to replace it."
                )
            self._store[instance.bot_id] = instance
            self._persist_config(instance)
            logger.info("BotRegistry: registered bot '%s'.", instance.bot_id)
            return instance

    def get_bot(self, bot_id: str) -> Optional[BotInstance]:
        """
        Retrieve a BotInstance by its bot_id.

        Args:
            bot_id: The unique identifier of the bot.

        Returns:
            The BotInstance if found, otherwise None.
        """
        with self._lock:
            return self._store.get(bot_id)

    def list_bots(self) -> List[BotInstance]:
        """
        Return a list of all currently registered BotInstances.

        Returns:
            List of BotInstance objects (copies of internal references).
        """
        with self._lock:
            return list(self._store.values())

    def delete_bot(self, bot_id: str) -> bool:
        """
        Remove a bot from memory and delete its persisted config from disk.

        Args:
            bot_id: The unique identifier of the bot to remove.

        Returns:
            True if the bot was found and deleted, False if it did not exist.
        """
        with self._lock:
            if bot_id not in self._store:
                logger.warning(
                    "BotRegistry: delete_bot called for unknown bot_id '%s'.", bot_id
                )
                return False

            del self._store[bot_id]
            self._remove_config_from_disk(bot_id)
            logger.info("BotRegistry: deleted bot '%s'.", bot_id)
            return True

    def load_from_disk(self) -> int:
        """
        Scan the data/bots/ directory and load any saved bot configs into memory.

        Already-registered bots (by bot_id) are skipped without error, so this
        method is safe to call multiple times.

        Returns:
            The number of bot configs successfully loaded from disk.
        """
        loaded = 0
        if not _BOTS_DIR.exists():
            return loaded

        for bot_dir in sorted(_BOTS_DIR.iterdir()):
            config_path = bot_dir / "config.json"
            if not bot_dir.is_dir() or not config_path.exists():
                continue

            try:
                raw = config_path.read_text(encoding="utf-8")
                data = json.loads(raw)
                instance = self._deserialise_instance(data)

                with self._lock:
                    if instance.bot_id not in self._store:
                        self._store[instance.bot_id] = instance
                        loaded += 1
                        logger.info(
                            "BotRegistry: loaded bot '%s' from disk.", instance.bot_id
                        )
                    else:
                        logger.debug(
                            "BotRegistry: skipped '%s' — already in memory.",
                            instance.bot_id,
                        )
            except Exception as exc:  # pylint: disable=broad-except
                logger.error(
                    "BotRegistry: failed to load config from '%s': %s",
                    config_path,
                    exc,
                )

        return loaded

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _persist_config(self, instance: BotInstance) -> None:
        """Write a BotInstance's config to disk as JSON."""
        bot_dir = _BOTS_DIR / instance.bot_id
        bot_dir.mkdir(parents=True, exist_ok=True)
        config_path = bot_dir / "config.json"

        payload = self._serialise_instance(instance)
        config_path.write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        logger.debug(
            "BotRegistry: persisted config for '%s' to '%s'.",
            instance.bot_id,
            config_path,
        )

    def _remove_config_from_disk(self, bot_id: str) -> None:
        """Delete the config file (and empty bot directory) from disk."""
        bot_dir = _BOTS_DIR / bot_id
        config_path = bot_dir / "config.json"

        if config_path.exists():
            config_path.unlink()
            logger.debug(
                "BotRegistry: removed config file for '%s'.", bot_id
            )

        # Remove the directory only if it is now empty.
        try:
            if bot_dir.exists() and not any(bot_dir.iterdir()):
                bot_dir.rmdir()
        except OSError as exc:
            logger.warning(
                "BotRegistry: could not remove directory for '%s': %s", bot_id, exc
            )

    @staticmethod
    def _serialise_instance(instance: BotInstance) -> dict:
        """Convert a BotInstance to a plain JSON-serialisable dict."""
        return {
            "bot_id": instance.bot_id,
            "created_at": instance.created_at.isoformat(),
            "is_active": instance.is_active,
            "config": {
                "bot_id": instance.config.bot_id,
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
            },
        }

    @staticmethod
    def _deserialise_instance(data: dict) -> BotInstance:
        """Reconstruct a BotInstance from a plain dict (loaded from JSON)."""
        raw_config = data["config"]
        config = BotConfig(
            bot_id=raw_config["bot_id"],
            name=raw_config["name"],
            domain=raw_config["domain"],
            personality=raw_config["personality"],
            capabilities=raw_config.get("capabilities", []),
            knowledge_sources=[
                KnowledgeSource(type=ks["type"], value=ks["value"])
                for ks in raw_config.get("knowledge_sources", [])
            ],
            memory_type=raw_config.get("memory_type", "buffer"),
            output_style=raw_config.get("output_style", "formal"),
            model=raw_config.get("model", "gpt-3.5-turbo"),
            temperature=float(raw_config.get("temperature", 0.7)),
        )

        created_at_raw = data.get("created_at")
        created_at = (
            datetime.fromisoformat(created_at_raw)
            if created_at_raw
            else datetime.utcnow()
        )

        return BotInstance(
            bot_id=data["bot_id"],
            config=config,
            created_at=created_at,
            is_active=data.get("is_active", True),
        )
