# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class KnowledgeSource(BaseModel):
    """Represents a single knowledge source for a bot."""

    type: Literal["pdf", "url", "text"] = Field(
        ...,
        description="The type of the knowledge source: pdf, url, or raw text.",
    )
    value: str = Field(
        ...,
        description="The path, URL, or raw text content of the knowledge source.",
        min_length=1,
    )

    class Config:
        json_schema_extra = {
            "example": {
                "type": "url",
                "value": "https://docs.example.com/getting-started",
            }
        }


class BotConfig(BaseModel):
    """Full configuration for a custom bot instance."""

    bot_id: str = Field(
        ...,
        description="Unique identifier for the bot.",
        min_length=1,
    )
    name: str = Field(
        ...,
        description="Human-readable display name for the bot.",
        min_length=1,
    )
    domain: str = Field(
        ...,
        description="The domain or industry context this bot operates in (e.g. 'customer-support', 'legal').",
        min_length=1,
    )
    personality: str = Field(
        ...,
        description="A natural-language description of the bot's personality and communication style.",
        min_length=1,
    )
    capabilities: List[Literal["qa", "tools", "rag"]] = Field(
        default_factory=list,
        description="List of enabled capabilities. Options: 'qa', 'tools', 'rag'.",
    )
    knowledge_sources: List[KnowledgeSource] = Field(
        default_factory=list,
        description="List of knowledge sources the bot should ingest.",
    )
    memory_type: Literal["buffer", "summary", "none"] = Field(
        default="buffer",
        description="Conversation memory strategy. Options: 'buffer', 'summary', 'none'.",
    )
    output_style: Literal["formal", "casual", "technical"] = Field(
        default="formal",
        description="Tone/style of generated responses.",
    )
    model: str = Field(
        default="gpt-3.5-turbo",
        description="The LLM model identifier to use for this bot.",
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for the LLM (0.0 – 2.0).",
    )

    @field_validator("capabilities")
    @classmethod
    def capabilities_not_empty_check(cls, v: List[str]) -> List[str]:
        # Deduplicate while preserving order
        seen = set()
        deduped = []
        for item in v:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped

    class Config:
        json_schema_extra = {
            "example": {
                "bot_id": "support-bot-001",
                "name": "Acme Support Bot",
                "domain": "customer-support",
                "personality": "Helpful, empathetic, and concise.",
                "capabilities": ["qa", "rag"],
                "knowledge_sources": [
                    {"type": "url", "value": "https://docs.acme.com"},
                    {"type": "pdf", "value": "./data/acme_faq.pdf"},
                ],
                "memory_type": "buffer",
                "output_style": "formal",
                "model": "gpt-3.5-turbo",
                "temperature": 0.7,
            }
        }


class BotInstance(BaseModel):
    """A live, registered instance of a bot with runtime metadata."""

    bot_id: str = Field(..., description="Unique identifier matching BotConfig.bot_id.")
    config: BotConfig = Field(..., description="The full configuration for this bot.")
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="UTC timestamp of when the bot was registered.",
    )
    is_active: bool = Field(
        default=True,
        description="Whether this bot is currently accepting requests.",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "bot_id": "support-bot-001",
                "config": BotConfig.model_config["json_schema_extra"]["example"],
                "created_at": "2024-01-15T10:30:00",
                "is_active": True,
            }
        }


class ChatMessage(BaseModel):
    """A single message in a conversation turn."""

    role: Literal["user", "assistant", "system"] = Field(
        ...,
        description="The role of the message author.",
    )
    content: str = Field(
        ...,
        description="The text content of the message.",
        min_length=1,
    )
    timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="UTC timestamp when the message was created.",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "role": "user",
                "content": "How do I reset my password?",
                "timestamp": "2024-01-15T10:31:00",
            }
        }


class ChatSession(BaseModel):
    """A conversation session between a user and a bot."""

    session_id: str = Field(
        ...,
        description="Unique identifier for this chat session.",
        min_length=1,
    )
    bot_id: str = Field(
        ...,
        description="The bot_id this session belongs to.",
        min_length=1,
    )
    messages: List[ChatMessage] = Field(
        default_factory=list,
        description="Ordered list of messages in the conversation.",
    )

    def add_message(self, role: str, content: str) -> ChatMessage:
        """Append a new message to the session and return it."""
        msg = ChatMessage(role=role, content=content)  # type: ignore[arg-type]
        self.messages.append(msg)
        return msg

    def get_history(self, limit: Optional[int] = None) -> List[ChatMessage]:
        """Return the message history, optionally limited to the last N entries."""
        if limit is not None:
            return self.messages[-limit:]
        return list(self.messages)

    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "sess-abc123",
                "bot_id": "support-bot-001",
                "messages": [],
            }
        }
