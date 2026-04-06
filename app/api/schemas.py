# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Bot management schemas
# ---------------------------------------------------------------------------


class CreateBotRequest(BaseModel):
    """
    Payload for POST /bots — creates a new bot from a BotConfig-compatible dict.

    The `config` field is deliberately typed as a free-form dict so that the
    caller can pass any BotConfig-compatible JSON.  The route handler is
    responsible for validating and constructing the BotConfig model.
    """

    config: Dict[str, Any] = Field(
        ...,
        description=(
            "A BotConfig-compatible dictionary. "
            "Must include at minimum: bot_id, name, domain, personality."
        ),
    )

    class Config:
        json_schema_extra = {
            "example": {
                "config": {
                    "bot_id": "support-bot-001",
                    "name": "Acme Support Bot",
                    "domain": "customer-support",
                    "personality": "Helpful, empathetic, and concise.",
                    "capabilities": ["qa", "rag"],
                    "knowledge_sources": [
                        {"type": "url", "value": "https://docs.acme.com"}
                    ],
                    "memory_type": "buffer",
                    "output_style": "formal",
                    "model": "gpt-3.5-turbo",
                    "temperature": 0.7,
                }
            }
        }


class CreateBotResponse(BaseModel):
    """Response returned after a bot is successfully created."""

    bot_id: str = Field(..., description="Unique identifier of the newly created bot.")
    name: str = Field(..., description="Display name of the bot.")
    message: str = Field(..., description="Human-readable confirmation message.")
    created_at: datetime = Field(
        ..., description="UTC timestamp of when the bot was created."
    )

    class Config:
        json_schema_extra = {
            "example": {
                "bot_id": "support-bot-001",
                "name": "Acme Support Bot",
                "message": "Bot 'Acme Support Bot' registered successfully.",
                "created_at": "2024-01-15T10:30:00",
            }
        }


class ListBotsResponse(BaseModel):
    """Response containing a summary list of all registered bots."""

    bots: List[Dict[str, Any]] = Field(
        ...,
        description="List of bot summary objects (bot_id, name, domain, is_active, created_at).",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "bots": [
                    {
                        "bot_id": "support-bot-001",
                        "name": "Acme Support Bot",
                        "domain": "customer-support",
                        "is_active": True,
                        "created_at": "2024-01-15T10:30:00",
                    }
                ]
            }
        }


# ---------------------------------------------------------------------------
# Chat schemas
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    """Payload for POST /chat — send a message to a bot."""

    bot_id: str = Field(
        ...,
        description="The bot_id to route this message to.",
        min_length=1,
    )
    session_id: Optional[str] = Field(
        default=None,
        description=(
            "An existing session_id to continue a conversation. "
            "If omitted, a new session will be created automatically."
        ),
    )
    message: str = Field(
        ...,
        description="The user's input message.",
        min_length=1,
    )
    user_id: Optional[str] = Field(
        default=None,
        description="Optional identifier for the end-user, used for analytics or personalisation.",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "bot_id": "support-bot-001",
                "session_id": "sess-abc123",
                "message": "How do I reset my password?",
                "user_id": "user-42",
            }
        }


class ChatResponse(BaseModel):
    """Response returned after the bot processes a chat message."""

    bot_id: str = Field(..., description="The bot_id that handled the request.")
    session_id: str = Field(
        ..., description="The session_id for this conversation turn."
    )
    response: str = Field(..., description="The bot's reply to the user's message.")
    sources: Optional[List[str]] = Field(
        default=None,
        description=(
            "Optional list of source references used to generate the response "
            "(populated when the 'rag' capability is active)."
        ),
    )

    class Config:
        json_schema_extra = {
            "example": {
                "bot_id": "support-bot-001",
                "session_id": "sess-abc123",
                "response": (
                    "To reset your password, navigate to the login page and click "
                    "'Forgot Password'. You will receive an email with instructions."
                ),
                "sources": ["https://docs.acme.com/account/password-reset"],
            }
        }


# ---------------------------------------------------------------------------
# Knowledge management schemas
# ---------------------------------------------------------------------------


class UploadKnowledgeRequest(BaseModel):
    """Payload for POST /knowledge/upload — ingest new content into a bot's knowledge base."""

    bot_id: str = Field(
        ...,
        description="The bot_id whose knowledge base should be updated.",
        min_length=1,
    )
    source_type: Literal["pdf", "url", "text"] = Field(
        ...,
        description="The type of the knowledge source being uploaded.",
    )
    content: str = Field(
        ...,
        description=(
            "The knowledge content to ingest. "
            "For 'pdf': a file path or base64-encoded bytes. "
            "For 'url': the target URL. "
            "For 'text': raw plain text."
        ),
        min_length=1,
    )

    class Config:
        json_schema_extra = {
            "example": {
                "bot_id": "support-bot-001",
                "source_type": "text",
                "content": (
                    "Acme SaaS supports SSO via SAML 2.0 and OAuth 2.0. "
                    "Contact support@acme.com for enterprise onboarding."
                ),
            }
        }


class UploadKnowledgeResponse(BaseModel):
    """Response after knowledge has been ingested into a bot."""

    bot_id: str = Field(..., description="The bot_id whose knowledge base was updated.")
    message: str = Field(..., description="Human-readable status message.")
    chunks_added: int = Field(
        ...,
        ge=0,
        description="Number of document chunks added to the vector store.",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "bot_id": "support-bot-001",
                "message": "Knowledge ingested successfully.",
                "chunks_added": 12,
            }
        }
