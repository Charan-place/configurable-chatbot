# © 2024 Charan-place. All Rights Reserved.
# Unauthorized copying, distribution, or modification is strictly prohibited.

"""
main.py — FastAPI application entry point for the Custom Bot Platform.

Run locally:
    uvicorn main:app --reload --port 8000

Or directly:
    python main.py
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import bots, chat, knowledge
from app.storage.bot_registry import BotRegistry

# ---------------------------------------------------------------------------
# Environment + logging setup
# ---------------------------------------------------------------------------

load_dotenv()  # Load .env file if present (optional; silently skipped if absent)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application lifespan (startup / shutdown)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:  # noqa: ARG001
    """
    Application lifespan handler.

    Startup:
        - Initialise the BotRegistry singleton (loads persisted configs from disk).
        - Log a banner so operators can confirm the platform is running.

    Shutdown:
        - Log a graceful shutdown message.
    """
    # ---- Startup ---------------------------------------------------------
    registry = BotRegistry()
    bot_count = len(registry.list_bots())
    logger.info("=" * 60)
    logger.info("  Custom Bot Platform  |  v1.0.0")
    logger.info("  © 2024 Charan-place. All Rights Reserved.")
    logger.info("=" * 60)
    logger.info("BotRegistry initialised — %d bot(s) loaded from disk.", bot_count)
    logger.info(
        "Docs available at: http://localhost:%s/docs",
        os.environ.get("PORT", "8000"),
    )

    yield  # Application is running — hand control to FastAPI.

    # ---- Shutdown --------------------------------------------------------
    logger.info("Custom Bot Platform is shutting down. Goodbye.")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Custom Bot Platform",
    description=(
        "A production-ready platform for creating, configuring, and conversing "
        "with domain-specific AI bots.  Each bot supports configurable LLM models, "
        "conversation memory strategies, retrieval-augmented generation (RAG), and "
        "function-calling tools.\n\n"
        "**© 2024 Charan-place. All Rights Reserved.**"
    ),
    version="1.0.0",
    contact={
        "name": "Charan-place",
        "url": "https://github.com/charan-place",
    },
    license_info={
        "name": "Proprietary",
        "url": "https://charan-place.com/license",
    },
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

# CORS — reads allowed origins from ALLOWED_ORIGINS env var (comma-separated).
# Falls back to wildcard only in development (when RELOAD=true).
_is_dev = os.environ.get("RELOAD", "true").lower() == "true"
_raw_origins = os.environ.get("ALLOWED_ORIGINS", "")
_allowed_origins: list[str] = (
    [o.strip() for o in _raw_origins.split(",") if o.strip()]
    if _raw_origins
    else (["*"] if _is_dev else [])
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

_API_PREFIX = "/api/v1"

app.include_router(bots.router, prefix=_API_PREFIX)
app.include_router(chat.router, prefix=_API_PREFIX)
app.include_router(knowledge.router, prefix=_API_PREFIX)

# ---------------------------------------------------------------------------
# Root + health endpoints
# ---------------------------------------------------------------------------


@app.get(
    "/",
    summary="Platform info",
    description="Returns basic metadata about the running Custom Bot Platform.",
    tags=["Platform"],
)
async def root() -> Dict[str, Any]:
    """Return platform identity and available API prefix."""
    return {
        "platform": "Custom Bot Platform",
        "version": "1.0.0",
        "description": (
            "A configurable AI bot platform supporting RAG, tools, and "
            "multi-strategy conversation memory."
        ),
        "copyright": "© 2024 Charan-place. All Rights Reserved.",
        "api_prefix": _API_PREFIX,
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health",
    }


@app.get(
    "/health",
    summary="Health check",
    description="Returns the health status of the platform and the number of registered bots.",
    tags=["Platform"],
)
async def health() -> Dict[str, Any]:
    """Lightweight health check used by load balancers and monitoring systems."""
    try:
        registry = BotRegistry()
        bot_count = len(registry.list_bots())
        return {
            "status": "healthy",
            "platform": "Custom Bot Platform",
            "version": "1.0.0",
            "registered_bots": bot_count,
        }
    except Exception as exc:  # pylint: disable=broad-except
        logger.error("health: registry check failed — %s", exc)
        return {
            "status": "degraded",
            "platform": "Custom Bot Platform",
            "version": "1.0.0",
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0")
    reload = os.environ.get("RELOAD", "true").lower() == "true"

    logger.info("Starting Custom Bot Platform on %s:%d (reload=%s)", host, port, reload)
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )
