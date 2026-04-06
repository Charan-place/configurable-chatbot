# Custom Bot Platform

A production-ready platform for creating, configuring, and conversing with domain-specific AI bots.
Each bot supports configurable LLM models, multi-strategy conversation memory,
retrieval-augmented generation (RAG) backed by ChromaDB, and OpenAI function-calling tools.

**© 2024 Charan-place. All Rights Reserved.**

---

## Architecture Overview

| Module | Responsibility |
|---|---|
| `app/models/bot.py` | Pydantic models: `BotConfig`, `BotInstance`, `ChatSession`, `ChatMessage`, `KnowledgeSource` |
| `app/storage/bot_registry.py` | Thread-safe singleton registry — register, retrieve, list, delete bots; persists to disk |
| `app/core/config_parser.py` | `ConfigParser.parse(dict) -> BotConfig`; auto-generates `bot_id` when absent |
| `app/core/agent_builder.py` | `AgentBuilder.build(config) -> agent_spec` — system prompt, tools, model, temperature, memory |
| `app/core/execution_engine.py` | Orchestrates LLM calls, RAG injection, tool execution, and memory persistence |
| `app/core/knowledge_manager.py` | Per-bot ChromaDB collection — `ingest_text`, `ingest_pdf`, `ingest_url`, `retrieve`, `get_stats` |
| `app/core/memory_manager.py` | Per-session conversation memory (`buffer` / `summary` / `none`); disk persistence |
| `app/core/prompt_builder.py` | Builds system prompts and RAG context blocks |
| `app/core/tool_manager.py` | Executes named tools: `web_search`, `calculator`, `datetime_tool`, `summarizer` |
| `app/api/schemas.py` | Request/response Pydantic models for all API endpoints |
| `app/api/routes/bots.py` | Bot CRUD endpoints |
| `app/api/routes/chat.py` | Chat endpoint |
| `app/api/routes/knowledge.py` | Knowledge ingestion and stats endpoints |
| `main.py` | FastAPI app entry point with lifespan, CORS, and uvicorn runner |

---

## Folder Structure

```
custom-bot/
├── main.py                         # Application entry point
├── requirements.txt
├── README.md
├── .env                            # Environment variables (not committed)
├── data/
│   ├── bots/                       # Persisted bot configs + session history
│   │   └── <bot_id>/
│   │       ├── config.json
│   │       └── sessions/
│   │           └── <session_id>.json
│   └── chroma/                     # ChromaDB vector store per bot
│       └── <bot_id>/
└── app/
    ├── __init__.py
    ├── models/
    │   ├── __init__.py
    │   └── bot.py
    ├── storage/
    │   ├── __init__.py
    │   └── bot_registry.py
    ├── core/
    │   ├── __init__.py
    │   ├── config_parser.py
    │   ├── agent_builder.py
    │   ├── execution_engine.py
    │   ├── knowledge_manager.py
    │   ├── memory_manager.py
    │   ├── prompt_builder.py
    │   └── tool_manager.py
    └── api/
        ├── __init__.py
        ├── schemas.py
        └── routes/
            ├── __init__.py
            ├── bots.py
            ├── chat.py
            └── knowledge.py
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/charan-place/custom-bot.git
cd custom-bot
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Set environment variables

Create a `.env` file in the project root:

```dotenv
OPENAI_API_KEY=sk-...your-key-here...
# Optional overrides:
# PORT=8000
# HOST=0.0.0.0
# DATA_DIR=./data
# RELOAD=true
```

### 4. Run the server

```bash
python main.py
# or
uvicorn main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`.
Interactive docs: `http://localhost:8000/docs`

---

## API Endpoints

All bot / chat / knowledge endpoints are prefixed with `/api/v1`.

### Platform

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Platform info |
| `GET` | `/health` | Health check + registered bot count |

### Bot Management

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/create-bot` | Register a new bot |
| `GET` | `/api/v1/list-bots` | List all registered bots |
| `GET` | `/api/v1/bots/{bot_id}` | Get bot details |
| `DELETE` | `/api/v1/bots/{bot_id}` | Delete a bot |

### Chat

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/chat` | Send a message to a bot |

### Knowledge Management

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/upload-knowledge` | Ingest text, URL, or PDF path |
| `POST` | `/api/v1/upload-knowledge/file` | Upload a PDF file (multipart form) |
| `GET` | `/api/v1/knowledge/{bot_id}/stats` | Get knowledge base stats |

---

## Example curl Commands

### Create a bot

```bash
curl -X POST http://localhost:8000/api/v1/create-bot \
  -H "Content-Type: application/json" \
  -d '{
    "config": {
      "name": "Acme Support Bot",
      "domain": "customer-support",
      "personality": "Helpful, empathetic, and concise.",
      "capabilities": ["qa", "rag", "tools"],
      "memory_type": "buffer",
      "output_style": "formal",
      "model": "gpt-3.5-turbo",
      "temperature": 0.7
    }
  }'
```

### List bots

```bash
curl http://localhost:8000/api/v1/list-bots
```

### Get a specific bot

```bash
curl http://localhost:8000/api/v1/bots/support-bot-001
```

### Delete a bot

```bash
curl -X DELETE http://localhost:8000/api/v1/bots/support-bot-001
```

### Chat with a bot

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "bot_id": "support-bot-001",
    "message": "How do I reset my password?",
    "session_id": "my-session-123"
  }'
```

### Ingest text knowledge

```bash
curl -X POST http://localhost:8000/api/v1/upload-knowledge \
  -H "Content-Type: application/json" \
  -d '{
    "bot_id": "support-bot-001",
    "source_type": "text",
    "content": "Acme SaaS supports SSO via SAML 2.0 and OAuth 2.0. Contact support@acme.com."
  }'
```

### Ingest a URL

```bash
curl -X POST http://localhost:8000/api/v1/upload-knowledge \
  -H "Content-Type: application/json" \
  -d '{
    "bot_id": "support-bot-001",
    "source_type": "url",
    "content": "https://docs.acme.com/getting-started"
  }'
```

### Upload a PDF file

```bash
curl -X POST http://localhost:8000/api/v1/upload-knowledge/file \
  -F "bot_id=support-bot-001" \
  -F "file=@/path/to/manual.pdf"
```

### Get knowledge stats

```bash
curl http://localhost:8000/api/v1/knowledge/support-bot-001/stats
```

---

## Example Bot Config JSON

```json
{
  "config": {
    "bot_id": "legal-bot-042",
    "name": "LexBot",
    "domain": "legal",
    "personality": "Professional, precise, and measured. Avoids speculation.",
    "capabilities": ["qa", "rag"],
    "knowledge_sources": [
      { "type": "url",  "value": "https://docs.example-law.com/overview" },
      { "type": "text", "value": "All contracts must be reviewed by a licensed attorney." }
    ],
    "memory_type": "summary",
    "output_style": "formal",
    "model": "gpt-4",
    "temperature": 0.3
  }
}
```

---

## How RAG Works

1. **Ingestion** — When a bot with the `"rag"` capability ingests content (via `POST /upload-knowledge` or at creation time), the `KnowledgeManager` splits the text into overlapping 500-character chunks, generates embeddings (OpenAI `text-embedding-ada-002` or sentence-transformers `all-MiniLM-L6-v2` as fallback), and stores them in a per-bot ChromaDB collection persisted under `data/chroma/<bot_id>/`.

2. **Retrieval** — At chat time, `KnowledgeManager.retrieve(user_message)` performs a cosine-similarity search and returns the top-5 most relevant chunks.

3. **Context injection** — `PromptBuilder.build_context_prompt(docs)` wraps the chunks in a clearly delimited `[KNOWLEDGE BASE CONTEXT]` block and prepends it to the user's message before it is sent to the LLM.

4. **Grounded response** — The LLM receives both the retrieved context and the conversation history, enabling accurate, source-grounded answers. Retrieved chunks are returned as `sources` in the `ChatResponse`.

---

## License

All rights reserved. This project is proprietary to Charan-place.

Unauthorized copying, distribution, modification, sublicensing, or use of any part of this
codebase — in whole or in part — is strictly prohibited without express prior written
permission from Charan-place.
