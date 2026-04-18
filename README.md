# TechCorp Customer Support Bot

A production-grade AI customer support agent built with **FastAPI**, **LangChain**, and **Mistral**. Demonstrates real-world patterns for building reliable, observable, and maintainable LLM applications.

## Architecture

```
Customer message
       │
       ▼
┌─────────────────────────────────────────┐
│  FastAPI  (async, rate-limited, CORS)   │
└─────────────────┬───────────────────────┘
                  │ parallel
       ┌──────────┴──────────┐
       ▼                     ▼
┌─────────────┐     ┌─────────────────┐
│  Sentiment  │     │ Intent Classify │
│  Analyser   │     │  (6 intents)    │
└──────┬──────┘     └────────┬────────┘
       └──────────┬──────────┘
                  ▼
        ┌─────────────────┐
        │  Intent Router  │◄── escalation override
        └────────┬────────┘
    ┌───┬────────┼────────┬───┐
    ▼   ▼        ▼        ▼   ▼
  FAQ Complaint Return Order Chitchat
   │              │
   └─── RAG ──────┘
   (Chroma + MMR)
                  │
                  ▼
        Session Memory Store
                  │
                  ▼
        Streaming Response (SSE)
```

## Key Features

| Feature | Implementation |
|---|---|
| **RAG knowledge base** | Chroma vector store with MMR retrieval; auto-reingests on data change |
| **Parallel analysis** | Intent + sentiment run concurrently via `asyncio.gather` |
| **Intent routing** | 6 intents, each with a purpose-built prompt |
| **Escalation guardrails** | Sentiment-based override; human handoff message |
| **Conversation memory** | `InMemoryChatMessageHistory` keyed by `session_id` |
| **Async throughout** | All chains use `.ainvoke()`; no blocking I/O on the event loop |
| **Structured logging** | `structlog` JSON logs; request ID, latency, intent, sentiment per call |
| **Rate limiting** | SlowAPI; configurable via `RATE_LIMIT_PER_MINUTE` |
| **Type-safe config** | `pydantic-settings` reads from `.env`; no raw `os.environ` calls |
| **Graceful errors** | Every chain wrapped in try/except; user-facing fallback message |
| **Streaming** | SSE endpoint at `/support/stream` |

## Project Structure

```
customer-support-bot/
├── app/
│   ├── __init__.py
│   ├── config.py          # pydantic-settings; single source of truth
│   ├── logging_config.py  # structlog; JSON in prod, pretty in dev
│   ├── rag.py             # Knowledge base ingestion + Chroma retriever
│   ├── schemas.py         # All Pydantic models
│   ├── agent.py           # Chains, memory, orchestrator
│   └── main.py            # FastAPI app, routes, middleware
├── data/
│   ├── faqs.csv           # 38 Q&A pairs across 8 categories
│   ├── product_manual.txt # Full manual for 4 product lines
│   └── return_policy.txt  # Detailed 10-section return policy
├── tests/
│   ├── conftest.py
│   ├── test_agent.py      # Unit tests: routing, escalation, schemas
│   └── test_api.py        # Integration tests: all endpoints
├── .env.example
└── pyproject.toml
```

## Quick Start

### Prerequisites
- Python 3.11+
- An Mistral API key

### 1. Clone and install
```bash
git clone https://github.com/yourusername/customer-support-bot.git
cd customer-support-bot

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env and add your MISTRAL_API_KEY
```

### 3. Run the server
```bash
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`.  
Interactive docs: `http://localhost:8000/docs`

### 4. Run tests
```bash
pytest -v
```

## API Reference

### `POST /support`
Send a customer message and receive a structured response.

**Request:**
```json
{
  "message": "My earbuds won't connect after the firmware update. Order #TC-98765.",
  "session_id": "user-abc-123"
}
```

**Response:**
```json
{
  "response": "I'm sorry to hear you're having trouble with your ProBuds X3 after the firmware update...",
  "escalated": false,
  "intent": "complaint",
  "sentiment": "negative",
  "session_id": "user-abc-123"
}
```

### `POST /support/stream`
Same as `/support` but streams the response via Server-Sent Events.

### `GET /health`
```json
{
  "status": "ok",
  "version": "1.0.0",
  "rag_ready": true
}
```

## Configuration

All settings are loaded from environment variables (or `.env`):

| Variable | Default | Description |
|---|---|---|
| `MISTRAL_API_KEY` | — | Required |
| `CHAT_MODEL` | `mistral-large-latest` | Main reasoning model |
| `FAST_MODEL` | `mistral-small-latest` | Classification/chitchat model |
| `EMBEDDING_MODEL` | `mistral-embed` | Embedding model |
| `RATE_LIMIT_PER_MINUTE` | `30` | Requests/minute per IP |
| `ALLOWED_ORIGINS` | `http://localhost:3000` | Comma-separated CORS origins |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Vector store location |
| `APP_ENV` | `development` | `development` or `production` |
| `LOG_LEVEL` | `INFO` | Logging level |

## Design Decisions

**Why not LangServe?** LangServe's `add_routes` works well for pure `Runnable` chains but adds friction when you need custom middleware, rate limiting, and structured error handling. Plain FastAPI gives full control.

**Why run intent + sentiment in parallel?** The two classifiers are independent. Running them with `asyncio.gather` saves approximately one LLM round-trip time (~400ms) on every request.

**Why MMR retrieval?** Maximum Marginal Relevance trades a small amount of top-1 precision for diversity. This prevents the retriever from returning 5 nearly-identical chunks and instead surfaces different aspects of the knowledge base.

**Why smart ingestion hashing?** Re-embedding thousands of documents on every restart is slow and expensive. We SHA-256 hash all data files and skip re-ingestion when nothing changed.

## Extending the Bot

**Add a new intent:**
1. Add the intent string to `SupportIntent.intent` in `schemas.py`
2. Create a chain in `agent.py`
3. Add a `case "new_intent":` branch in `support_bot()`
4. Add test cases to `tests/test_agent.py`

**Add new knowledge base data:**
1. Drop a `.csv` or `.txt` file in `data/`
2. Add a loader call in `rag.py`'s `_ingest()` function
3. Restart the server — re-ingestion happens automatically when the hash changes

**Connect a real order system:**
Replace the order chain's prompt with an actual API call using LangChain's `StructuredTool` or a custom `Runnable`.

## License

MIT
