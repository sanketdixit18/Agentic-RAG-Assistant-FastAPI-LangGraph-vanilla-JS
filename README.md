# Agentic RAG Assistant

A full-stack, tool-using AI chatbot. Upload PDFs and chat with them, or let the agent search the web, do maths and fetch stock quotes. Answers stream token by token, with live tool activity and page-level citations.

**Stack:** FastAPI · LangGraph · Groq (`gpt-oss-120b`) · FAISS + Sentence-Transformers · SQLite · vanilla HTML/CSS/JS (no build step)

## Features
- **Agentic loop (LangGraph):** the model decides when to call `web_search`, `calculator`, `get_stock_price` or `rag_tool`, then answers from the results.
- **RAG over PDFs:** per-conversation FAISS index, MMR retrieval, page-aware and summary retrieval, cited sources (`file · p.N`).
- **Streaming UX:** Server-Sent Events carry `token`, `tool_start`, `tool_end`, `sources`, `done` and `error` events. Stop button, Markdown rendering, dark mode, mobile layout.
- **Persistent memory:** conversations are checkpointed in SQLite, so they survive restarts.
- **Per-visitor isolation:** each browser gets an anonymous UUID (`X-Client-Id`) and only sees its own conversations and documents.
- **Safe by design:** the calculator uses an AST whitelist (no `eval`), uploads are validated and size-limited, markdown output is HTML-escaped, and chat is rate-limited.
- **Demo mode:** with no `GROQ_API_KEY`, a scripted model and offline embeddings let the whole app run with zero setup (also used by the tests).

## Architecture
```
Browser (HTML/CSS/JS)  --REST + SSE-->  FastAPI  -->  LangGraph agent  -->  Groq LLM
                                          |              |   ^
                                          |              v   |
                                          |         ToolNode: web_search, calculator,
                                          |                   get_stock_price, rag_tool
                                          v                              |
                          SQLite (threads + checkpoints)            FAISS (per thread)
```

## Quick start
```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # add GROQ_API_KEY (free at console.groq.com)
uvicorn backend.main:app --reload
# open http://localhost:8000
```
No key? Run `DEMO_MODE=1 uvicorn backend.main:app` to try the UI with the scripted model.

Docker: `docker build -t rag-assistant . && docker run -p 8000:8000 --env-file .env -v rag-data:/data rag-assistant`

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | status, model, demo flag |
| GET / POST | `/api/threads` | list / create conversations |
| PATCH / DELETE | `/api/threads/{id}` | rename / delete (also removes vectors + checkpoints) |
| GET | `/api/threads/{id}/messages` | history incl. tools used and sources |
| GET / POST | `/api/threads/{id}/documents` | list / upload PDFs (multipart) |
| POST | `/api/threads/{id}/chat` | SSE stream of the agent's answer |

Interactive docs: `/docs`. All `/api/threads*` routes need an `X-Client-Id: <uuid>` header (the frontend sets it).

## Tests
```bash
pip install -r requirements-dev.txt && pytest
```
Covers thread lifecycle, cross-client isolation, the SSE tool-calling flow, PDF upload and grounded answers, upload validation and calculator safety.

## Design notes
- **Streaming:** `graph.stream(stream_mode=["messages","updates"])` gives token chunks plus node-level updates, which are mapped to SSE events.
- **Grounding:** passages are retrieved before the model runs, so document answers never depend on the model choosing to call a tool; `rag_tool` adds page and summary retrieval.
- **Token control:** only the current turn is sent in full; older history is trimmed to a character budget.
- **Limits:** the identity header is an isolation mechanism, not authentication. For production, add real auth (e.g. OAuth/JWT) and move SQLite/FAISS to Postgres/pgvector.

## Resume bullets (pick 3-4)
- Built a full-stack agentic RAG chatbot (FastAPI, LangGraph, Groq LLM, FAISS, SQLite) with a vanilla JS frontend, supporting PDF Q&A with page-level citations and four autonomous tools (web search, calculator, stock quotes, document retrieval).
- Designed a Server-Sent Events streaming API that pushes tokens, tool-call status and sources to the UI in real time; implemented stop-generation, Markdown rendering and persistent conversation history via LangGraph SQLite checkpointing.
- Engineered per-conversation vector stores (Sentence-Transformers + FAISS, MMR retrieval) and anonymous per-client isolation, with upload validation, rate limiting and an AST-based safe calculator in place of `eval`.
- Wrote an end-to-end pytest suite using a scripted LLM and offline embeddings, so CI runs without API keys; containerised the app with Docker.
