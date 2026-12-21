<div align="center">

# 🧠 Agentic RAG Assistant

**Chat with your PDFs and let an AI agent use tools — web search, calculator, live stock quotes — with streaming answers and page-level citations.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-6366f1?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/spaces/sanketdixit18/agentic-rag-assistant)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)

<img src="docs/screenshot-light.png" alt="Agentic RAG Assistant answering from a PDF and using a calculator tool" width="860">

</div>

---

## ✨ Highlights

| | |
|---|---|
| 🤖 **Agentic tool use** | A LangGraph agent decides when to call `web_search`, `calculator`, `get_stock_price` or `rag_tool`, then answers from the results. |
| 📄 **RAG over your PDFs** | Per-conversation FAISS index (MiniLM embeddings, MMR retrieval) with page-aware lookup, whole-document summaries and **cited sources** (`file · p.N`). |
| ⚡ **Real-time streaming** | Server-Sent Events stream tokens, tool activity and sources to the UI as they happen. Includes a stop button. |
| 💾 **Persistent memory** | Conversations are checkpointed in SQLite (LangGraph), so they survive restarts and reloads. |
| 🔒 **Per-visitor isolation** | Every browser gets an anonymous UUID; the API only returns that visitor's conversations and documents. |
| 🛡️ **Safe by design** | AST-based calculator (no `eval`), validated and size-limited uploads, HTML-escaped Markdown, rate limiting. |
| 🧪 **Testable without API keys** | A built-in demo mode (scripted model + offline embeddings) powers the test-suite and lets anyone try the UI instantly. |
| 🎨 **Zero-build frontend** | Vanilla HTML/CSS/JS: dark mode, responsive layout, drag-and-drop upload. No Node, no bundler. |

<details>
<summary><b>🌙 Dark mode</b></summary>
<br>
<img src="docs/screenshot-dark.png" alt="Dark mode" width="860">
</details>

## 🏗️ Architecture

```mermaid
flowchart LR
    UI["Browser<br/>HTML · CSS · JS"] -- "REST + SSE" --> API["FastAPI"]
    API --> Agent["LangGraph agent<br/>(chat node ⇄ tool node)"]
    Agent --> LLM["Groq LLM<br/>gpt-oss-120b"]
    Agent --> Tools["Tools"]
    Tools --> W["web_search<br/>(DuckDuckGo)"]
    Tools --> C["calculator<br/>(safe AST)"]
    Tools --> S["get_stock_price<br/>(Alpha Vantage)"]
    Tools --> R["rag_tool"]
    R --> F[("FAISS<br/>per conversation")]
    API --> DB[("SQLite<br/>threads + checkpoints")]
    Agent --> DB
```

**How a message flows**

1. The browser `POST`s the message to `/api/threads/{id}/chat`.
2. FastAPI verifies the conversation belongs to the caller (`X-Client-Id`) and starts the LangGraph agent.
3. If PDFs are indexed, relevant passages are retrieved **before** the model runs, so grounded answers never depend on the model choosing to call a tool.
4. The model may call tools; results loop back to the model until it produces a final answer.
5. Tokens, tool start/end events and sources stream back over SSE; the full state is checkpointed in SQLite.

## 🧰 Tech stack

| Layer | Technology |
|---|---|
| Backend | FastAPI, Pydantic, Uvicorn |
| Agent | LangGraph, LangChain, Groq (`openai/gpt-oss-120b`) |
| Retrieval | FAISS, Sentence-Transformers (`all-MiniLM-L6-v2`), pypdf |
| Storage | SQLite (conversation metadata and LangGraph checkpoints), on-disk FAISS indexes |
| Frontend | Vanilla HTML, CSS, JavaScript (Fetch streaming, no framework) |
| Tooling | pytest, Docker |

## 🚀 Quick start

```bash
git clone https://github.com/sanketdixit18/agentic-rag-assistant.git
cd agentic-rag-assistant

python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                # add your GROQ_API_KEY (free at console.groq.com)
uvicorn backend.main:app --reload
```

Open **http://localhost:8000**. Interactive API docs are at **/docs**.

> **No API key?** Run `DEMO_MODE=1 uvicorn backend.main:app` (PowerShell: `$env:DEMO_MODE=1; uvicorn backend.main:app`). A scripted model and offline embeddings let you try the whole UI. Try `(12.5 * 4) / 3`, or upload a PDF and ask about it.

### Docker

```bash
docker build -t agentic-rag-assistant .
docker run -p 8000:8000 --env-file .env -v rag-data:/data agentic-rag-assistant
```

## ⚙️ Configuration

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | – | Groq API key. If empty, the app starts in demo mode. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Any Groq chat model that supports tool calling. |
| `ALPHA_VANTAGE_API_KEY` | – | Optional. Enables the stock-quote tool. |
| `APP_DATA_DIR` | `data` | Where SQLite databases and FAISS indexes are stored. |
| `MAX_UPLOAD_MB` | `15` | Maximum size per uploaded PDF. |
| `CHATS_PER_MINUTE` | `20` | Per-visitor rate limit on chat messages. |
| `DEMO_MODE` | auto | Force demo mode with `1`. Automatic when no Groq key is set. |

## 🔌 API

All `/api/threads*` routes require an `X-Client-Id: <uuid>` header (the frontend sets it automatically).

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Status, model name, demo flag |
| `GET` `POST` | `/api/threads` | List or create conversations |
| `PATCH` `DELETE` | `/api/threads/{id}` | Rename, or delete (also removes vectors and checkpoints) |
| `GET` | `/api/threads/{id}/messages` | History, including tools used and sources |
| `GET` `POST` | `/api/threads/{id}/documents` | List, or upload PDFs (`multipart/form-data`) |
| `POST` | `/api/threads/{id}/chat` | Stream the answer as Server-Sent Events |

**SSE events:** `token` · `tool_start` · `tool_end` · `sources` · `done` · `error`

```text
event: tool_start
data: {"id": "call_1", "name": "calculator", "args": {"expression": "(12.5 * 4) / 3"}}

event: token
data: {"text": "The result is "}
```

## 📁 Project structure

```text
agentic-rag-assistant/
├── backend/
│   ├── main.py      # FastAPI app, routes, SSE streaming, isolation + rate limiting
│   ├── agent.py     # LangGraph graph, prompt, context trimming, checkpointing
│   ├── tools.py     # web search, safe calculator, stock quotes, PDF retrieval tool
│   ├── rag.py       # PDF ingestion, FAISS stores, page/summary retrieval
│   ├── db.py        # conversation metadata (SQLite)
│   ├── demo.py      # scripted chat model for demo mode and tests
│   └── config.py    # environment-based settings
├── frontend/        # index.html · style.css · app.js
├── tests/           # end-to-end API tests (no API keys needed)
├── docs/            # screenshots
├── Dockerfile
└── requirements.txt
```

## 🧠 Design decisions

- **Retrieve first, then reason.** Passages are fetched before the model call, so document answers are always grounded. `rag_tool` is still available for page-specific and whole-document summary requests.
- **Safe calculator.** Arithmetic is evaluated with a whitelisted AST walker (bounded exponents), never `eval`.
- **Streaming that shows the work.** `graph.stream(stream_mode=["messages", "updates"])` yields token chunks plus node-level updates, which map directly to UI tool chips and source badges.
- **Token control.** Only the current turn is sent in full; older history is trimmed to a character budget.
- **Privacy by default.** Conversations, vectors and checkpoints are scoped to an anonymous client ID, fixing the shared-history problem of a single global SQLite file.
- **Injectable models.** The LLM and embeddings are swappable, which is how the whole stack is tested in CI with no network access.

## ✅ Testing

```bash
pip install -r requirements-dev.txt
pytest
```

The suite runs against the real FastAPI app in demo mode and covers conversation lifecycle, cross-client isolation, the SSE tool-calling flow, PDF upload with grounded answers and citations, upload validation, and calculator safety.

## ☁️ Deployment

The included `Dockerfile` runs anywhere containers do.

**Hugging Face Spaces (recommended, free):** create a *Docker* Space, add this front-matter to the top of `README.md`, push the repo, and add `GROQ_API_KEY` under *Settings → Secrets*.

```yaml
---
title: Agentic RAG Assistant
sdk: docker
app_port: 8000
---
```

> ⚠️ On free hosts the disk is usually temporary, so uploaded PDFs and chats can reset on restart. Please don't upload sensitive documents to a public demo.

## ⚠️ Limitations and roadmap

- The client ID separates visitors but is **not authentication**. For production, add real auth (OAuth/JWT).
- SQLite and local FAISS suit a single instance; for scale, move to Postgres + pgvector.
- Scanned PDFs need OCR, which is not enabled yet.
- Ideas: OCR support, conversation export, source-snippet preview on click, evaluation harness for retrieval quality.

## 👤 Author

**Sanket Dixit**: Computer Engineering student specializing in Data Science and Analytics.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://linkedin.com/in/sanket-dixit-85983a243)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/sanketdixit18)

If this project helped you, consider giving it a ⭐