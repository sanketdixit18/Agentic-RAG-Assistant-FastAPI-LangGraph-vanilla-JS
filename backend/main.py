"""FastAPI app: REST endpoints + Server-Sent Events chat stream + static frontend."""
import json
import logging
import re
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from .agent import build_agent
from .config import Settings
from .db import ThreadRepo
from .demo import DemoChatModel
from .rag import RagStore, make_embeddings

log = logging.getLogger("rag-assistant")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def text_of(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return str(content or "")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    if settings.demo:
        llm = DemoChatModel()
    else:
        from langchain_groq import ChatGroq

        llm = ChatGroq(model=settings.groq_model, temperature=0, max_tokens=1200, api_key=settings.groq_api_key)

    rag = RagStore(settings.data_dir, make_embeddings(settings.demo))
    repo = ThreadRepo(settings.data_dir / "threads.db")
    agent, checkpointer = build_agent(llm, rag, settings)
    recent_chats: dict[str, deque] = defaultdict(deque)

    app = FastAPI(title="Agentic RAG Assistant", version="1.0.0")

    # ---- dependencies -----------------------------------------------------------
    def client_id(x_client_id: str = Header(...)) -> str:
        """Anonymous per-browser id: keeps one visitor's chats invisible to others."""
        if not UUID_RE.match(x_client_id):
            raise HTTPException(400, "Invalid X-Client-Id header.")
        return x_client_id.lower()

    def owned_thread(thread_id: str, cid: str = Depends(client_id)) -> dict:
        thread = repo.get(thread_id, cid) if UUID_RE.match(thread_id) else None
        if not thread:
            raise HTTPException(404, "Conversation not found.")
        return thread

    def throttle(cid: str):
        q, now = recent_chats[cid], time.monotonic()
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= settings.chats_per_minute:
            raise HTTPException(429, "Too many messages, please slow down.")
        q.append(now)

    # ---- routes --------------------------------------------------------------------
    @app.get("/api/health")
    def health():
        return {"status": "ok", "demo_mode": settings.demo, "model": "demo" if settings.demo else settings.groq_model}

    @app.get("/api/threads")
    def list_threads(cid: str = Depends(client_id)):
        return [{"id": t["id"], "title": t["title"], "updated_at": t["updated_at"]} for t in repo.list(cid)]

    @app.post("/api/threads", status_code=201)
    def create_thread(cid: str = Depends(client_id)):
        t = repo.create(str(uuid.uuid4()), cid)
        return {"id": t["id"], "title": t["title"], "updated_at": t["updated_at"]}

    @app.patch("/api/threads/{thread_id}")
    def rename_thread(body: RenameRequest, thread: dict = Depends(owned_thread)):
        repo.update(thread["id"], title=body.title.strip())
        return {"id": thread["id"], "title": body.title.strip()}

    @app.delete("/api/threads/{thread_id}", status_code=204)
    def delete_thread(thread: dict = Depends(owned_thread)):
        repo.delete(thread["id"])
        rag.delete_thread(thread["id"])
        try:
            checkpointer.delete_thread(thread["id"])
        except Exception:  # best effort: metadata and vectors are already gone
            log.warning("could not delete checkpoints for %s", thread["id"])

    @app.get("/api/threads/{thread_id}/messages")
    def messages(thread: dict = Depends(owned_thread)):
        state = agent.get_state({"configurable": {"thread_id": thread["id"]}})
        out, tools_used = [], []
        for m in (state.values or {}).get("messages", []):
            if m.type == "human":
                out.append({"role": "user", "content": text_of(m.content)})
            elif m.type == "ai":
                tools_used += [c["name"] for c in m.tool_calls]
                if text_of(m.content).strip():
                    out.append({
                        "role": "assistant", "content": text_of(m.content),
                        "tools": tools_used, "sources": m.additional_kwargs.get("sources", []),
                    })
                    tools_used = []
        return out

    @app.get("/api/threads/{thread_id}/documents")
    def documents(thread: dict = Depends(owned_thread)):
        return [{k: d[k] for k in ("name", "pages", "chunks")} for d in rag.documents(thread["id"])]

    @app.post("/api/threads/{thread_id}/documents")
    async def upload(files: list[UploadFile] = File(...), thread: dict = Depends(owned_thread)):
        results, limit = [], settings.max_upload_mb * 1024 * 1024
        for f in files[:5]:
            data = await f.read(limit + 1)
            if len(data) > limit:
                results.append({"name": f.filename, "error": f"Larger than {settings.max_upload_mb} MB."})
                continue
            try:
                info = rag.ingest(thread["id"], data, f.filename or "document.pdf")
                results.append({k: info[k] for k in ("name", "pages", "chunks", "already_indexed")})
            except ValueError as exc:
                results.append({"name": f.filename, "error": str(exc)})
        repo.update(thread["id"])
        return {"results": results}

    @app.post("/api/threads/{thread_id}/chat")
    def chat(body: ChatRequest, thread: dict = Depends(owned_thread)):
        throttle(thread["client_id"])
        tid = thread["id"]
        if thread["title"] == "New chat":
            title = " ".join(body.message.split())
            repo.update(tid, title=title[:40] + ("…" if len(title) > 40 else ""))
        else:
            repo.update(tid)

        def stream():
            config = {"configurable": {"thread_id": tid}, "recursion_limit": 12}
            try:
                for mode, payload in agent.stream(
                    {"messages": [HumanMessage(content=body.message)]}, config, stream_mode=["messages", "updates"]
                ):
                    if mode == "messages":
                        chunk, meta = payload
                        if meta.get("langgraph_node") == "chat_node" and (t := text_of(chunk.content)):
                            yield sse("token", {"text": t})
                        continue
                    for node, update in payload.items():
                        for m in (update or {}).get("messages", []):
                            if node == "chat_node":
                                for c in m.tool_calls:
                                    yield sse("tool_start", {"id": c["id"], "name": c["name"], "args": c["args"]})
                                if m.additional_kwargs.get("sources"):
                                    yield sse("sources", {"sources": m.additional_kwargs["sources"]})
                            elif node == "tools":
                                yield sse("tool_end", {
                                    "id": m.tool_call_id, "name": m.name,
                                    "ok": m.status != "error" and '"error"' not in text_of(m.content)[:20],
                                    "preview": text_of(m.content)[:300],
                                })
                yield sse("done", {})
            except Exception:
                log.exception("chat stream failed")
                yield sse("error", {"message": "Something went wrong while generating the answer. Please try again."})

        return StreamingResponse(
            stream(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Must be registered last so it does not shadow /api routes.
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
    return app


app = create_app()
