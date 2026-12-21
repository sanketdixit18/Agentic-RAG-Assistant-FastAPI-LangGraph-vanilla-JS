"""Per-conversation RAG: PDF -> chunks -> embeddings -> FAISS (persisted on disk)."""
import hashlib
import io
import json
import re
import shutil
import threading
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

MAX_PAGES = 300


class HashEmbeddings(Embeddings):
    """Feature-hashing bag-of-words embeddings: lexical, offline, deterministic.
    Used in demo mode / tests so nothing has to be downloaded."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_embeddings(demo: bool) -> Embeddings:
    if demo:
        return HashEmbeddings()
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


class RagStore:
    def __init__(self, data_dir: Path, embeddings: Embeddings):
        self.root = Path(data_dir) / "vectorstores"
        self.root.mkdir(parents=True, exist_ok=True)
        self.embeddings = embeddings
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
        self._lock = threading.RLock()
        self._stores: dict[str, FAISS] = {}

    # ---- storage helpers -------------------------------------------------
    def _dir(self, thread_id: str) -> Path:
        return self.root / hashlib.sha256(thread_id.encode()).hexdigest()

    def _store(self, thread_id: str) -> FAISS | None:
        with self._lock:
            if thread_id in self._stores:
                return self._stores[thread_id]
            folder = self._dir(thread_id)
            if (folder / "index.faiss").exists():
                # Safe: these index files are written by this app, never uploaded by users.
                self._stores[thread_id] = FAISS.load_local(
                    str(folder), self.embeddings, allow_dangerous_deserialization=True
                )
                return self._stores[thread_id]
        return None

    def documents(self, thread_id: str) -> list[dict]:
        info = self._dir(thread_id) / "documents.json"
        return json.loads(info.read_text("utf-8")) if info.exists() else []

    def has_documents(self, thread_id: str) -> bool:
        return bool(self.documents(thread_id))

    # ---- ingestion ---------------------------------------------------------
    def ingest(self, thread_id: str, data: bytes, filename: str) -> dict:
        if not data.startswith(b"%PDF"):
            raise ValueError("That file is not a valid PDF.")
        digest = hashlib.sha256(data).hexdigest()
        with self._lock:
            docs = self.documents(thread_id)
            for d in docs:
                if d["sha256"] == digest:
                    return {**d, "already_indexed": True}
            try:
                reader = PdfReader(io.BytesIO(data))
                if reader.is_encrypted:
                    raise ValueError("Password-protected PDFs are not supported.")
                if len(reader.pages) > MAX_PAGES:
                    raise ValueError(f"PDF has more than {MAX_PAGES} pages.")
                pages = [
                    Document(page_content=p.extract_text() or "", metadata={"source": filename, "page": i})
                    for i, p in enumerate(reader.pages)
                ]
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError(f"Could not read this PDF: {exc}") from exc
            chunks = self.splitter.split_documents([p for p in pages if p.page_content.strip()])
            if not chunks:
                raise ValueError("No extractable text found (scanned PDFs need OCR, which is not enabled).")
            store = self._store(thread_id)
            if store is None:
                store = FAISS.from_documents(chunks, self.embeddings)
                self._stores[thread_id] = store
            else:
                store.add_documents(chunks)
            info = {"name": filename, "pages": len(pages), "chunks": len(chunks), "sha256": digest}
            folder = self._dir(thread_id)
            folder.mkdir(parents=True, exist_ok=True)
            store.save_local(str(folder))
            (folder / "documents.json").write_text(json.dumps(docs + [info]), "utf-8")
            return {**info, "already_indexed": False}

    # ---- retrieval -----------------------------------------------------------
    def search(self, thread_id: str, query: str, k: int = 4) -> list[dict]:
        store = self._store(thread_id)
        if store is None:
            return []
        return [self._fmt(d) for d in store.max_marginal_relevance_search(query, k=k, fetch_k=15)]

    def page(self, thread_id: str, page: int, limit: int = 6) -> list[dict]:
        store = self._store(thread_id)
        if store is None:
            return []
        hits = [d for d in store.docstore._dict.values() if d.metadata.get("page") == page - 1]
        return [self._fmt(d) for d in hits[:limit]]

    def overview(self, thread_id: str, n: int = 8) -> list[dict]:
        """Evenly spaced chunks across the whole document (used for summaries)."""
        store = self._store(thread_id)
        if store is None:
            return []
        chunks = list(store.docstore._dict.values())
        step = max(len(chunks) / n, 1)
        return [self._fmt(chunks[int(i * step)]) for i in range(min(n, len(chunks)))]

    @staticmethod
    def _fmt(doc: Document) -> dict:
        return {
            "text": doc.page_content[:1200],
            "source": doc.metadata.get("source", "PDF"),
            "page": int(doc.metadata.get("page", 0)) + 1,
        }

    def delete_thread(self, thread_id: str):
        with self._lock:
            self._stores.pop(thread_id, None)
            shutil.rmtree(self._dir(thread_id), ignore_errors=True)
