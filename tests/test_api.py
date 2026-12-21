"""End-to-end API tests. Run in demo mode, so no API keys or model downloads are needed."""
import io
import json
import uuid

import pytest
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

from backend.config import Settings
from backend.main import create_app


def make_pdf(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for i, line in enumerate(text.split("\n")):
        c.drawString(72, 750 - 20 * i, line)
    c.save()
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path):
    app = create_app(Settings(demo=True, data_dir=tmp_path, chats_per_minute=1000))
    with TestClient(app) as c:
        c.headers["X-Client-Id"] = str(uuid.uuid4())
        yield c


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def new_thread(client) -> str:
    return client.post("/api/threads").json()["id"]


def test_health(client):
    assert client.get("/api/health").json()["demo_mode"] is True


def test_client_id_required_and_validated(client):
    assert client.get("/api/threads", headers={"X-Client-Id": "nope"}).status_code == 400


def test_thread_lifecycle_and_isolation(client):
    tid = new_thread(client)
    assert [t["id"] for t in client.get("/api/threads").json()] == [tid]
    other = {"X-Client-Id": str(uuid.uuid4())}
    assert client.get("/api/threads", headers=other).json() == []
    assert client.get(f"/api/threads/{tid}/messages", headers=other).status_code == 404
    assert client.patch(f"/api/threads/{tid}", json={"title": "Renamed"}).json()["title"] == "Renamed"
    assert client.delete(f"/api/threads/{tid}").status_code == 204
    assert client.get("/api/threads").json() == []


def test_chat_uses_calculator_tool_and_persists(client):
    tid = new_thread(client)
    r = client.post(f"/api/threads/{tid}/chat", json={"message": "what is (12.5 * 4) / 3 ?"})
    names = [e for e, _ in parse_sse(r.text)]
    events = parse_sse(r.text)
    assert "tool_start" in names and "tool_end" in names and names[-1] == "done"
    assert any(d.get("name") == "calculator" for e, d in events if e == "tool_start")
    answer = "".join(d["text"] for e, d in events if e == "token")
    assert "16.666" in answer
    history = client.get(f"/api/threads/{tid}/messages").json()
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert history[1]["tools"] == ["calculator"]
    assert client.get("/api/threads").json()[0]["title"].startswith("what is")


def test_rag_upload_and_grounded_answer(client):
    tid = new_thread(client)
    pdf = make_pdf("Blockchain is a distributed ledger.\nBitcoin uses proof of work consensus.")
    r = client.post(f"/api/threads/{tid}/documents", files=[("files", ("notes.pdf", pdf, "application/pdf"))])
    assert r.json()["results"][0]["pages"] == 1
    again = client.post(f"/api/threads/{tid}/documents", files=[("files", ("copy.pdf", pdf, "application/pdf"))])
    assert again.json()["results"][0]["already_indexed"] is True
    assert client.get(f"/api/threads/{tid}/documents").json()[0]["name"] == "notes.pdf"
    r = client.post(f"/api/threads/{tid}/chat", json={"message": "What consensus does Bitcoin use?"})
    events = parse_sse(r.text)
    assert any(e == "sources" and d["sources"][0]["source"] == "notes.pdf" for e, d in events)
    assert "proof of work" in "".join(d["text"] for e, d in events if e == "token")


def test_rejects_bad_uploads_and_validates_input(client):
    tid = new_thread(client)
    r = client.post(f"/api/threads/{tid}/documents", files=[("files", ("x.pdf", b"not a pdf", "application/pdf"))])
    assert "not a valid PDF" in r.json()["results"][0]["error"]
    assert client.post(f"/api/threads/{tid}/chat", json={"message": ""}).status_code == 422


def test_calculator_is_not_eval():
    from backend.tools import safe_eval

    assert safe_eval("2 ^ 10 + 1") == 1025
    for bad in ("__import__('os').system('id')", "9**9999", "open('x')"):
        with pytest.raises(Exception):
            safe_eval(bad)
