"""Scripted chat model used when no GROQ_API_KEY is set (demo mode / tests).

It implements just enough of the chat-model interface for LangGraph: it can
stream tokens and emit tool calls, so the full agent loop, SSE streaming and UI
can be exercised without any external service."""
import json
import re
import uuid
from typing import Any, Iterator

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

MATH = re.compile(r"(?<![\w.])\(?\d[\d\s.+\-*/%^()]*[+\-*/%^][\d\s.+\-*/%^()]*\d\)?")
TICKER = re.compile(r"\b(?:stock|share|price)\b.*?\b([A-Z]{2,5})\b")


class DemoChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "demo"

    def bind_tools(self, tools, **kwargs):
        return self

    # -- decide what to do ---------------------------------------------------
    def _plan(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if last.type == "tool":
            return AIMessage(content=self._summarise_tool(last))
        system = next((m.content for m in messages if m.type == "system"), "")
        question = next((str(m.content) for m in reversed(messages) if m.type == "human"), "")
        call = None
        if (m := MATH.search(question)):
            call = ("calculator", {"expression": m.group(0).strip()})
        elif (m := TICKER.search(question)):
            call = ("get_stock_price", {"symbol": m.group(1)})
        elif re.search(r"\b(search|latest|news|today|weather)\b", question, re.I):
            call = ("web_search", {"query": question})
        if call:
            return AIMessage(
                content="",
                tool_calls=[{"name": call[0], "args": call[1], "id": f"call_{uuid.uuid4().hex[:8]}"}],
            )
        passages = re.findall(r"\[Source: (.+?), page (\d+)\]\n(.+?)(?=\n\n\[Source|\Z)", system, re.S)
        if passages:
            src, page, text = passages[0]
            return AIMessage(
                content=f"Based on **{src}** (page {page}):\n\n> {text.strip()[:500]}\n\n"
                "(Demo mode: set `GROQ_API_KEY` for real LLM answers.)"
            )
        return AIMessage(
            content="Hi! I'm running in **demo mode** (no `GROQ_API_KEY` set). Try a calculation like "
            "`(12.5 * 4) / 3`, ask for a stock price like `stock price of AAPL`, or upload a PDF and ask about it."
        )

    @staticmethod
    def _summarise_tool(msg: BaseMessage) -> str:
        try:
            data = json.loads(msg.content)
        except Exception:
            return f"Tool output: {msg.content}"
        if isinstance(data, dict) and "error" in data:
            return f"The `{msg.name}` tool reported an error: {data['error']}"
        if msg.name == "calculator":
            return f"`{data['expression']}` = **{data['result']}**"
        if msg.name == "get_stock_price":
            return f"**{data['symbol']}** is trading at **{data['price']}** ({data['change_percent']})."
        if msg.name == "web_search" and isinstance(data, list):
            return "Top results:\n\n" + "\n".join(f"- [{h['title']}]({h['url']})" for h in data[:5])
        return f"Tool result: {json.dumps(data)[:500]}"

    # -- BaseChatModel interface -------------------------------------------------
    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._plan(messages))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        plan = self._plan(messages)
        if plan.tool_calls:
            tc = plan.tool_calls[0]
            yield ChatGenerationChunk(message=AIMessageChunk(
                content="",
                tool_call_chunks=[{"name": tc["name"], "args": json.dumps(tc["args"]), "id": tc["id"], "index": 0}],
            ))
            return
        for word in re.findall(r"\S+\s*", plan.content):
            yield ChatGenerationChunk(message=AIMessageChunk(content=word))
