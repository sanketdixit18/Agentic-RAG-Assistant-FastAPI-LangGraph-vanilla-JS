"""The LangGraph agent: chat node <-> tool node, with SQLite checkpointing."""
import sqlite3
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from .config import Settings
from .rag import RagStore
from .tools import calculator, make_rag_tool, make_stock_tool, web_search

SYSTEM_PROMPT = """You are an intelligent agentic AI assistant.
Use tools when they materially help and never claim to have used a tool you did not call.
Use `calculator` for arithmetic, `get_stock_price` for quotes, `web_search` for current
information and `rag_tool` for detailed PDF retrieval (summaries, specific pages).
If PDF passages are supplied, prioritise them for questions about the documents, cite the file
name and page number, and never invent details absent from the retrieved text.
Format answers in concise Markdown."""


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_context(messages: list[BaseMessage], char_budget: int = 3500) -> list[BaseMessage]:
    """Keep the current turn intact; trim older history to a character budget."""
    humans = [i for i, m in enumerate(messages) if m.type == "human"]
    if not humans:
        return list(messages)
    history, current = messages[: humans[-1]], messages[humans[-1]:]
    kept, used = [], 0
    for m in reversed(history):
        if m.type not in ("human", "ai") or (m.type == "ai" and (not m.content or m.tool_calls)):
            continue
        used += len(str(m.content))
        if used > char_budget:
            break
        kept.append(m)
    kept.reverse()
    while kept and kept[0].type != "human":
        kept.pop(0)
    return kept + list(current)


def build_agent(llm, rag: RagStore, settings: Settings):
    tools = [web_search, make_stock_tool(settings.alpha_vantage_key), calculator, make_rag_tool(rag)]
    llm_with_tools = llm.bind_tools(tools)

    def chat_node(state: ChatState, config: RunnableConfig) -> dict:
        thread_id = str(config["configurable"]["thread_id"])
        messages = build_context(state["messages"])
        question = next((str(m.content) for m in reversed(messages) if m.type == "human"), "")
        system, sources = SYSTEM_PROMPT, []
        files = rag.documents(thread_id)
        turn = messages[max((i for i, m in enumerate(messages) if m.type == "human"), default=0):]
        used_other_tool = any(m.type == "tool" and m.name != "rag_tool" for m in turn)
        if files and used_other_tool:
            pass  # answering from a calculator / web / stock result: no PDF context needed
        elif files:
            # Retrieve up-front so grounded answers never hinge on the model choosing a tool.
            sources = rag.search(thread_id, question, k=4)
            names = ", ".join(f["name"] for f in files)
            context = "\n\n".join(f"[Source: {s['source']}, page {s['page']}]\n{s['text']}" for s in sources)
            system += f"\n\nIndexed PDFs: {names}. Retrieved passages for the latest question:\n\n{context}"
        else:
            system += "\n\nNo PDF is indexed in this chat; ask the user to upload one for document questions."
        response = llm_with_tools.invoke([SystemMessage(content=system), *messages], config=config)
        if sources and not response.tool_calls:
            seen = sorted({(s["source"], s["page"]) for s in sources})
            response.additional_kwargs["sources"] = [{"source": a, "page": b} for a, b in seen]
        return {"messages": [response]}

    conn = sqlite3.connect(str(Path(settings.data_dir) / "checkpoints.db"), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    checkpointer.setup()

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
    return graph.compile(checkpointer=checkpointer), checkpointer
