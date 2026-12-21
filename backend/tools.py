"""Agent tools: web search, safe calculator, stock quotes, PDF retrieval."""
import ast
import operator as op

import requests
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

_OPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow,
    ast.USub: op.neg, ast.UAdd: op.pos,
}


def safe_eval(expr: str) -> float:
    """Evaluate an arithmetic expression without eval() (AST whitelist)."""

    def walk(n):
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            left, right = walk(n.left), walk(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large.")
            return _OPS[type(n.op)](left, right)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](walk(n.operand))
        raise ValueError("Only numbers and + - * / // % ** ( ) are allowed.")

    return walk(ast.parse(expr.replace("^", "**").strip(), mode="eval"))


@tool
def calculator(expression: str) -> dict:
    """Evaluate an arithmetic expression, e.g. '(12.5 * 4) / 3'. Always use this for maths."""
    try:
        return {"expression": expression, "result": safe_eval(expression)}
    except ZeroDivisionError:
        return {"error": "Division by zero."}
    except Exception as exc:
        return {"error": str(exc)}


@tool
def web_search(query: str) -> list | dict:
    """Search the web (DuckDuckGo) for current information, news or facts."""
    try:
        from ddgs import DDGS

        hits = DDGS().text(query, max_results=5, region="in-en")
        return [{"title": h.get("title"), "url": h.get("href"), "snippet": h.get("body")} for h in hits]
    except Exception as exc:
        return {"error": f"Web search failed: {exc}"}


def make_stock_tool(api_key: str):
    @tool
    def get_stock_price(symbol: str) -> dict:
        """Get the latest stock quote for a ticker symbol such as AAPL or IBM."""
        if not api_key:
            return {"error": "ALPHA_VANTAGE_API_KEY is not configured."}
        try:
            r = requests.get(
                "https://www.alphavantage.co/query",
                params={"function": "GLOBAL_QUOTE", "symbol": symbol.upper(), "apikey": api_key},
                timeout=20,
            )
            r.raise_for_status()
            data = r.json()
            for key in ("Error Message", "Note", "Information"):
                if key in data:
                    return {"error": data[key]}
            q = data.get("Global Quote") or {}
            if not q:
                return {"error": "No quote returned. Check the symbol or API rate limit."}
            return {
                "symbol": q.get("01. symbol"), "price": q.get("05. price"),
                "change": q.get("09. change"), "change_percent": q.get("10. change percent"),
                "latest_trading_day": q.get("07. latest trading day"),
            }
        except requests.RequestException as exc:
            return {"error": str(exc)}

    return get_stock_price


def make_rag_tool(rag):
    @tool
    def rag_tool(query: str, config: RunnableConfig, summarize: bool = False, page: int = 0) -> dict:
        """Search the PDFs uploaded in this chat. Set summarize=True for a whole-document
        overview, or page=N to read a specific page."""
        thread_id = str(config.get("configurable", {}).get("thread_id", ""))
        if not rag.has_documents(thread_id):
            return {"error": "No PDF is indexed in this conversation yet."}
        if page > 0:
            results = rag.page(thread_id, page)
        elif summarize:
            results = rag.overview(thread_id)
        else:
            results = rag.search(thread_id, query)
        return {"results": results} if results else {"message": "No matching text found.", "query": query}

    return rag_tool
