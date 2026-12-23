"""Tools the agent can call. Each returns text for the model, never a stack trace."""

import ast
import math
import operator
import re
import time

import httpx
from defusedxml import ElementTree
from langchain_core.tools import BaseTool, ToolException, tool
from pydicom.datadict import DicomDictionary

from .config import Settings

NCBI = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def fetch(method: str, url: str, **kwargs) -> httpx.Response:
    """HTTP with retries on rate limits, server errors and network failures."""
    for attempt in range(4):
        try:
            response = httpx.request(method, url, timeout=30, **kwargs)
        except httpx.TransportError:
            response = None
        if response is not None and response.status_code != 429 and response.status_code < 500:
            if response.is_error:
                raise ToolException(f"The service refused the request ({response.status_code}).")
            return response
        if attempt < 3:
            time.sleep(2**attempt)
    raise ToolException("The service is unavailable right now. Try another tool or stop.")


@tool
def search_pubmed(query: str, max_results: int = 5) -> str:
    """Search PubMed for biomedical papers. Returns PMID, title, journal and year.

    Use read_abstract on a PMID before relying on what a paper found.
    """
    ids = (
        fetch(
            "GET",
            f"{NCBI}/esearch.fcgi",
            params={
                "db": "pubmed",
                "term": query,
                "retmax": max(1, min(max_results, 10)),
                "retmode": "json",
                "sort": "relevance",
            },
        )
        .json()["esearchresult"]
        .get("idlist", [])
    )
    if not ids:
        return "No papers found. Try fewer or broader terms."
    result = fetch(
        "GET",
        f"{NCBI}/esummary.fcgi",
        params={"db": "pubmed", "id": ",".join(ids), "retmode": "json"},
    ).json()["result"]
    return "\n".join(
        f"PMID {i}: {result[i]['title']} {result[i]['source']}, {result[i]['pubdate'][:4]}. "
        f"https://pubmed.ncbi.nlm.nih.gov/{i}/"
        for i in ids
        if i in result
    )


@tool
def read_abstract(pmid: str) -> str:
    """Read the abstract of one PubMed paper by its PMID."""
    if not re.fullmatch(r"\d{1,9}", pmid):
        raise ToolException("A PMID is a number of up to 9 digits.")
    xml = fetch(
        "GET", f"{NCBI}/efetch.fcgi", params={"db": "pubmed", "id": pmid, "retmode": "xml"}
    ).text
    root = ElementTree.fromstring(xml)
    title = root.find(".//ArticleTitle")
    if title is None:
        return f"No paper found with PMID {pmid}."
    sections = []
    for part in root.findall(".//Abstract/AbstractText"):
        label = part.get("Label")
        text = "".join(part.itertext()).strip()
        sections.append(f"{label}: {text}" if label else text)
    abstract = "\n".join(sections) or "This record has no abstract."
    return (
        f"{''.join(title.itertext())}\n{abstract}\nSource: https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    )


@tool
def lookup_dicom(query: str) -> str:
    """Look up DICOM attributes by tag, like (0028,1050), or by words in the name."""
    digits = re.sub(r"[^0-9a-fA-F]", "", query)
    if len(digits) == 8 and re.fullmatch(r"[\s(]*[0-9a-fA-F]{4}[\s,]*[0-9a-fA-F]{4}[\s)]*", query):
        matches = [int(digits, 16)] if int(digits, 16) in DicomDictionary else []
    else:
        words = re.findall(r"[a-z0-9]+", query.lower())
        matches = [
            tag
            for tag, (_, _, name, _, _) in DicomDictionary.items()
            if words and all(w in name.lower() for w in words)
        ]
        matches.sort(key=lambda t: len(DicomDictionary[t][2]))
    if not matches:
        return "No matching DICOM attribute."
    lines = []
    for tag in matches[:10]:
        vr, vm, name, retired, keyword = DicomDictionary[tag]
        lines.append(
            f"({tag >> 16:04X},{tag & 0xFFFF:04X}) {name} | keyword {keyword} | VR {vr} | VM {vm}"
            + (" | RETIRED" if retired else "")
        )
    if len(matches) > 10:
        lines.append(f"{len(matches) - 10} more matches. Use more specific words.")
    return "\n".join(lines)


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCTIONS = {f: getattr(math, f) for f in ("sqrt", "log", "log2", "log10", "exp", "sin", "cos")}


def evaluate(expression: str) -> float:
    """Evaluate arithmetic by walking the syntax tree. Nothing else can execute."""

    def walk(node: ast.AST) -> float:
        match node:
            case ast.Constant(value=value) if type(value) in (int, float):
                return value
            case ast.Name(id="pi"):
                return math.pi
            case ast.UnaryOp() if type(node.op) in _OPS:
                return _OPS[type(node.op)](walk(node.operand))
            case ast.BinOp() if type(node.op) in _OPS:
                left, right = walk(node.left), walk(node.right)
                if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                    raise ValueError("exponent too large")
                return _OPS[type(node.op)](left, right)
            case ast.Call(func=ast.Name(id=name), args=[arg], keywords=[]) if name in _FUNCTIONS:
                return _FUNCTIONS[name](walk(arg))
        raise ValueError("only numbers, + - * / // % **, pi and basic functions are allowed")

    if len(expression) > 300:
        raise ValueError("expression too long")
    return walk(ast.parse(expression.strip(), mode="eval").body)


@tool
def calculate(expression: str) -> str:
    """Do arithmetic, for example voxel volumes: 0.7 * 0.7 * 1.25 * 512."""
    try:
        return f"{evaluate(expression):.10g}"
    except (ValueError, SyntaxError, ArithmeticError, TypeError, RecursionError) as exc:
        raise ToolException(f"Cannot calculate that: {exc}") from exc


def make_web_search(api_key: str) -> BaseTool:
    @tool
    def search_web(query: str) -> str:
        """Search the web for vendors, standards, news and anything not in PubMed."""
        results = fetch(
            "POST",
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"query": query, "max_results": 5},
        ).json()["results"]
        return "\n\n".join(f"{r['title']}\n{r['url']}\n{r['content']}" for r in results) or (
            "No results."
        )

    return search_web


def build_tools(settings: Settings) -> list[BaseTool]:
    tools = [search_pubmed, read_abstract, lookup_dicom, calculate]
    if settings.tavily_api_key:
        tools.append(make_web_search(settings.tavily_api_key))
    for t in tools:
        t.handle_tool_error = True  # give the model the message so it can recover
    return tools
