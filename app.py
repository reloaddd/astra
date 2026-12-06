import os
from pathlib import Path
import re
import shutil
import stat
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from git import Repo
import numpy as np
from ollama import chat, list as ollama_list
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from tree_sitter import Language, Parser
import tree_sitter_python as tspy

# ---------------------------------------------------------------------------
# App & Models Setup
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
WORKSPACE_DIR = BASE_DIR / "workspace"

app = FastAPI(title="CodeSketch GraphRAG")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
reranker = CrossEncoder(RERANKER_MODEL_NAME)

python_lang = Language(tspy.language())
parser = Parser(python_lang)

STATE: dict[str, Any] = {
    "source": "",
    "file_count": 0,
    "retrievable_units": [],
    "document_vectors": None,
    "bm25": None,
    "code_graph": {
        "unit_by_id": {},
        "edges": [],
        "outgoing": {},
        "incoming": {},
    },
}


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class IngestRequest(BaseModel):
    source: str


class ChatRequest(BaseModel):
    question: str
    model: str = "deepseek-r1:7b"
    num_ctx: int = 8192
    top_k: int = 3
    max_neighbors: int = 4


# ---------------------------------------------------------------------------
# Tree-sitter Extraction & Graph Construction
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\S", text.lower())


def _remove_readonly(func, path, excinfo):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _slice_text(node, raw_bytes: bytes) -> str:
    return raw_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _enclosing_class(node) -> str | None:
    curr = node.parent
    while curr is not None:
        if curr.type == "class_definition":
            name_node = curr.child_by_field_name("name")
            if name_node:
                return name_node.text.decode("utf-8", errors="replace")
        curr = curr.parent
    return None


def _extract_calls(node, raw_bytes: bytes) -> list[str]:
    calls: list[str] = []

    def _walk(n):
        if n.type == "call":
            fn = n.child_by_field_name("function")
            if fn is not None:
                calls.append(_slice_text(fn, raw_bytes))
        for child in n.children:
            _walk(child)

    _walk(node)
    return list(dict.fromkeys(calls))


def _append_unit(
    units: list[dict],
    *,
    file_path: str,
    kind: str,
    symbol_name: str,
    parent_class: str | None,
    start_line: int,
    end_line: int,
    code_slice: str,
    calls: list[str],
) -> None:
    header = (
        f"# File: {file_path} | Lines: {start_line}-{end_line}\n"
        f"# Kind: {kind} | Symbol: {symbol_name} | Class: {parent_class or 'None'}\n"
        f"# Calls: {', '.join(calls) if calls else 'None'}"
    )
    units.append(
        {
            "id": f"{file_path}:{symbol_name}:{start_line}",
            "file_path": file_path,
            "kind": kind,
            "symbol_name": symbol_name,
            "parent_class": parent_class,
            "start_line": start_line,
            "end_line": end_line,
            "calls": calls,
            "code": code_slice,
            "text": f"{header}\n\n{code_slice}",
        }
    )


def _extract_units_from_tree(tree, code: str, file_path: str, units: list[dict]) -> None:
    if not code.strip() or tree is None or tree.root_node is None:
        return

    raw_bytes = code.encode("utf-8")
    found_symbols = False

    def _visit(node):
        nonlocal found_symbols
        if node.type in ("function_definition", "class_definition"):
            found_symbols = True
            name_node = node.child_by_field_name("name")
            symbol_name = (
                name_node.text.decode("utf-8", errors="replace")
                if name_node
                else "<anonymous>"
            )
            parent_class = (
                _enclosing_class(node)
                if node.type == "function_definition"
                else None
            )
            kind = (
                "method"
                if (node.type == "function_definition" and parent_class)
                else ("function" if node.type == "function_definition" else "class")
            )
            _append_unit(
                units,
                file_path=file_path,
                kind=kind,
                symbol_name=symbol_name,
                parent_class=parent_class,
                start_line=node.start_point.row + 1,
                end_line=node.end_point.row + 1,
                code_slice=_slice_text(node, raw_bytes),
                calls=_extract_calls(node, raw_bytes),
            )

        for child in node.children:
            _visit(child)

    _visit(tree.root_node)

    if not found_symbols:
        root = tree.root_node
        _append_unit(
            units,
            file_path=file_path,
            kind="module",
            symbol_name=Path(file_path).name,
            parent_class=None,
            start_line=root.start_point.row + 1,
            end_line=root.end_point.row + 1,
            code_slice=code,
            calls=_extract_calls(root, raw_bytes),
        )


def build_code_graph(units: list[dict]) -> dict:
    """Build symbol nodes, call edges, and class-method containment edges."""
    unit_by_id = {u["id"]: u for u in units}
    symbol_to_ids: dict[str, list[str]] = {}
    for u in units:
        symbol_to_ids.setdefault(u["symbol_name"], []).append(u["id"])

    outgoing: dict[str, list[dict]] = {u["id"]: [] for u in units}
    incoming: dict[str, list[dict]] = {u["id"]: [] for u in units}
    edges: list[dict] = []

    for u in units:
        src_id = u["id"]

        if u["kind"] == "method" and u["parent_class"]:
            for cls_id in symbol_to_ids.get(u["parent_class"], []):
                if unit_by_id[cls_id]["kind"] == "class":
                    edge = {"source": cls_id, "target": src_id, "relation": "CONTAINS"}
                    edges.append(edge)
                    outgoing[cls_id].append(edge)
                    incoming[src_id].append(edge)

        for raw_call in u.get("calls", []):
            short_name = raw_call.split(".")[-1]
            targets = symbol_to_ids.get(raw_call) or symbol_to_ids.get(short_name) or []
            for tgt_id in targets:
                if tgt_id == src_id:
                    continue
                edge = {
                    "source": src_id,
                    "target": tgt_id,
                    "relation": "CALLS",
                    "raw_call": raw_call,
                }
                edges.append(edge)
                outgoing[src_id].append(edge)
                incoming[tgt_id].append(edge)

    return {
        "unit_by_id": unit_by_id,
        "edges": edges,
        "outgoing": outgoing,
        "incoming": incoming,
    }


def ingest_repository(source: str) -> dict:
    cleaned = source.strip()
    if not cleaned:
        raise ValueError("Please provide a GitHub repository URL or a local folder path.")

    local_candidate = Path(cleaned)
    if local_candidate.exists() and local_candidate.is_dir():
        target_dir = local_candidate.resolve()
    else:
        if WORKSPACE_DIR.exists():
            shutil.rmtree(WORKSPACE_DIR, onexc=_remove_readonly)
        WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
        Repo.clone_from(cleaned, str(WORKSPACE_DIR))
        target_dir = WORKSPACE_DIR.resolve()

    units: list[dict] = []
    py_file_count = 0

    for root, dirs, files in os.walk(target_dir):
        dirs[:] = [
            d
            for d in dirs
            if d not in {".git", "__pycache__", ".venv", "venv", "node_modules"}
        ]
        for file in files:
            if file.endswith(".py"):
                py_file_count += 1
                abs_path = Path(root) / file
                rel_path = abs_path.relative_to(target_dir).as_posix()
                with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
                    code = f.read()
                tree = parser.parse(bytes(code, "utf-8"))
                _extract_units_from_tree(tree, code, rel_path, units)

    code_graph = build_code_graph(units)

    if units:
        texts = [u["text"] for u in units]
        doc_vectors = embedding_model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        bm25_index = BM25Okapi([tokenize(t) for t in texts])
    else:
        doc_vectors = None
        bm25_index = None

    STATE["source"] = cleaned
    STATE["file_count"] = py_file_count
    STATE["retrievable_units"] = units
    STATE["document_vectors"] = doc_vectors
    STATE["bm25"] = bm25_index
    STATE["code_graph"] = code_graph

    return {
        "source": cleaned,
        "file_count": py_file_count,
        "symbol_count": len(units),
        "edge_count": len(code_graph["edges"]),
    }


# ---------------------------------------------------------------------------
# Hybrid Retrieval + Graph Expansion + Ollama Answer
# ---------------------------------------------------------------------------
def retrieve_lesson2_pipeline(question: str, top_k: int = 3) -> list[dict]:
    """BM25 + BGE + RRF + cross-encoder reranking over indexed units."""
    candidate_records = STATE["retrievable_units"]
    doc_vectors = STATE["document_vectors"]
    bm25 = STATE["bm25"]

    if not candidate_records or doc_vectors is None or bm25 is None:
        return []

    texts = [record["text"] for record in candidate_records]

    bm25_scores = bm25.get_scores(tokenize(question))
    bm25_rank = np.argsort(bm25_scores)[::-1]

    query_vector = embedding_model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]
    dense_scores = doc_vectors @ query_vector
    dense_rank = np.argsort(dense_scores)[::-1]

    rrf_scores = np.zeros(len(candidate_records), dtype=float)
    for rank_list in (bm25_rank, dense_rank):
        for rank_position, record_index in enumerate(rank_list, start=1):
            rrf_scores[record_index] += 1 / (60 + rank_position)

    candidate_indices = np.argsort(rrf_scores)[::-1][: min(6, len(candidate_records))]

    pairs = [(question, texts[index]) for index in candidate_indices]
    rerank_scores = reranker.predict(pairs)
    final_order = np.argsort(rerank_scores)[::-1][:top_k]

    results = []
    for position in final_order:
        record_index = int(candidate_indices[position])
        result = dict(candidate_records[record_index])
        result["rerank_score"] = float(rerank_scores[position])
        results.append(result)

    return results


def graph_rag_retrieve(
    question: str,
    top_k: int = 3,
    max_neighbors: int = 4,
) -> dict:
    top_hits = retrieve_lesson2_pipeline(question, top_k=top_k)
    graph = STATE["code_graph"]
    unit_by_id = graph["unit_by_id"]
    outgoing = graph["outgoing"]
    incoming = graph["incoming"]

    seen_ids = {hit["id"] for hit in top_hits}
    neighbor_records: list[dict] = []
    traversed_edges: list[dict] = []

    for hit in top_hits:
        seed_id = hit["id"]
        related_edges = outgoing.get(seed_id, []) + incoming.get(seed_id, [])

        for edge in related_edges:
            if len(neighbor_records) >= max_neighbors:
                break
            other_id = edge["target"] if edge["source"] == seed_id else edge["source"]
            if other_id in unit_by_id and other_id not in seen_ids:
                seen_ids.add(other_id)
                traversed_edges.append(edge)
                neighbor_records.append(unit_by_id[other_id])

    context_blocks = [hit["text"] for hit in top_hits] + [
        f"# Related via graph\n{nbr['text']}" for nbr in neighbor_records
    ]

    return {
        "question": question,
        "top_hits": top_hits,
        "neighbor_records": neighbor_records,
        "edges": traversed_edges,
        "context": "\n\n---\n\n".join(context_blocks),
    }


def answer_with_context(
    question: str,
    context: str,
    model: str = "deepseek-r1:7b",
    num_ctx: int = 8192,
) -> str:
    system_prompt = (
        "You are a helpful code assistant answering questions using ONLY the provided "
        "repository context and graph relationships. Cite file paths, symbols, "
        "and line numbers when possible. If the context does not contain enough "
        "information, say so clearly."
    )
    user_prompt = f"Context:\n{context}\n\nQuestion:\n{question}"

    response = chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={
            "temperature": 0.1,
            "num_ctx": num_ctx,
        },
    )
    raw_content = response.message.content or ""
    # Strip <think>...</think> blocks if a reasoning model emits them, keeping final answer clean
    cleaned = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
    return cleaned or raw_content


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/ingest")
def api_ingest(req: IngestRequest):
    try:
        stats = ingest_repository(req.source)
        return {"ok": True, **stats}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/graph")
def api_graph():
    units = STATE["retrievable_units"]
    graph = STATE["code_graph"]
    symbols = []
    for u in units:
        uid = u["id"]
        symbols.append(
            {
                "id": uid,
                "file_path": u["file_path"],
                "kind": u["kind"],
                "symbol_name": u["symbol_name"],
                "parent_class": u["parent_class"],
                "start_line": u["start_line"],
                "end_line": u["end_line"],
                "calls": u["calls"],
                "code": u["code"],
                "outgoing": graph["outgoing"].get(uid, []),
                "incoming": graph["incoming"].get(uid, []),
            }
        )

    return {
        "source": STATE["source"],
        "file_count": STATE["file_count"],
        "symbol_count": len(units),
        "edge_count": len(graph["edges"]),
        "nodes": symbols,
        "edges": graph["edges"],
    }


@app.get("/api/models")
def api_models():
    try:
        installed = [m.model for m in ollama_list().models]
        return {"models": installed}
    except Exception as exc:
        return {"models": [], "error": str(exc)}


@app.post("/api/chat")
def api_chat(req: ChatRequest):
    if not STATE["retrievable_units"]:
        raise HTTPException(
            status_code=400,
            detail="No repository ingested yet! Paste a GitHub URL or folder path in the sidebar first.",
        )
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        rag = graph_rag_retrieve(
            question=req.question,
            top_k=req.top_k,
            max_neighbors=req.max_neighbors,
        )
        answer = answer_with_context(
            question=req.question,
            context=rag["context"],
            model=req.model,
            num_ctx=req.num_ctx,
        )
        return {
            "answer": answer,
            "top_hits": rag["top_hits"],
            "neighbor_records": rag["neighbor_records"],
            "edges": rag["edges"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc