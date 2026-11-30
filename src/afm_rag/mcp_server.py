"""Local stdio MCP server exposing afm-rag search and manual inspection tools."""

import argparse
import os
import sqlite3
import threading
from contextlib import ExitStack
from functools import wraps
from pathlib import Path

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import JSONResponse

from afm_rag.embeddings import (
    DEFAULT_EMBED_DIMS,
    DEFAULT_EMBED_MODEL,
    DEFAULT_OLLAMA_URL,
    OllamaEmbedder,
)
from afm_rag.generator import DEFAULT_CHAT_MODEL, OllamaGenerator
from afm_rag.pipeline import ask_manuals as answer_from_index
from afm_rag.store import HybridStore


def _operational_errors(function):
    """Expose deliberate operational errors through MCP instead of generic crash messages."""

    @wraps(function)
    def call(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (OSError, ValueError, sqlite3.Error, httpx.HTTPError) as exc:
            raise ToolError(str(exc)) from exc

    return call


def _missing_db_payload(path: Path) -> dict[str, object]:
    """Return a structured error payload when the SQLite index file is missing."""
    return {
        "exists": False,
        "error": (
            f"Database file does not exist: {path}. "
            f"Run 'uv run afm-rag ingest <source> --db {path}' first."
        ),
    }


def create_mcp_server(
    db_path: Path | None = None,
    embedder: OllamaEmbedder | None = None,
    embedding_dims: int | None = None,
) -> MCPServer:
    """Create and configure the local MCPServer with afm-rag manual tools."""
    resolved_db = (
        db_path if db_path is not None else Path(os.environ.get("AFM_RAG_DB", "afm_rag.db"))
    )
    resolved_url = os.environ.get("AFM_RAG_OLLAMA_URL", DEFAULT_OLLAMA_URL)
    resolved_model = os.environ.get("AFM_RAG_EMBED_MODEL", DEFAULT_EMBED_MODEL)
    chat_model = os.environ.get("AFM_RAG_CHAT_MODEL", DEFAULT_CHAT_MODEL)
    resolved_dims = (
        embedding_dims
        if embedding_dims is not None
        else int(os.environ.get("AFM_RAG_EMBED_DIMS", str(DEFAULT_EMBED_DIMS)))
    )

    server = MCPServer("afm-rag")
    generation_slot = threading.BoundedSemaphore(1)

    @server.custom_route("/healthz", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "revision": os.environ.get("AFM_RAG_REVISION")})

    @server.custom_route("/readyz", methods=["GET"])
    async def readiness(request: Request) -> JSONResponse:
        try:
            with HybridStore(resolved_db, embedding_dims=resolved_dims, read_only=True) as store:
                row = store.conn.execute("SELECT rowid FROM chunks LIMIT 1").fetchone()
                if row is None:
                    raise ValueError("Index is empty. Run afm-rag ingest first.")
                for table, key in (("chunks_vec", "chunk_rowid"), ("chunks_fts", "rowid")):
                    if (
                        store.conn.execute(
                            f"SELECT 1 FROM {table} WHERE {key} = ?", (row[0],)
                        ).fetchone()
                        is None
                    ):
                        raise ValueError(
                            "Index vector or full-text rows are missing. Run afm-rag audit."
                        )
            async with httpx.AsyncClient(timeout=2.0) as client:
                response = await client.get(resolved_url.rstrip("/") + "/api/tags")
                response.raise_for_status()
                models = {model["name"] for model in response.json()["models"]}
                if resolved_model not in models:
                    raise ValueError(f"Embedding model is unavailable: {resolved_model}")
                if chat_model not in models:
                    raise ValueError(f"Answer model is unavailable: {chat_model}")
        except (OSError, ValueError, KeyError, sqlite3.Error, httpx.HTTPError) as exc:
            return JSONResponse({"status": "unavailable", "error": str(exc)}, status_code=503)
        return JSONResponse(
            {"status": "ready", "embedding_model": resolved_model, "chat_model": chat_model}
        )

    @server.tool()
    @_operational_errors
    def index_stats() -> dict[str, object]:
        """Return counts of indexed manuals, chunks, categories, and statuses."""
        if not resolved_db.is_file():
            return _missing_db_payload(resolved_db)

        with HybridStore(resolved_db, embedding_dims=resolved_dims, read_only=True) as store:
            return {"exists": True, "db_path": str(resolved_db), **store.stats()}

    @server.tool()
    @_operational_errors
    def list_manuals(
        category: str | None = None,
        subcategory: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> dict[str, object]:
        """List indexed field manuals filtered by category, subcategory, and status."""
        if not 1 <= limit <= 1000:
            raise ToolError("limit must be between 1 and 1000")
        if not resolved_db.is_file():
            return _missing_db_payload(resolved_db)

        with HybridStore(resolved_db, embedding_dims=resolved_dims, read_only=True) as store:
            manuals = store.list_manuals(
                category=category,
                subcategory=subcategory,
                status=status,
                limit=limit,
            )
        return {"manuals": manuals, "count": len(manuals)}

    @server.tool()
    @_operational_errors
    def search_manuals(
        query: str,
        top_k: int = 5,
        category: str | None = None,
        subcategory: str | None = None,
        status: str | None = None,
    ) -> dict[str, object]:
        """Run hybrid vector and FTS5 keyword search across indexed field manuals."""
        if not query.strip() or len(query) > 2000:
            raise ToolError("query must contain 1 to 2000 characters")
        if not 1 <= top_k <= 50:
            raise ToolError("top_k must be between 1 and 50")
        if not resolved_db.is_file():
            return _missing_db_payload(resolved_db)

        with ExitStack() as stack:
            store = stack.enter_context(
                HybridStore(resolved_db, embedding_dims=resolved_dims, read_only=True)
            )
            active_embedder = (
                embedder
                if embedder is not None
                else stack.enter_context(
                    OllamaEmbedder(
                        model=resolved_model,
                        base_url=resolved_url,
                        dimensions=resolved_dims,
                    )
                )
            )
            query_vec = active_embedder.embed_query(query)
            hits = store.search_hybrid(
                query=query,
                query_embedding=query_vec,
                top_k=top_k,
                category=category,
                subcategory=subcategory,
                status=status,
            )

        items = [
            {
                "chunk_id": hit.chunk.chunk_id,
                "doc_id": hit.chunk.doc_id,
                "title": hit.chunk.title,
                "designation": hit.chunk.designation,
                "status": hit.chunk.status,
                "edition_date": hit.chunk.edition_date,
                "category": hit.chunk.category,
                "subcategory": hit.chunk.subcategory,
                "section_path": hit.chunk.section_path,
                "score": hit.score,
                "vector_rank": hit.vector_rank,
                "lexical_rank": hit.lexical_rank,
                "text": hit.chunk.text,
            }
            for hit in hits
        ]
        return {"query": query, "count": len(items), "results": items}

    @server.tool()
    @_operational_errors
    def read_manual_section(
        doc_id: str,
        section_query: str | None = None,
        max_chunks: int = 12,
    ) -> dict[str, object]:
        """Read ordered chunks from one manual, filtered optionally by section title."""
        if not 1 <= max_chunks <= 1000:
            raise ToolError("max_chunks must be between 1 and 1000")
        if not resolved_db.is_file():
            return _missing_db_payload(resolved_db)

        with HybridStore(resolved_db, embedding_dims=resolved_dims, read_only=True) as store:
            chunks = store.get_section(
                doc_id=doc_id,
                section_query=section_query,
                max_chunks=max_chunks,
            )

        items = [
            {
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "section_path": chunk.section_path,
                "status": chunk.status,
                "designation": chunk.designation,
                "edition_date": chunk.edition_date,
                "text": chunk.text,
            }
            for chunk in chunks
        ]
        return {"doc_id": doc_id, "count": len(items), "chunks": items}

    @server.tool()
    @_operational_errors
    def ask_manuals(
        question: str,
        top_k: int = 5,
        status: str | None = "active",
        category: str | None = None,
        subcategory: str | None = None,
    ) -> dict[str, object]:
        """Answer from retrieved excerpts with numbered citations; default to active manuals."""
        if not question.strip() or len(question) > 2000:
            raise ToolError("question must contain 1 to 2000 characters")
        if not 1 <= top_k <= 10:
            raise ToolError("top_k must be between 1 and 10")
        if not resolved_db.is_file():
            return _missing_db_payload(resolved_db)
        if not generation_slot.acquire(blocking=False):
            raise ToolError("An answer is already generating. Retry after it completes.")
        try:
            with (
                OllamaEmbedder(
                    model=resolved_model, base_url=resolved_url, dimensions=resolved_dims
                ) as active_embedder,
                OllamaGenerator(
                    model=chat_model,
                    base_url=resolved_url,
                ) as generator,
            ):
                answer = answer_from_index(
                    question,
                    resolved_db,
                    top_k=top_k,
                    status=status,
                    category=category,
                    subcategory=subcategory,
                    embedder=active_embedder,
                    generator=generator,
                    embedding_dims=resolved_dims,
                )
            return {
                "question": question,
                "answer": answer.answer,
                "model": answer.model,
                "sources": [
                    {
                        "citation": index,
                        "doc_id": hit.chunk.doc_id,
                        "chunk_id": hit.chunk.chunk_id,
                        "title": hit.chunk.title,
                        "section_path": hit.chunk.section_path,
                        "status": hit.chunk.status,
                        "edition_date": hit.chunk.edition_date,
                        "text": hit.chunk.text,
                    }
                    for index, hit in enumerate(answer.citations, 1)
                ],
            }
        finally:
            generation_slot.release()

    return server


def main() -> None:
    """Start stdio by default, or explicitly opt in to a local HTTP service."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--db", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8742)
    args = parser.parse_args()
    server = create_mcp_server(db_path=args.db)
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport="streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
