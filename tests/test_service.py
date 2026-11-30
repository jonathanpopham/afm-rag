"""Service behavior using real SQLite files and the real ASGI transport."""

import asyncio
import json
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from starlette.testclient import TestClient

from afm_rag.cli import main
from afm_rag.mcp_server import create_mcp_server
from afm_rag.store import HybridStore


def test_stats_requires_existing_database(tmp_path: Path, capsys) -> None:
    missing = tmp_path / "missing.db"
    result = main(["stats", "--db", str(missing)])
    print(json.dumps({"event": "missing-index", "exit": result, "created": missing.exists()}))
    assert result != 0
    assert not missing.exists()
    assert "ingest" in capsys.readouterr().err.lower()


def test_http_liveness_and_missing_index_readiness(tmp_path: Path) -> None:
    missing = tmp_path / "missing.db"
    server = create_mcp_server(db_path=missing)
    with TestClient(server.streamable_http_app()) as client:
        live = client.get("/healthz")
        ready = client.get("/readyz")
    print(json.dumps({"event": "probes", "live": live.status_code, "ready": ready.status_code}))
    assert live.status_code == 200
    assert live.json()["status"] == "ok"
    assert ready.status_code == 503
    assert not missing.exists()


def test_http_empty_index_is_not_ready(tmp_path: Path) -> None:
    db = tmp_path / "empty.db"
    with HybridStore(db):
        pass
    server = create_mcp_server(db_path=db)
    with TestClient(server.streamable_http_app()) as client:
        response = client.get("/readyz")
    print(json.dumps({"event": "empty-index", "status": response.status_code}))
    assert response.status_code == 503
    assert "empty" in response.json()["error"].lower()


def test_http_routes_preserve_mcp_transport(tmp_path: Path) -> None:
    server = create_mcp_server(db_path=tmp_path / "missing.db")
    with TestClient(server.streamable_http_app()) as client:
        response = client.post("/mcp", json={})
    assert response.status_code != 404


def test_mcp_rejects_unbounded_result_requests(tmp_path: Path) -> None:
    db = tmp_path / "index.db"
    with HybridStore(db):
        pass
    server = create_mcp_server(db_path=db)

    async def exercise() -> None:
        for name, arguments in [
            ("list_manuals", {"limit": 1001}),
            ("read_manual_section", {"doc_id": "manual", "max_chunks": 1001}),
        ]:
            with pytest.raises(ToolError, match="between 1 and 1000"):
                await server.call_tool(name, arguments)
            print(json.dumps({"event": "bounded-request", "tool": name, "rejected": True}))

    asyncio.run(exercise())


def test_mcp_answer_reports_missing_index_without_creating_it(tmp_path: Path) -> None:
    missing = tmp_path / "missing.db"
    server = create_mcp_server(db_path=missing)

    async def exercise() -> None:
        result = await server.call_tool("ask_manuals", {"question": "What is map scale?"})
        assert result.structured_content["exists"] is False

    asyncio.run(exercise())
    assert not missing.exists()


def test_http_missing_vectors_is_not_ready(tmp_path: Path, monkeypatch) -> None:
    import numpy as np

    from afm_rag.chunker import chunk_document
    from afm_rag.loader import load_markdown_dir

    source = tmp_path / "source"
    source.mkdir()
    (source / "scale.md").write_text("# Scale\nMap scale is a ratio of map to ground distance.")
    doc = load_markdown_dir(source)[0]
    chunks = chunk_document(doc)
    db = tmp_path / "index.db"
    with HybridStore(db, embedding_dims=4) as store, store.conn:
        store.upsert_manual(doc, chunks, np.ones((len(chunks), 4), dtype=np.float32))
        store.conn.execute("DELETE FROM chunks_vec")
    monkeypatch.setenv("AFM_RAG_OLLAMA_URL", "http://127.0.0.1:9")
    server = create_mcp_server(db_path=db, embedding_dims=4)
    with TestClient(server.streamable_http_app()) as client:
        response = client.get("/readyz")
    print(json.dumps({"event": "missing-vectors", "response": response.json()}))
    assert response.status_code == 503
    assert "vector" in response.json()["error"].lower()
