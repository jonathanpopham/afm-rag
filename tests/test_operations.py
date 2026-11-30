"""Regression tests for source coverage and truthful command exit status."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from afm_rag.chunker import chunk_document
from afm_rag.cli import main
from afm_rag.loader import load_markdown_dir
from afm_rag.store import HybridStore


def test_audit_detects_missing_source_and_vector_rows(tmp_path: Path, capsys) -> None:
    source = tmp_path / "manuals"
    source.mkdir()
    (source / "navigation.md").write_text(
        "# Map scale\nOne unit on a 1:50000 map is 50000 units.\n"
    )
    doc = load_markdown_dir(source)[0]
    chunks = chunk_document(doc)
    db = tmp_path / "index.db"
    with HybridStore(db, embedding_dims=4) as store:
        store.upsert_manual(doc, chunks, np.ones((len(chunks), 4), dtype=np.float32))
    assert main(["audit", "--db", str(db), "--source", str(source)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["consistent"] and report["source_complete"]
    assert report["counts"]["vectors"] == len(chunks)

    (source / "missing.md").write_text("# Declination\nMagnetic north differs from grid north.\n")
    assert main(["audit", "--db", str(db), "--source", str(source)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["missing_documents"] == ["missing"]
    assert not report["source_complete"]

    with HybridStore(db, embedding_dims=4) as store, store.conn:
        store.conn.execute("DELETE FROM chunks_vec")
    assert main(["audit", "--db", str(db)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["consistent"]
    print(json.dumps({"event": "audit", "detected": ["missing source", "missing vectors"]}))


def test_read_commands_do_not_modify_the_index(tmp_path: Path) -> None:
    db = tmp_path / "index.db"
    with HybridStore(db):
        pass
    with HybridStore(db, read_only=True) as store:
        import sqlite3

        import pytest

        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            store.conn.execute("DELETE FROM manuals")


def test_eval_rejects_empty_gold_labels(tmp_path: Path, capsys) -> None:
    db = tmp_path / "index.db"
    with HybridStore(db):
        pass
    cases = tmp_path / "cases.json"
    cases.write_text(
        json.dumps(
            [
                {
                    "question": "What is map scale?",
                    "expected_doc_substr": "",
                    "expected_section_substr": "",
                }
            ]
        )
    )
    assert main(["eval", "--db", str(db), "--cases", str(cases)]) == 1
    assert "nonempty" in capsys.readouterr().err


def test_ingest_rejects_source_without_manuals(tmp_path: Path, capsys) -> None:
    source = tmp_path / "empty-source"
    source.mkdir()
    db = tmp_path / "index.db"
    assert main(["ingest", str(source), "--db", str(db)]) == 1
    assert "no matching manuals" in capsys.readouterr().err.lower()


def test_completed_managed_import_is_not_repeated(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    db = tmp_path / "index.db"
    with HybridStore(db):
        pass
    report = tmp_path / "report.json"
    completed = {
        "phase": "complete",
        "revision": "tested-revision",
        "source": str(source.resolve()),
        "db": str(db.resolve()),
    }
    report.write_text(json.dumps(completed))
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(root / "tools/complete_import.py"),
            "--source",
            str(source),
            "--db",
            str(db),
            "--report",
            str(report),
        ],
        env={**os.environ, "AFM_RAG_REVISION": "tested-revision", "PYTHONPATH": str(root / "src")},
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )
    print(
        json.dumps(
            {"event": "completed-import", "exit": result.returncode, "stderr": result.stderr}
        )
    )
    assert result.returncode == 0
    assert json.loads(report.read_text()) == completed
