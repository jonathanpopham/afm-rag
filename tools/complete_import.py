"""Resume an import and write a durable completion report after a full coverage audit."""

import argparse
import fcntl
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

from afm_rag.audit import audit_index
from afm_rag.embeddings import DEFAULT_OLLAMA_URL, OllamaEmbedder
from afm_rag.pipeline import ingest_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    identity = {
        "revision": os.environ.get("AFM_RAG_REVISION"),
        "db": str(args.db.resolve()),
        "source": str(args.source.resolve()),
    }
    # A second managed importer must not contend with this one for model/database resources.
    lock = args.db.with_suffix(".import.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("An import is already running for this database.", flush=True)
        return 1
    if args.report.exists():
        previous = json.loads(args.report.read_text())
        if previous.get("phase") == "complete" and all(
            previous.get(key) == value for key, value in identity.items()
        ):
            print("This import already completed; keeping its audit report.", flush=True)
            return 0
    args.report.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat()

    def record(phase: str, **values) -> None:
        report = {
            "phase": phase,
            **identity,
            "started_at": started,
            "updated_at": datetime.now(UTC).isoformat(),
            **values,
        }
        temporary = args.report.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.report)
        print(json.dumps(report), flush=True)

    record("indexing")
    try:
        with OllamaEmbedder(
            base_url=os.environ.get("AFM_RAG_OLLAMA_URL", DEFAULT_OLLAMA_URL)
        ) as embedder:
            summary = ingest_path(
                args.source,
                args.db,
                embedder=embedder,
                max_chars=1800,
                overlap_chars=200,
                progress_callback=lambda stats, title: record(
                    "indexing", progress=stats, manual=title
                ),
            )
        record("auditing", summary=summary)
        audit = audit_index(args.db, args.source)
        complete = (
            not summary["manuals_failed"] and audit["consistent"] and audit["source_complete"]
        )
        record("complete" if complete else "failed", summary=summary, audit=audit)
        return 0 if complete else 1
    except Exception as exc:
        logging.getLogger(__name__).exception("Import failed")
        record("failed", error=f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
