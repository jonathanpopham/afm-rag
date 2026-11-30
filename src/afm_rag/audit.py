"""Read-only consistency and source coverage checks for an existing index."""

from collections import Counter
from pathlib import Path

from afm_rag.pipeline import _iter_source_manuals
from afm_rag.store import HybridStore, compute_sha256


def audit_index(db_path: Path, source: Path | None = None) -> dict[str, object]:
    """Verify a consistent SQLite snapshot and optionally compare every source manual."""
    with HybridStore(db_path, embedding_dims=None, read_only=True) as store:
        store.conn.execute("BEGIN")
        counts = {
            name: store.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for name, table in (
                ("manuals", "manuals"),
                ("chunks", "chunks"),
                ("vectors", "chunks_vec"),
                ("full_text", "chunks_fts"),
            )
        }
        problems: list[str] = []
        for table, key in (("chunks_vec", "chunk_rowid"), ("chunks_fts", "rowid")):
            for left, right in (
                ("SELECT rowid FROM chunks", f"SELECT {key} FROM {table}"),
                (f"SELECT {key} FROM {table}", "SELECT rowid FROM chunks"),
            ):
                if store.conn.execute(f"{left} EXCEPT {right} LIMIT 1").fetchone():
                    problems.append(f"{table} row identifiers differ from chunks")
                    break
        if store.conn.execute("PRAGMA foreign_key_check").fetchone():
            problems.append("foreign key violation")
        if store.conn.execute(
            "SELECT m.doc_id FROM manuals m LEFT JOIN chunks c ON m.doc_id=c.doc_id "
            "GROUP BY m.doc_id HAVING COUNT(c.rowid) != m.chunk_count LIMIT 1"
        ).fetchone():
            problems.append("manual chunk counts differ from stored chunks")
        indexed = {row["doc_id"]: dict(row) for row in store.conn.execute("SELECT * FROM manuals")}

    report: dict[str, object] = {
        "counts": counts,
        "consistent": not problems and counts["chunks"] > 0,
        "problems": problems,
        "source_complete": None,
    }
    if source is not None:
        seen: set[str] = set()
        missing: list[str] = []
        changed: list[str] = []
        duplicates: list[str] = []
        statuses: Counter[str] = Counter()
        for doc in _iter_source_manuals(source, active_first=False):
            if doc.doc_id in seen:
                duplicates.append(doc.doc_id)
            seen.add(doc.doc_id)
            statuses[doc.status] += 1
            row = indexed.get(doc.doc_id)
            if row is None:
                missing.append(doc.doc_id)
            elif row["content_sha256"] != compute_sha256(doc.text) or any(
                row[field] != getattr(doc, field)
                for field in ("title", "status", "branch", "designation", "edition_date")
            ):
                changed.append(doc.doc_id)
        extra = sorted(set(indexed) - seen)
        report.update(
            {
                "source_documents": len(seen),
                "source_statuses": dict(statuses),
                "missing_documents": missing,
                "changed_documents": changed,
                "duplicate_document_ids": duplicates,
                "extra_documents": extra,
                "source_complete": bool(seen) and not (missing or changed or duplicates or extra),
            }
        )
    return report
