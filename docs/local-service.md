# Local deployment

Run the Python service and Ollama natively on macOS. This retains native model
acceleration and keeps the existing SQLite index outside each code release.
The HTTP service listens only on `127.0.0.1:8742`; it is intended for local clients.
It does not provide remote authentication. This deployment does not implement
the separate Harbor/Flux platform release path.

## Install and connect

Use Python 3.13 and the dependencies in `uv.lock` (`uv sync --frozen` in a fresh
checkout). Keep the resulting virtual environment available while the service
is installed. The installer uses that interpreter; it does not download packages.
Ollama must run locally with `qwen3-embedding:0.6b` and `inkling-2-mini:latest` installed.

From a clean, committed checkout, with an existing index:

```bash
python3 tools/local_service.py install \
  --python /absolute/path/to/afm-rag/.venv/bin/python \
  --db /absolute/path/to/afm_rag.db
curl --fail http://127.0.0.1:8742/readyz
codex mcp add afm-rag --url http://127.0.0.1:8742/mcp
```

Restart Codex to load the updated MCP connection. Ask it to use `ask_manuals` for
a locally generated answer with sources, or `search_manuals` to inspect retrieved
excerpts directly. The stdio transport and all original CLI commands also remain
available. `ask_manuals` defaults to active manuals; search filters are explicit.

`local.afm-rag.service` starts at user login and restarts after crashes, with a
calendar trigger each minute when macOS defers automatic KeepAlive respawns. It serves
an immutable snapshot of the installed Git revision under
`~/Library/Application Support/afm-rag/releases/`. The database remains at the
explicit path supplied above. Reinstalling selects another committed revision;
if its readiness probe fails, the installer restores the previous LaunchAgent.
Ollama's own app must also be configured to start at login.

```bash
python3 tools/local_service.py status
launchctl kickstart -k "gui/$(id -u)/local.afm-rag.service"
python3 tools/local_service.py stop
```

`stop` unloads the job for this login. To uninstall, stop it and remove only
`~/Library/LaunchAgents/local.afm-rag.service.plist`. Keep the index and backups.
Logs are under `~/Library/Application Support/afm-rag/logs/`.

## Complete and verify the corpus

Back up a live index using SQLite's online backup API, not an ordinary copy of a
database with an active WAL. Run only one importer for a database at a time.
To install a resumable background import, add the source directory:

```bash
python3 tools/local_service.py install \
  --python /absolute/path/to/afm-rag/.venv/bin/python \
  --db /absolute/path/to/afm_rag.db \
  --import-source '/absolute/path/to/T.Rex Arms Field Manual Vault/MD'
cat "$HOME/Library/Application Support/afm-rag/import-status.json"
```

The separate `local.afm-rag.import` LaunchAgent prevents idle sleep during import,
skips unchanged manuals, retries unsuccessful runs on a calendar trigger each minute,
and resumes at user login.
Each manual commits atomically. Filename slug collisions receive a deterministic
suffix so punctuation variants with different content cannot overwrite each other.
The first sorted filename retains the existing identifier; ordinary IDs stay unchanged.
The report reaches `phase: complete` only after
all manuals have been processed and a full consistency/coverage audit succeeds.
That audit checks source hashes/metadata, manual chunk counts, foreign keys,
and identical chunk identifiers in vector and full-text indexes. A managed-import
lock prevents a second managed importer from running on the same index. Ordinary
CLI imports must still be coordinated manually.

After successful completion, timer wakeups retain the completion report without
repeating the import. That report records a point-in-time audit, not continuous
coverage monitoring. For a new import of changed source files at the same revision,
stop the import job, move `import-status.json` aside, and reinstall the job.
Select the import job with `--import-source` when using the installer's `stop` or
`status` actions. Installing a different revision also triggers a new import/audit.

```bash
uv run --frozen afm-rag audit --db /absolute/path/to/afm_rag.db \
  --source '/absolute/path/to/T.Rex Arms Field Manual Vault/MD'
```

The audit exits nonzero for inconsistency or incomplete source coverage. Ingest
also exits nonzero for failed manuals or a source with no matching manuals.
`/healthz` proves the process is responding and reports its revision. `/readyz`
checks that the index is nonempty, a sample chunk has vector/full-text rows, and
both configured models are installed in a responding Ollama service. Readiness
does not certify full ingestion, full index consistency, or answer quality.

## Verification

```bash
uv run --frozen pytest -q
uv run --frozen ruff check src tests tools
uv run --frozen ruff format --check src tests tools
uv run --frozen python tools/check_mutations.py
uv run --frozen python tools/smoke_service.py
uv run --frozen afm-rag eval --db /absolute/path/to/afm_rag.db \
  --cases eval/vault-smoke.json --top-k 5 --min-hit-rate 0.8 --min-mrr 0.6 --json
```

CI runs the complete automated suite and five selected mutations using isolated
copies and passing controls. The live demo reads the real service/index, searches,
reads the source section, generates an answer using Ollama, and checks citation
bounds. It emits JSON-line evidence and never writes to the index. Run it locally
after deployment; the corpus and model weights are not available in public CI.

`eval/vault-smoke.json` contains five explicit labels from the real vault, covering
navigation, leadership, and training. It is a small retrieval smoke benchmark,
not an exhaustive quality claim. Two navigation questions use a Sustainment
filter. Section matching is strict: a correct definition found in a different
section still counts as a miss. The original fixture benchmark remains the CLI
default; pass `--cases` for the downloaded vault.
