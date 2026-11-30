"""Run selected invariant mutations in disposable copies; never mutate the working tree."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    (
        "colliding document identifiers",
        "src/afm_rag/loader.py",
        "        if base in used:",
        "        if False:",
        "tests/test_loader.py::test_colliding_filenames_keep_both_documents_and_stable_filtered_ids",
    ),
    (
        "read-only connection",
        "src/afm_rag/store.py",
        "        self.db_path = str(db_path)",
        "        read_only = False\n        self.db_path = str(db_path)",
        "tests/test_operations.py::test_read_commands_do_not_modify_the_index",
    ),
    (
        "audit vector consistency",
        "src/afm_rag/audit.py",
        '"consistent": not problems and counts["chunks"] > 0,',
        '"consistent": counts["chunks"] > 0,',
        "tests/test_operations.py::test_audit_detects_missing_source_and_vector_rows",
    ),
    (
        "bounded manual listing",
        "src/afm_rag/mcp_server.py",
        "        if not 1 <= limit <= 1000:",
        "        if False:",
        "tests/test_service.py::test_mcp_rejects_unbounded_result_requests",
    ),
    (
        "empty import fails",
        "src/afm_rag/pipeline.py",
        "    if not (manuals_indexed or manuals_skipped or manuals_failed):",
        "    if False:",
        "tests/test_operations.py::test_ingest_rejects_source_without_manuals",
    ),
)


def run_test(directory: Path, test: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(directory / "src")}
    report = directory / "result.xml"
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", test, "-q", f"--junitxml={report}"],
            check=False,
            cwd=directory,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
    except subprocess.TimeoutExpired:
        return "timed-out"
    if not report.exists():
        print(result.stdout + result.stderr)
        return "invalid"
    suites = ET.parse(report).getroot().findall("testsuite")
    errors = sum(int(s.get("errors", "0")) for s in suites)
    failures = sum(int(s.get("failures", "0")) for s in suites)
    tests = sum(int(s.get("tests", "0")) for s in suites)
    if result.returncode == 0 and tests > 0:
        return "passed"
    if result.returncode == 1 and failures > 0 and not errors:
        return "failed"
    print(result.stdout + result.stderr)
    return "invalid"


def main() -> int:
    success = True
    for name, filename, old, new, test in CASES:
        with tempfile.TemporaryDirectory(prefix="afm-mutation-") as temp:
            directory = Path(temp)
            for tree in ("src", "tests", "tools"):
                shutil.copytree(
                    ROOT / tree, directory / tree, ignore=shutil.ignore_patterns("__pycache__")
                )
            shutil.copy2(ROOT / "pyproject.toml", directory)
            control = run_test(directory, test)
            path = directory / filename
            source = path.read_text()
            if control != "passed" or source.count(old) != 1:
                status = "invalid"
            else:
                path.write_text(source.replace(old, new, 1))
                # Python bytecode timestamps can coincide for equally sized mutations.
                for cache in directory.rglob("__pycache__"):
                    shutil.rmtree(cache)
                outcome = run_test(directory, test)
                status = {"failed": "killed", "passed": "survived"}.get(outcome, outcome)
            print(json.dumps({"mutation": name, "control": control, "status": status}), flush=True)
            success = success and status == "killed"
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
