"""Install or inspect the loopback AFM RAG service using macOS user LaunchAgents."""

import argparse
import io
import json
import os
import plistlib
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = Path.home() / "Library/Application Support/afm-rag"
AGENTS = Path.home() / "Library/LaunchAgents"
SERVICE = "local.afm-rag.service"
IMPORT = "local.afm-rag.import"


def run(*args, check=True):
    return subprocess.run(args, check=check, text=True, capture_output=True)


def bootstrap(domain: str, path: Path) -> None:
    """Allow launchd to finish asynchronous bootout before replacing the same label."""
    deadline = time.monotonic() + 10
    while True:
        result = run("launchctl", "bootstrap", domain, str(path), check=False)
        if result.returncode == 0:
            return
        if result.returncode != 5 or time.monotonic() >= deadline:
            raise RuntimeError(f"Could not load {path.name}: {result.stderr.strip()}")
        time.sleep(0.25)


def install(args) -> int:
    if sys.platform != "darwin":
        raise ValueError("This installer uses macOS LaunchAgents.")
    python = args.python.absolute()
    db = args.db.resolve()
    if not db.is_file():
        raise ValueError(f"Existing index is required: {db}")
    run(str(python), "-c", "import mcp, sqlite_vec, numpy, httpx; import starlette")
    run("git", "-C", str(ROOT), "diff", "--exit-code", "HEAD")
    revision = run("git", "-C", str(ROOT), "rev-parse", "HEAD").stdout.strip()
    release = STATE / "releases" / revision
    if not release.exists():
        archive = subprocess.check_output(["git", "-C", str(ROOT), "archive", "HEAD"])
        release.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=release.parent) as directory:
            staging = Path(directory) / "release"
            staging.mkdir()
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(staging, filter="data")
            staging.rename(release)
    logs = STATE / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    AGENTS.mkdir(parents=True, exist_ok=True)
    env = {
        "PYTHONPATH": str(release / "src"),
        "PYTHONUNBUFFERED": "1",
        "AFM_RAG_DB": str(db),
        "AFM_RAG_OLLAMA_URL": args.ollama_url,
        "AFM_RAG_REVISION": revision,
    }
    label = IMPORT if args.import_source else SERVICE
    if args.import_source:
        if not args.import_source.is_dir():
            raise ValueError("Import source directory does not exist.")
        arguments = [
            "/usr/bin/caffeinate",
            "-i",
            str(python),
            str(release / "tools/complete_import.py"),
            "--source",
            str(args.import_source.resolve()),
            "--db",
            str(db),
            "--report",
            str(STATE / "import-status.json"),
        ]
    else:
        arguments = [
            str(python),
            "-m",
            "afm_rag.mcp_server",
            "--transport",
            "streamable-http",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
        ]
    configuration = {
        "Label": label,
        "ProgramArguments": arguments,
        "WorkingDirectory": str(release),
        "EnvironmentVariables": env,
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False} if args.import_source else True,
        "ThrottleInterval": 60 if args.import_source else 10,
        # Timer demand also starts jobs when macOS defers KeepAlive respawns.
        "StartInterval": 60 if args.import_source else 30,
        "StandardOutPath": str(logs / f"{label}.out.log"),
        "StandardErrorPath": str(logs / f"{label}.err.log"),
    }
    path = AGENTS / f"{label}.plist"
    previous = path.read_bytes() if path.exists() else None
    domain = f"gui/{os.getuid()}"
    run("launchctl", "bootout", f"{domain}/{label}", check=False)
    path.write_bytes(plistlib.dumps(configuration))
    try:
        bootstrap(domain, path)
        run("launchctl", "kickstart", f"{domain}/{label}")
        if not args.import_source:
            deadline = time.monotonic() + 30
            while True:
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{args.port}/readyz", timeout=3
                    ) as r:
                        if json.loads(r.read()).get("status") != "ready":
                            raise RuntimeError("Readiness probe returned an unexpected response.")
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Service did not become ready; inspect service logs.")
                    time.sleep(0.25)
    except Exception:
        run("launchctl", "bootout", f"{domain}/{label}", check=False)
        if previous:
            path.write_bytes(previous)
            bootstrap(domain, path)
            run("launchctl", "kickstart", f"{domain}/{label}")
        else:
            path.unlink(missing_ok=True)
        raise
    status = {"label": label, "revision": revision, "release": str(release), "db": str(db)}
    (STATE / f"{label}.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "status", "stop"))
    parser.add_argument("--python", type=Path)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--port", type=int, default=8741)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--import-source", type=Path)
    args = parser.parse_args()
    label = IMPORT if args.import_source else SERVICE
    if args.action == "install":
        if not args.python or not args.db:
            parser.error("install requires --python and --db")
        return install(args)
    if args.action == "status":
        result = run("launchctl", "print", f"gui/{os.getuid()}/{label}", check=False)
        print(result.stdout or result.stderr)
        report = STATE / "import-status.json"
        if report.exists():
            print(report.read_text())
        return result.returncode
    return run("launchctl", "bootout", f"gui/{os.getuid()}/{label}", check=False).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
