"""Exercise the deployed local service and native models without writing to its index."""

import argparse
import asyncio
import json
import re
import time
from urllib.parse import urlparse

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def exercise(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("This demo only accepts a local HTTP service.")
    started = time.monotonic()

    def record(phase: str, **values) -> None:
        print(
            json.dumps({"phase": phase, "seconds": round(time.monotonic() - started, 2), **values}),
            flush=True,
        )

    async with httpx.AsyncClient(timeout=10) as client:
        for probe in ("healthz", "readyz"):
            response = await client.get(f"{parsed.scheme}://{parsed.netloc}/{probe}")
            response.raise_for_status()
            record(probe, response=response.json())
    async with (
        streamable_http_client(url) as streams,
        ClientSession(streams[0], streams[1], read_timeout_seconds=240) as session,
    ):
        await session.initialize()
        listed = await session.list_tools()
        names = sorted(tool.name for tool in listed.tools)
        assert "ask_manuals" in names and "search_manuals" in names
        record("tools", names=names)

        async def call(name: str, arguments: dict) -> dict:
            response = await session.call_tool(name, arguments)
            assert not response.is_error, response
            assert response.structured_content is not None, response
            return response.structured_content

        stats = await call("index_stats", {})
        assert stats["exists"] and stats["manual_count"] > 0 and stats["chunk_count"] > 0
        record("index", data=stats)
        question = "What ground area does an eight-digit grid coordinate locate?"
        arguments = {"top_k": 3, "status": "active", "subcategory": "Sustainment"}
        results = await call("search_manuals", {"query": question, **arguments})
        hit = results["results"][0]
        assert "tc-21-305-20-2016-01" in hit["doc_id"], hit
        assert "10" in hit["text"] and hit["status"] == "active", hit
        record("retrieval", document=hit["doc_id"], section=hit["section_path"])
        section = await call(
            "read_manual_section",
            {
                "doc_id": hit["doc_id"],
                "section_query": "USING THE MILITARY GRID REFERENCE SYSTEM",
                "max_chunks": 12,
            },
        )
        assert section["count"] > 0
        record("read-section", chunks=section["count"])
        answer = await call("ask_manuals", {"question": question, **arguments})
        assert re.search(r"\b(?:10|ten)\b", answer["answer"], re.IGNORECASE), answer
        citations = [int(number) for number in re.findall(r"\[(\d+)\]", answer["answer"])]
        assert citations and all(1 <= number <= len(answer["sources"]) for number in citations)
        assert all(source["status"] == "active" for source in answer["sources"])
        record(
            "grounded-answer",
            answer=answer["answer"],
            model=answer["model"],
            sources=[source["doc_id"] for source in answer["sources"]],
        )
        rejected = await session.call_tool("list_manuals", {"limit": 1001})
        assert rejected.is_error
        record("invalid-request", rejected=True)
    record("complete", passed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8741/mcp")
    asyncio.run(exercise(parser.parse_args().url))
