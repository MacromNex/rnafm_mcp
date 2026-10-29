#!/usr/bin/env python3
"""Exercise the three synchronous RNA-FM tools through FastMCP."""

import asyncio
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fastmcp import Client

from server import mcp


async def run():
    fasta = str(ROOT / "examples/data/example.fasta")
    calls = [
        ("extract_rna_embeddings", {"input_file": fasta, "use_mock": True}),
        ("predict_secondary_structure", {"input_file": fasta, "use_mock": True}),
        (
            "classify_rna_sequences",
            {"input_file": fasta, "use_mock": True, "num_clusters": 2},
        ),
    ]
    failures = 0
    async with Client(mcp) as client:
        tools = await client.list_tools()
        if len(tools) != 12:
            print(f"FAIL tool count: {len(tools)}")
            failures += 1
        else:
            print("PASS tool discovery: 12 tools")

        for name, arguments in calls:
            result = await client.call_tool(name, arguments)
            data = result.data
            passed = data.get("status") == "success" and data.get(
                "processing_time", 0
            ) > 0
            print(f"{'PASS' if passed else 'FAIL'} {name}")
            if not passed:
                failures += 1

    print(f"Sync result: {3 - failures}/3 passed")
    return failures == 0


if __name__ == "__main__":
    sys.exit(0 if asyncio.run(run()) else 1)
