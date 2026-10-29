#!/usr/bin/env python3
"""Run RNA-FM MCP integration tests through a real FastMCP client."""

import asyncio
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fastmcp import Client

from server import mcp


class IntegrationRunner:
    def __init__(self):
        self.results = {
            "test_date": datetime.now().isoformat(),
            "server": "RNA-FM",
            "tests": {},
            "summary": {},
        }

    def record(self, name, passed, detail=None):
        self.results["tests"][name] = {
            "status": "passed" if passed else "failed",
            "detail": detail,
        }
        print(f"{'PASS' if passed else 'FAIL'} {name}")

    async def call(self, client, name, arguments):
        result = await client.call_tool(name, arguments)
        return result.data

    async def wait_for_job(self, client, job_id):
        status = None
        for _ in range(100):
            if job_id:
                status = await self.call(
                    client, "get_job_status", {"job_id": job_id}
                )
                if status.get("status") in ("completed", "failed", "cancelled"):
                    break
            await asyncio.sleep(0.05)
        return status

    async def run(self):
        tmp_root = ROOT / "tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
            output_root = Path(tmp)
            fasta = str(ROOT / "examples/data/example.fasta")
            async with Client(mcp) as client:
                tools = await client.list_tools()
                names = sorted(tool.name for tool in tools)
                self.record(
                    "tool_discovery",
                    len(names) == 12,
                    {"count": len(names), "tools": names},
                )

                sync_calls = [
                    (
                        "extract_rna_embeddings",
                        {"input_file": fasta, "use_mock": True},
                        ("status", "num_sequences", "processing_time"),
                    ),
                    (
                        "predict_secondary_structure",
                        {"input_file": fasta, "use_mock": True},
                        ("status", "num_sequences", "total_base_pairs"),
                    ),
                    (
                        "classify_rna_sequences",
                        {
                            "input_file": fasta,
                            "use_mock": True,
                            "num_clusters": 2,
                        },
                        ("status", "num_sequences", "cluster_sizes"),
                    ),
                ]
                for name, arguments, keys in sync_calls:
                    data = await self.call(client, name, arguments)
                    self.record(
                        f"sync_{name}",
                        data.get("status") == "success"
                        and all(key in data for key in keys),
                        data,
                    )

                missing = await self.call(
                    client,
                    "extract_rna_embeddings",
                    {"input_file": str(output_root / "missing.fasta")},
                )
                self.record(
                    "error_missing_input",
                    missing.get("status") == "error",
                    missing,
                )

                invalid_output = await self.call(
                    client,
                    "submit_rna_embeddings",
                    {
                        "input_file": fasta,
                        "output_dir": "/etc",
                        "use_mock": True,
                    },
                )
                self.record(
                    "error_invalid_output",
                    invalid_output.get("status") == "error",
                    invalid_output,
                )

                submit = await self.call(
                    client,
                    "submit_rna_embeddings",
                    {
                        "input_file": fasta,
                        "output_dir": str(output_root / "async"),
                        "use_mock": True,
                    },
                )
                status = await self.wait_for_job(client, submit.get("job_id"))
                async_dir = output_root / "async"
                artifacts = sorted(
                    path.name for path in async_dir.iterdir()
                ) if async_dir.exists() else []
                self.record(
                    "async_embeddings",
                    bool(
                        status
                        and status.get("status") == "completed"
                        and artifacts
                    ),
                    {"submit": submit, "status": status, "artifacts": artifacts},
                )

                batch = await self.call(
                    client,
                    "submit_batch_rna_analysis",
                    {
                        "input_files": [fasta],
                        "analysis_type": "embeddings",
                        "output_dir": str(output_root / "batch"),
                        "use_mock": True,
                    },
                )
                batch_status = await self.wait_for_job(
                    client, batch.get("job_id")
                )
                batch_dir = output_root / "batch"
                batch_files = sorted(
                    path.name for path in batch_dir.iterdir()
                ) if batch_dir.exists() else []
                self.record(
                    "batch_embeddings",
                    bool(
                        batch_status
                        and batch_status.get("status") == "completed"
                        and "batch_summary.json" in batch_files
                    ),
                    {
                        "submit": batch,
                        "status": batch_status,
                        "artifacts": batch_files,
                    },
                )

        total = len(self.results["tests"])
        passed = sum(
            test["status"] == "passed"
            for test in self.results["tests"].values()
        )
        self.results["summary"] = {
            "total": total,
            "passed": passed,
            "failed": total - passed,
        }
        report = tmp_root / "step7_integration_test_results.json"
        report.write_text(json.dumps(self.results, indent=2, default=str))
        print(f"\nIntegration result: {passed}/{total} passed")
        print(f"Report: {report}")
        return total == passed


def main():
    runner = IntegrationRunner()
    started = time.monotonic()
    passed = asyncio.run(runner.run())
    print(f"Elapsed: {time.monotonic() - started:.2f}s")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
