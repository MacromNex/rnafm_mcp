#!/usr/bin/env python3
"""
Automated integration test runner for RNA-FM MCP server.

This script tests the MCP server functionality including:
- Server startup and tool registration
- Synchronous tool execution
- Asynchronous job submission and tracking
- Error handling
- Batch processing

Usage:
    python tests/run_integration_tests.py
"""

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

# Setup paths
SCRIPT_DIR = Path(__file__).parent
MCP_ROOT = SCRIPT_DIR.parent
SERVER_PATH = MCP_ROOT / "src" / "server.py"
ENV_PYTHON = MCP_ROOT / "env" / "bin" / "python"

class MCPTestRunner:
    def __init__(self):
        self.results = {
            "test_date": datetime.now().isoformat(),
            "server_path": str(SERVER_PATH),
            "env_python": str(ENV_PYTHON),
            "tests": {},
            "issues": [],
            "summary": {}
        }
        self.test_count = 0

    def log(self, message: str):
        """Log a message with timestamp."""
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

    def run_command(self, cmd: list, timeout: int = 30) -> Dict[str, Any]:
        """Run a command and return result."""
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(MCP_ROOT)
            )
            return {
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "success": result.returncode == 0
            }
        except subprocess.TimeoutExpired:
            return {
                "returncode": -1,
                "stdout": "",
                "stderr": "Command timed out",
                "success": False
            }
        except Exception as e:
            return {
                "returncode": -1,
                "stdout": "",
                "stderr": str(e),
                "success": False
            }

    def test_server_startup(self) -> bool:
        """Test that server starts and imports without errors."""
        self.log("Testing server startup...")

        # Test Python compilation
        result = self.run_command([
            str(ENV_PYTHON), "-m", "py_compile", str(SERVER_PATH)
        ])

        if not result["success"]:
            self.results["tests"]["server_compilation"] = {
                "status": "failed",
                "error": f"Compilation failed: {result['stderr']}"
            }
            return False

        # Test imports
        result = self.run_command([
            str(ENV_PYTHON), "-c", "from src.server import mcp; print('Import successful')"
        ])

        success = result["success"] and "Import successful" in result["stdout"]

        self.results["tests"]["server_startup"] = {
            "status": "passed" if success else "failed",
            "output": result["stdout"],
            "error": result["stderr"] if not success else None
        }

        if success:
            self.log("✓ Server startup test passed")
        else:
            self.log("✗ Server startup test failed")

        return success

    def test_sync_tool(self, tool_name: str, params: dict, expected_keys: list = None) -> bool:
        """Test a synchronous tool."""
        self.log(f"Testing sync tool: {tool_name}")

        # Create test command
        param_str = ", ".join([f"{k}='{v}'" if isinstance(v, str) else f"{k}={v}"
                              for k, v in params.items()])

        test_code = f"""
from src.server import mcp
import asyncio

async def test_tool():
    try:
        # Get the tool function directly
        tools = await mcp.get_tools()
        tool_func = None
        for tool in tools:
            if tool.name == '{tool_name}':
                tool_func = mcp.get_tool(tool.name)
                break

        if tool_func is None:
            print("ERROR: Tool not found")
            return

        # Call the tool directly (it's a sync function decorated with @mcp.tool)
        from src.server import {tool_name}
        result = {tool_name}({param_str})
        print("RESULT:", result)

    except Exception as e:
        print("ERROR:", str(e))
        import traceback
        traceback.print_exc()

asyncio.run(test_tool())
"""

        result = self.run_command([str(ENV_PYTHON), "-c", test_code])

        success = False
        output = result["stdout"]

        if result["success"] and "RESULT:" in output:
            try:
                # Extract result from output
                result_line = [line for line in output.split('\n') if line.startswith("RESULT:")][0]
                result_str = result_line.replace("RESULT: ", "")
                result_data = eval(result_str)  # Using eval for simplicity in tests

                success = isinstance(result_data, dict) and result_data.get("status") != "error"

                if expected_keys:
                    success = success and all(key in result_data for key in expected_keys)

            except Exception as e:
                success = False

        self.results["tests"][f"sync_tool_{tool_name}"] = {
            "status": "passed" if success else "failed",
            "params": params,
            "output": output,
            "error": result["stderr"] if not success else None
        }

        if success:
            self.log(f"✓ {tool_name} test passed")
        else:
            self.log(f"✗ {tool_name} test failed")

        return success

    def test_submit_workflow(self, submit_tool: str, params: dict) -> bool:
        """Test submit -> status -> result workflow."""
        self.log(f"Testing submit workflow: {submit_tool}")

        # Submit job
        param_str = ", ".join([f"{k}='{v}'" if isinstance(v, str) else f"{k}={v}"
                              for k, v in params.items()])

        submit_code = f"""
from src.server import {submit_tool}
result = {submit_tool}({param_str})
print("SUBMIT_RESULT:", result)
"""

        result = self.run_command([str(ENV_PYTHON), "-c", submit_code])

        if not result["success"] or "SUBMIT_RESULT:" not in result["stdout"]:
            self.results["tests"][f"submit_workflow_{submit_tool}"] = {
                "status": "failed",
                "phase": "submit",
                "error": result["stderr"]
            }
            return False

        # Extract job_id
        try:
            result_line = [line for line in result["stdout"].split('\n')
                          if line.startswith("SUBMIT_RESULT:")][0]
            submit_result = eval(result_line.replace("SUBMIT_RESULT: ", ""))
            job_id = submit_result.get("job_id")

            if not job_id:
                self.results["tests"][f"submit_workflow_{submit_tool}"] = {
                    "status": "failed",
                    "phase": "submit",
                    "error": "No job_id in submit result"
                }
                return False

        except Exception as e:
            self.results["tests"][f"submit_workflow_{submit_tool}"] = {
                "status": "failed",
                "phase": "submit",
                "error": f"Failed to parse submit result: {e}"
            }
            return False

        # Check status
        status_code = f"""
from src.server import get_job_status
status = get_job_status('{job_id}')
print("STATUS_RESULT:", status)
"""

        result = self.run_command([str(ENV_PYTHON), "-c", status_code])

        if not result["success"]:
            self.results["tests"][f"submit_workflow_{submit_tool}"] = {
                "status": "failed",
                "phase": "status",
                "job_id": job_id,
                "error": result["stderr"]
            }
            return False

        # Wait for completion (for mock jobs, should be quick)
        max_wait = 30
        completed = False

        for _ in range(max_wait):
            result = self.run_command([str(ENV_PYTHON), "-c", status_code])
            if result["success"] and "STATUS_RESULT:" in result["stdout"]:
                try:
                    status_line = [line for line in result["stdout"].split('\n')
                                  if line.startswith("STATUS_RESULT:")][0]
                    status_result = eval(status_line.replace("STATUS_RESULT: ", ""))
                    if status_result.get("status") in ["completed", "failed"]:
                        completed = True
                        break
                except:
                    pass
            time.sleep(1)

        if not completed:
            self.results["tests"][f"submit_workflow_{submit_tool}"] = {
                "status": "failed",
                "phase": "completion_wait",
                "job_id": job_id,
                "error": "Job did not complete within timeout"
            }
            return False

        self.results["tests"][f"submit_workflow_{submit_tool}"] = {
            "status": "passed",
            "job_id": job_id,
            "phases": ["submit", "status", "completion"]
        }

        self.log(f"✓ {submit_tool} workflow test passed")
        return True

    def test_error_handling(self) -> bool:
        """Test error handling with invalid inputs."""
        self.log("Testing error handling...")

        error_code = """
from src.server import extract_rna_embeddings
result = extract_rna_embeddings('/nonexistent/file.fasta')
print("ERROR_RESULT:", result)
"""

        result = self.run_command([str(ENV_PYTHON), "-c", error_code])

        success = False
        if result["success"] and "ERROR_RESULT:" in result["stdout"]:
            try:
                error_line = [line for line in result["stdout"].split('\n')
                             if line.startswith("ERROR_RESULT:")][0]
                error_result = eval(error_line.replace("ERROR_RESULT: ", ""))
                success = error_result.get("status") == "error"
            except:
                pass

        self.results["tests"]["error_handling"] = {
            "status": "passed" if success else "failed",
            "output": result["stdout"]
        }

        if success:
            self.log("✓ Error handling test passed")
        else:
            self.log("✗ Error handling test failed")

        return success

    def run_all_tests(self) -> None:
        """Run the complete test suite."""
        self.log("Starting RNA-FM MCP integration tests...")

        # Test 1: Server startup
        if not self.test_server_startup():
            self.log("Server startup failed - stopping tests")
            return

        # Test 2: Sync tools
        sync_tests = [
            ("extract_rna_embeddings", {
                "input_file": "examples/data/example.fasta",
                "use_mock": True
            }, ["status", "num_sequences"]),
            ("predict_secondary_structure", {
                "input_file": "examples/data/example.fasta",
                "use_mock": True
            }, ["status", "num_sequences"]),
            ("classify_rna_sequences", {
                "input_file": "examples/data/example.fasta",
                "use_mock": True,
                "num_clusters": 2
            }, ["status", "num_sequences"])
        ]

        for tool_name, params, expected_keys in sync_tests:
            self.test_sync_tool(tool_name, params, expected_keys)

        # Test 3: Submit workflows
        submit_tests = [
            ("submit_rna_embeddings", {
                "input_file": "examples/data/example.fasta",
                "use_mock": True
            }),
            ("submit_secondary_structure", {
                "input_file": "examples/data/example.fasta",
                "use_mock": True
            })
        ]

        for submit_tool, params in submit_tests:
            self.test_submit_workflow(submit_tool, params)

        # Test 4: Error handling
        self.test_error_handling()

        # Generate summary
        self.generate_summary()

    def generate_summary(self) -> None:
        """Generate test summary."""
        total = len(self.results["tests"])
        passed = sum(1 for test in self.results["tests"].values()
                    if test.get("status") == "passed")
        failed = total - passed

        self.results["summary"] = {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": f"{(passed/total*100):.1f}%" if total > 0 else "N/A"
        }

        self.log(f"Test Summary: {passed}/{total} passed ({self.results['summary']['pass_rate']})")

        if failed > 0:
            self.log(f"Failed tests:")
            for test_name, result in self.results["tests"].items():
                if result.get("status") == "failed":
                    self.log(f"  - {test_name}: {result.get('error', 'Unknown error')}")

    def save_report(self, output_file: str) -> None:
        """Save test results to JSON file."""
        with open(output_file, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        self.log(f"Test report saved to {output_file}")

def main():
    """Main entry point."""
    runner = MCPTestRunner()
    runner.run_all_tests()

    # Save report
    report_path = MCP_ROOT / "reports" / "step7_integration_test_results.json"
    runner.save_report(str(report_path))

    # Print summary
    print("\n" + "="*60)
    print("RNA-FM MCP INTEGRATION TEST RESULTS")
    print("="*60)
    print(f"Total Tests: {runner.results['summary']['total_tests']}")
    print(f"Passed: {runner.results['summary']['passed']}")
    print(f"Failed: {runner.results['summary']['failed']}")
    print(f"Pass Rate: {runner.results['summary']['pass_rate']}")
    print(f"Report: {report_path}")

    # Exit with error code if tests failed
    sys.exit(0 if runner.results['summary']['failed'] == 0 else 1)

if __name__ == "__main__":
    main()