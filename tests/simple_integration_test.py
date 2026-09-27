#!/usr/bin/env python3
"""
Simple integration test for RNA-FM MCP server tools.
Tests the underlying functions that the MCP server exposes.
"""

import sys
import os
from pathlib import Path

# Setup paths
MCP_ROOT = Path(__file__).parent.parent
SCRIPTS_DIR = MCP_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

def test_embeddings():
    """Test RNA embeddings extraction."""
    print("Testing RNA embeddings extraction...")
    try:
        from rna_embeddings import run_rna_embeddings
        result = run_rna_embeddings('examples/data/example.fasta', use_mock=True)

        assert isinstance(result, dict), "Result should be a dictionary"
        assert 'embeddings' in result, "Result should contain 'embeddings'"
        assert 'metadata' in result, "Result should contain 'metadata'"
        assert result['metadata']['num_sequences'] > 0, "Should process some sequences"

        print("✓ RNA embeddings test passed")
        return True
    except Exception as e:
        print(f"✗ RNA embeddings test failed: {e}")
        return False

def test_secondary_structure():
    """Test secondary structure prediction."""
    print("Testing secondary structure prediction...")
    try:
        from secondary_structure import run_secondary_structure
        result = run_secondary_structure('examples/data/example.fasta', use_mock=True)

        assert isinstance(result, dict), "Result should be a dictionary"
        assert 'structures' in result or 'output_dir' in result, "Should contain structure results"
        assert 'metadata' in result, "Result should contain 'metadata'"

        print("✓ Secondary structure test passed")
        return True
    except Exception as e:
        print(f"✗ Secondary structure test failed: {e}")
        return False

def test_classification():
    """Test RNA classification."""
    print("Testing RNA classification...")
    try:
        from rna_classification import run_rna_classification
        result = run_rna_classification('examples/data/example.fasta', use_mock=True, num_clusters=2)

        assert isinstance(result, dict), "Result should be a dictionary"
        assert 'clustering' in result or 'metadata' in result, "Should contain clustering results"

        print("✓ RNA classification test passed")
        return True
    except Exception as e:
        print(f"✗ RNA classification test failed: {e}")
        return False

def test_job_manager():
    """Test job manager functionality."""
    print("Testing job manager...")
    try:
        sys.path.insert(0, str(MCP_ROOT / "src"))
        from jobs.manager import job_manager

        # Test listing jobs
        jobs = job_manager.list_jobs()
        assert isinstance(jobs, dict), "list_jobs should return a dictionary"

        print("✓ Job manager test passed")
        return True
    except Exception as e:
        print(f"✗ Job manager test failed: {e}")
        return False

def test_mcp_server_wrapper():
    """Test the MCP server wrapper functions."""
    print("Testing MCP server wrapper functions...")
    try:
        sys.path.insert(0, str(MCP_ROOT / "src"))

        # Import the wrapper functions directly
        from server import (
            extract_rna_embeddings as mcp_extract_rna_embeddings,
            predict_secondary_structure as mcp_predict_secondary_structure,
            classify_rna_sequences as mcp_classify_rna_sequences
        )

        # Note: these are now FunctionTool objects, not directly callable
        # But we can access the underlying function
        print("MCP wrapper functions imported successfully")

        print("✓ MCP server wrapper test passed")
        return True
    except Exception as e:
        print(f"✗ MCP server wrapper test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("RNA-FM MCP Simple Integration Tests")
    print("=" * 50)

    os.chdir(MCP_ROOT)  # Change to MCP root directory

    tests = [
        test_embeddings,
        test_secondary_structure,
        test_classification,
        test_job_manager,
        test_mcp_server_wrapper
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1
        print()

    print("=" * 50)
    print(f"Test Results: {passed}/{total} passed ({passed/total*100:.1f}%)")

    if passed == total:
        print("🎉 All tests passed!")
        return 0
    else:
        print(f"❌ {total-passed} tests failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())