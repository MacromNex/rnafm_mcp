#!/usr/bin/env python3
"""
Simple test to verify MCP server tools are properly defined
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')

def test_server_import():
    """Test that the server can be imported and tools are defined"""
    print("Testing MCP server import and tool definitions...")

    try:
        from server import mcp
        print("✅ Server imported successfully")

        # Get available tools
        tools = []
        if hasattr(mcp, '_tools'):
            tools = list(mcp._tools.keys())
        elif hasattr(mcp, 'tools'):
            tools = list(mcp.tools.keys())
        else:
            # Try to inspect the FastMCP object
            for attr_name in dir(mcp):
                attr = getattr(mcp, attr_name)
                if hasattr(attr, '__dict__') and 'tools' in str(attr.__dict__):
                    tools = list(attr.__dict__.get('tools', {}).keys())
                    break

        if tools:
            print(f"✅ Found {len(tools)} tools:")
            for tool in sorted(tools):
                print(f"   - {tool}")
        else:
            print("⚠️  Could not find tools list, but server imported successfully")

        return True

    except Exception as e:
        print(f"❌ Failed to import server: {e}")
        return False

def test_job_manager():
    """Test job manager functionality"""
    print("\nTesting job manager...")

    try:
        from jobs.manager import job_manager
        print("✅ Job manager imported successfully")

        # Test list_jobs
        result = job_manager.list_jobs()
        if result.get("status") == "success":
            print(f"✅ Job manager working - found {result.get('total', 0)} jobs")
            return True
        else:
            print(f"❌ Job manager error: {result.get('error', 'Unknown error')}")
            return False

    except Exception as e:
        print(f"❌ Job manager test failed: {e}")
        return False

def test_scripts_import():
    """Test that scripts can be imported"""
    print("\nTesting script imports...")

    script_tests = [
        "rna_embeddings",
        "secondary_structure",
        "rna_classification"
    ]

    passed = 0
    for script_name in script_tests:
        try:
            sys.path.insert(0, 'scripts')
            module = __import__(script_name)
            main_func = getattr(module, f'run_{script_name}', None)
            if main_func:
                print(f"✅ {script_name}: imported with main function")
                passed += 1
            else:
                print(f"⚠️  {script_name}: imported but no main function found")
        except Exception as e:
            print(f"❌ {script_name}: import failed - {e}")

    return passed == len(script_tests)

def main():
    """Run all tests"""
    print("🧪 Testing RNA-FM MCP Server Components")
    print("=" * 60)

    tests_passed = 0
    total_tests = 3

    if test_server_import():
        tests_passed += 1

    if test_job_manager():
        tests_passed += 1

    if test_scripts_import():
        tests_passed += 1

    print("\n" + "=" * 60)
    print(f"Component tests passed: {tests_passed}/{total_tests}")

    if tests_passed == total_tests:
        print("✅ All component tests passed!")
        print("\nNext steps:")
        print("1. Test with fastmcp dev src/server.py")
        print("2. Test with MCP inspector: npx @anthropic/mcp-inspector src/server.py")
        print("3. Install in Claude Desktop config")
        return True
    else:
        print("❌ Some component tests failed!")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)