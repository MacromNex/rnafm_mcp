#!/bin/bash
# Quick setup script for RNA-FM MCP
# RNA sequence analysis tools powered by RNA Foundation Models

set -e
cd "$(dirname "$0")"

echo "Setting up RNA-FM MCP..."

# Create conda/mamba environment with Python 3.10
(command -v mamba >/dev/null 2>&1 && mamba create -p ./env python=3.10 -y) || \
(command -v conda >/dev/null 2>&1 && conda create -p ./env python=3.10 -y) || \
(echo "Warning: Neither mamba nor conda found, creating venv instead" && python3 -m venv ./env)

# Install Python dependencies with a tested MCP runtime pin.
./env/bin/pip install fastmcp==2.14.1 loguru pandas numpy tqdm

echo "Setup complete for RNA-FM MCP!"
echo "To activate: conda activate ./env"
