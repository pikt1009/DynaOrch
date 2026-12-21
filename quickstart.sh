#!/bin/bash
# Quick Start Script for WMSched-LLM

set -e

echo "======================================"
echo "WMSched-LLM Quick Start"
echo "======================================"
echo ""

# Check Python version
echo "[1/5] Checking Python version..."
python --version
echo ""

# Install package
echo "[2/5] Installing WMSched-LLM..."
pip install -e . -q
echo "✓ Package installed"
echo ""

# Download datasets
echo "[3/5] Downloading datasets (this may take a few minutes)..."
python -m wmsched_llm.data.download --datasets gsm8k mbpp xstest burstgpt --root data/raw
echo ""

# Preprocess data
echo "[4/5] Preprocessing datasets..."
python -m wmsched_llm.data.preprocess --raw-root data/raw --out-root data/processed --seed 2026 --write-sha256
echo ""

# Run tests
echo "[5/5] Running tests..."
pip install pytest -q
pytest tests/test_schemas.py -v
echo ""

echo "======================================"
echo "✓ Quick start completed!"
echo "======================================"
echo ""
echo "Next steps:"
echo "  1. Download models: python -m wmsched_llm.models.download --config configs/model_pool.yaml --out models"
echo "  2. Read README.md for full documentation"
echo "  3. Read IMPLEMENTATION_REPORT.md for development roadmap"
echo ""
