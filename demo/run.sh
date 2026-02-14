#!/bin/bash

set -euo pipefail

# Define results directory
RESULTS_DIR="results"

echo "Running Federated Fine-Tuning..."
flwr run .

echo "Running Local Fine-Tuning..."
python src/fine-tune-local.py

echo "Training runs completed. Listing latest result folders..."
ls -t "$RESULTS_DIR" | head -n 5
