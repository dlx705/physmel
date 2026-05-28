#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/experiment/main.json}"
OUT="${2:-runs}"

python -m physmel.operations fit --config "${CONFIG}" --out "${OUT}"
