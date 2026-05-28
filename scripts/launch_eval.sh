#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/experiment/main.json}"
CKPT="${2:?path to a checkpoint produced by launch_train.sh}"

python -m physmel.operations evaluate --config "${CONFIG}" --ckpt "${CKPT}"
