#!/usr/bin/env bash
set -euo pipefail
SAF_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$SAF_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec python -m saf.training.launch --model dinov3_m2f "$@"
