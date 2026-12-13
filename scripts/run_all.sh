#!/usr/bin/env bash
# Full pipeline, resumable (every step skips finished clips). Run from the repo root inside the venv.
# Heavy: set A is 1,200 clips (168 min audio), set B is 60 recordings (89 min); see README for runtimes.
set -euo pipefail
cd "$(dirname "$0")/.."
OPEN_MODELS="unprocessed rnnoise nsnet2 dtln gtcrn deepfilternet3"
export THREADS=1 RESUME=1
for s in A B; do for m in $OPEN_MODELS; do python scripts/run_models.py --set $s --model $m; done; done
if [ -n "${KRISP_API_KEY:-}" ]; then for s in A B; do python scripts/krisp_api.py --set $s --concurrency 2; done; else echo "skip Krisp (KRISP_API_KEY not set)"; fi
if [ -n "${ARCTAN_SDK_KEY:-}" ] && [ -x .venv-arctan/bin/python ]; then for s in A B; do .venv-arctan/bin/python scripts/arctan_api.py --set $s; done; else echo "skip Arctan (ARCTAN_SDK_KEY or .venv-arctan missing)"; fi
if [ -d data/krisp_bench/krisp_vi25_default ]; then python scripts/run_models.py --set B --model krisp_vi25_default_published; fi
for s in A B; do python scripts/transcribe.py --set $s --threads "${WHISPER_THREADS:-4}"; done
python scripts/score2.py features A A60 B60 B20 B6
python scripts/latency.py
python scripts/timing_clean.py
python charts/charts.py
