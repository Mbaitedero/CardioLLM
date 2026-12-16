#!/usr/bin/env bash
# Compare local LLM candidates for CardioLLM, one after another, on this laptop (no cloud model).
# Each model gets its own folder in results/llm_local/, with REPORT.md, summary.json and cases.csv.
#
# Usage (Git Bash, from the project root):   bash scripts/run_local_benchmarks.sh
# Quick test with 2 cases per model:          bash scripts/run_local_benchmarks.sh --limit 2
# Re-running continues where it stopped: answers already saved are reused.
# The same .env settings (RAG_TOP_K, RAG_MAX_CHUNKS_PER_DOC, HISTORY_MESSAGES...) apply to every
# model, so the comparison is fair.

set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8

PY=python
[ -x .venv/Scripts/python.exe ] && PY=.venv/Scripts/python.exe
[ -x .venv/bin/python ] && PY=.venv/bin/python

mkdir -p results/llm_local
LOG=results/llm_local/run.log

run() {
  local name=$1 model=$2
  shift 2
  if ! ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -qx -e "$model" -e "$model:latest"; then
    echo "=== $(date '+%F %T') skip $name: $model is not downloaded (ollama pull $model)" | tee -a "$LOG"
    return
  fi
  echo "=== $(date '+%F %T') start $name ($model)" | tee -a "$LOG"
  "$PY" scripts/compare_llms.py --only local --local-model "$model" --out "results/llm_local/$name" "$@" 2>&1 | tee -a "$LOG"
  ollama stop "$model" >/dev/null 2>&1   # free the memory before the next model
  echo "=== $(date '+%F %T') end $name" | tee -a "$LOG"
}

# Fastest first, so the first results arrive early. Models that are not downloaded are skipped.
# Qwen3.5 thinks by default; through Ollama's OpenAI endpoint the answer then comes back empty
# (the text goes to a separate "reasoning" field), so thinking is switched off. gpt-oss cannot
# switch it off, only lower it.
run qwen3.5-4b  qwen3.5:4b  --local-reasoning-effort none "$@"
run phi4-mini   phi4-mini   "$@"
run cardiollm   cardiollm   "$@"
run gpt-oss-20b gpt-oss:20b --local-reasoning-effort low --local-max-tokens 2000 "$@"

echo "=== $(date '+%F %T') all done" | tee -a "$LOG"
