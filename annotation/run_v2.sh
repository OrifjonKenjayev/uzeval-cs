#!/usr/bin/env bash
# UzEval-CS v2: one GPU session.
#  1) 3 models rewrite every sentence (improved prompt)      -> outputs2/rewrite_*.jsonl
#  2) Gemma judges the best rewrite, writes questions         -> judge.jsonl, questions.jsonl
#  3) leaderboard: many models answer each question on mixed / clean_uz / clean_ru text -> answers_*.jsonl
# Resumable: re-run the same command and finished work is skipped.
# Usage (from ~/uzeval2):  nohup bash run_v2.sh > run_v2.log 2>&1 &

cd "$(dirname "$0")"
source ~/vllm-env/bin/activate
mkdir -p outputs2 logs
SERVE_ARGS="--port 8000 --max-model-len 4096 --gpu-memory-utilization 0.90 --enforce-eager"
PID=""

start() {   # start <model> <tag> [extra vllm args...]
  local M="$1" T="$2"; shift 2
  echo "== $(date +%T) starting $M"
  vllm serve "$M" $SERVE_ARGS "$@" > "logs/$T.log" 2>&1 &
  PID=$!
  for i in $(seq 1 240); do
    if curl -sf localhost:8000/health > /dev/null; then echo "== $(date +%T) $M ready"; return 0; fi
    if ! kill -0 "$PID" 2>/dev/null; then break; fi
    sleep 10
  done
  echo "!! $M failed to start:"; grep -E "Error|error" "logs/$T.log" | grep -v 'File "' | tail -3
  stop; return 1
}
stop() { [ -n "$PID" ] && kill "$PID" 2>/dev/null && wait "$PID" 2>/dev/null; PID=""; sleep 15; }
answer() { python pipeline.py answer --model "$1" --tag "$2" --out "outputs2/answers_$2.jsonl" "${@:3}"; }

# ---------------------------------------------------------------- 1) rewrites
if start Qwen/Qwen3-32B qwen3_32b; then
  python pipeline.py rewrite --model Qwen/Qwen3-32B --out outputs2/rewrite_qwen3_32b.jsonl; stop; fi
if start Qwen/Qwen2.5-72B-Instruct-AWQ qwen72; then
  python pipeline.py rewrite --model Qwen/Qwen2.5-72B-Instruct-AWQ --out outputs2/rewrite_qwen72.jsonl; stop; fi

# ---------------------------------------------------------------- 2) Gemma: rewrite, judge, questions (+ answer)
if start google/gemma-3-27b-it gemma27; then
  G=google/gemma-3-27b-it
  python pipeline.py rewrite --model $G --out outputs2/rewrite_gemma27.jsonl
  python pipeline.py judge   --model $G --out outputs2/judge.jsonl
  python pipeline.py qgen    --model $G --out outputs2/questions.jsonl
  answer $G gemma27_annotator
  stop
else
  echo "!! Gemma is required for judge/questions; stopping."; exit 1
fi

# ---------------------------------------------------------------- 3) leaderboard
if start Qwen/Qwen2.5-72B-Instruct-AWQ qwen72; then answer Qwen/Qwen2.5-72B-Instruct-AWQ qwen72_annotator; stop; fi
if start Qwen/Qwen3-32B qwen3_32b; then answer Qwen/Qwen3-32B qwen3_32b_annotator; stop; fi

# Qwen2.5-7B base + our Uzbek LoRA, served together
LORA=~/qwen2.5-7b-uz-lora
[ -f "$LORA/adapter_config.json" ] || hf download OrifjonKenjayev/qwen2.5-7b-uzbek-lora --local-dir "$LORA"
if start Qwen/Qwen2.5-7B-Instruct qwen25_7b --enable-lora --max-lora-rank 32 --lora-modules "uzlora=$LORA"; then
  answer Qwen/Qwen2.5-7B-Instruct qwen25_7b
  answer Qwen/Qwen2.5-7B-Instruct ours_uz_lora --served uzlora
  stop
fi

for spec in \
  "Qwen/Qwen3-8B|qwen3_8b" \
  "behbudiy/Llama-3.1-8B-Instuct-Uz|behbudiy_llama8b_uz" \
  "behbudiy/Mistral-7B-Instruct-Uz|behbudiy_mistral7b_uz" \
  "google/gemma-3-12b-it|gemma3_12b" \
  "meta-llama/Llama-3.1-8B-Instruct|llama31_8b" \
  "mistralai/Mistral-7B-Instruct-v0.3|mistral7b"
do
  M="${spec%%|*}"; T="${spec##*|}"
  if start "$M" "$T"; then answer "$M" "$T"; stop; fi
done

echo "ALL DONE"
ls -la outputs2
