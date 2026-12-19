#!/usr/bin/env bash
# Train our own Uzbek speech model and test it on the same benchmark. Run from ~/uzeval_asr.
cd "$(dirname "$0")"
source ~/uzllm/bin/activate
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
set -o pipefail

echo "== $(date +%T) 1/4 preparing training data (downloads ~30 GB, no GPU)"
[ -s ~/stt_data/train_index.json ] || python train_stt.py prep || { echo "PREP FAILED"; exit 1; }

echo "== $(date +%T) 2/4 smoke test (5 steps)"
python train_stt.py train --smoke || { echo "SMOKE FAILED"; exit 1; }

echo "== $(date +%T) 3/4 full training"
python train_stt.py train || { echo "TRAIN FAILED"; exit 1; }

echo "== $(date +%T) 4/4 testing our model on the benchmark"
python asr_eval.py run --model ~/uz-whisper-turbo-cs --tag ours_turbo_cs --batch 32 < /dev/null || { echo "EVAL FAILED"; exit 1; }

python3 -m zipfile -c ours_results.zip preds/ours_turbo_cs.jsonl train_stats.json
echo "TRAIN ALL DONE"
