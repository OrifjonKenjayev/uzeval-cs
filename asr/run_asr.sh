#!/usr/bin/env bash
# UzEval-CS speech track. Downloads clips now (no GPU needed), then waits for the LLM run to finish before using the GPU.
cd "$(dirname "$0")"
source ~/uzllm/bin/activate
pip install -q jiwer soundfile av librosa
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0      # do not keep a second copy of downloaded data

echo "== $(date +%T) fetching audio"
python asr_eval.py fetch || { echo "FETCH FAILED"; exit 1; }

if pgrep -f "vllm serve" >/dev/null; then
  echo "== $(date +%T) waiting for the LLM run (vLLM) to finish before using the GPU"
  while pgrep -f "vllm serve" >/dev/null || pgrep -f run_v2.sh >/dev/null; do sleep 30; done
fi

python asr_eval.py models | while read -r MODEL TAG; do
  echo "== $(date +%T) $MODEL"
  python asr_eval.py run --model "$MODEL" --tag "$TAG" < /dev/null || echo "!! $MODEL failed, skipping"
done

python asr_eval.py score
echo "ASR ALL DONE"
