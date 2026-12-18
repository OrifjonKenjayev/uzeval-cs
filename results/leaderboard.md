# UzEval-CS v1: pilot leaderboard

- Sentences with judged rewrites: 1297; clean_uz accepted: 1291; clean_ru accepted: 1296
- Questions generated: 1291; **validated questions (benchmark size): 1101**
- Validators: qwen72_annotator, qwen3_32b_annotator (must both answer correctly from the clean Russian version)

Accuracy on the same questions when the passage is given as the original mixed speech vs clean Uzbek vs clean Russian.
**CS penalty** = accuracy(clean Uzbek) − accuracy(mixed). Rows marked † helped build or validate the data, so their scores are biased upward.

| Model | Mixed (original) | Clean Uzbek | Clean Russian | CS penalty [95% CI] |
|---|---|---|---|---|
| Gemma-3-12B | 91.9% | 95.1% | 96.2% | +3.2 [+1.5, +4.8] |
| Qwen2.5-7B + our Uzbek LoRA | 87.2% | 91.8% | 95.9% | +4.6 [+2.9, +6.4] |
| Qwen3-8B | 83.1% | 88.0% | 93.0% | +4.9 [+2.6, +6.9] |
| behbudiy Llama-3.1-8B-Uz | 78.9% | 87.3% | 88.7% | +8.4 [+6.2, +10.4] |
| behbudiy Mistral-7B-Uz | 78.0% | 85.9% | 84.5% | +7.9 [+5.5, +10.2] |
| Llama-3.1-8B-Instruct | 77.8% | 84.0% | 90.6% | +6.2 [+3.9, +8.4] |
| Qwen2.5-7B-Instruct | 74.5% | 80.8% | 87.6% | +6.4 [+3.9, +8.9] |
| Mistral-7B-Instruct-v0.3 | 46.8% | 54.0% | 60.6% | +7.3 [+4.6, +9.9] |
| Qwen3-32B (validator) † | 94.0% | 96.3% | 100.0% | +2.3 [+0.7, +3.7] |
| Gemma-3-27B (question writer) † | 93.8% | 96.8% | 97.5% | +3.0 [+1.5, +4.5] |
| Qwen2.5-72B (validator) † | 91.1% | 94.4% | 100.0% | +3.3 [+1.5, +5.1] |

Random guessing = 25%. n = 1101 questions.
