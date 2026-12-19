# UzEval-CS speech track

1,200 real YouTube speech clips from three sources (podcasts, IT talks, news/interviews): 200 **mixed** (clear Uzbek-Russian code-switching) and 200 **clean** (no Russian detected) per source. FLEURS (read speech) and Telegram (voice messages) are 300-clip samples of public test sets, for reference. All models: same greedy decoding, 30 s chunks, Uzbek language token where the model accepts it.

- **CER / WER**: character / word error rate in %, lower is better, averaged over the three sources.
- **CS gap**: CER(mixed) − CER(clean), with a 95% bootstrap interval. CER is used because word errors are inflated by spelling variants.
- **RU kept**: share of Russian words in the reference that appear in the transcript (exact / allowing small spelling differences).
- **Halluc.**: share of clips whose transcript is more than twice as long as the reference (repetition loops).

References are the datasets' own transcripts and were not re-checked by ear, so absolute numbers are noisy; comparisons between models on the same clips are the meaningful part.

| Model | CER clean | CER mixed | **CS gap** (CER) [95% CI] | WER clean | WER mixed | RU kept | Halluc. | FLEURS WER | Telegram WER | Training data (model card) |
|---|---|---|---|---|---|---|---|---|---|---|
| ours_turbo_cs | 5.3 | 7.9 | +2.6 [+2.1, +3.2] | 14.7 | 20.7 | 81% / 89% | 0.0% | 25.3 | 29.0 | OURS: Whisper-turbo fine-tuned on the 3 source datasets, test clips and neighbours held out |
| ovozify_small | 7.3 | 15.4 | +8.1 [+5.3, +12.0] | 18.5 | 35.0 | 73% / 82% | 1.2% | 16.9 | 37.6 | not listed |
| buzzasr_large | 17.6 | 28.9 | +11.3 [+9.2, +13.5] | 43.4 | 61.8 | 13% / 32% | 0.2% | 18.6 | 50.8 | FLEURS |
| sarahai_w2v2 | 28.8 | 36.4 | +7.6 [+6.5, +8.6] | 82.6 | 88.5 | 4% / 15% | 0.0% | 69.2 | 86.7 | laws/military data (wav2vec2) |
| navai_medium | 29.1 | 40.0 | +11.0 [+8.5, +13.3] | 49.5 | 67.1 | 3% / 9% | 0.0% | 17.3 | 45.6 | Common Voice 22, FLEURS, FeruzaSpeech |
| whisper_large_v3 | 59.0 | 53.1 | -5.9 [-12.9, +1.0] | 116.6 | 100.9 | 31% / 50% | 8.2% | 94.5 | 133.9 | OpenAI base model, not Uzbek-specific |
| whisper_large_v3_turbo | 94.0 | 101.9 | +7.9 [-0.7, +17.1] | 143.7 | 153.4 | 33% / 45% | 18.1% | 112.3 | 156.4 | OpenAI base model, not Uzbek-specific |
| rubaistt_v2 ⚠ | 5.5 | 6.1 | +0.6 [-0.2, +1.3] | 11.5 | 13.6 | 89% / 93% | 0.0% | 8.1 | 25.5 | TRAINED ON the podcasts + news datasets used here |
| kotib_medium ? | 5.4 | 6.7 | +1.3 [+0.3, +2.4] | 11.2 | 14.4 | 88% / 93% | 0.2% | 10.9 | 23.2 | ~1,600 h, sources not listed |
| abduqayum_callcenter ? | 5.8 | 7.9 | +2.1 [+1.1, +3.4] | 13.0 | 18.0 | 84% / 91% | 0.2% | 24.4 | 24.2 | 780 h audiobooks/podcasts/talks |

⚠ trained on the podcasts and news datasets these clips come from (stated on the model card).  ? training data not disclosed; its accuracy on these clips is far above the other models, which suggests overlap.

## Per source (CER %, mixed / clean)

| Model | Podcasts | IT | News |
|---|---|---|---|
| ours_turbo_cs | 9.6 / 7.3 | 6.8 / 4.6 | 7.3 / 4.0 |
| ovozify_small | 19.4 / 11.1 | 12.7 / 6.2 | 14.2 / 4.7 |
| buzzasr_large | 34.6 / 22.7 | 23.7 / 16.3 | 28.4 / 13.7 |
| sarahai_w2v2 | 38.3 / 32.9 | 35.9 / 28.6 | 35.0 / 25.0 |
| navai_medium | 44.1 / 37.1 | 37.6 / 25.3 | 38.5 / 24.8 |
| whisper_large_v3 | 65.1 / 76.5 | 48.8 / 55.4 | 45.3 / 45.0 |
| whisper_large_v3_turbo | 110.0 / 96.4 | 103.0 / 105.3 | 92.7 / 80.3 |
| rubaistt_v2 | 7.7 / 6.6 | 4.7 / 3.9 | 5.9 / 6.0 |
| kotib_medium | 7.9 / 6.5 | 6.3 / 3.8 | 5.7 / 5.8 |
| abduqayum_callcenter | 9.6 / 6.2 | 5.1 / 3.6 | 9.1 / 7.6 |
