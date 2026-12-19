# UzEval-CS: do language models understand Uzbek the way people actually speak it?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25422255.svg)](https://doi.org/10.5281/zenodo.25422255)

📄 **Paper:** [UzEval-CS: Do Language Models Understand Uzbek as It Is Actually Spoken?](paper/uzeval_cs_paper.pdf) (preprint, PDF; DOI [10.5281/zenodo.25422255](https://doi.org/10.5281/zenodo.25422255)) · LaTeX source in [`paper/`](paper/)

🤗 **Benchmark:** [OrifjonKenjayev/uzeval-cs](https://huggingface.co/datasets/OrifjonKenjayev/uzeval-cs) · **Speech model:** [OrifjonKenjayev/whisper-turbo-uzbek-cs](https://huggingface.co/OrifjonKenjayev/whisper-turbo-uzbek-cs)

In Tashkent, people often mix Russian (and increasingly English) into Uzbek in the middle of a sentence:

> *"Uje kak-to tipo odamlardan qo'rqmaydigan bo'lganman."* ("By now I've somehow, like, stopped being afraid of people.")
> Item `cs00095` of the benchmark; *uje, kak-to, tipo* are Russian.

Existing Uzbek benchmarks test clean, written Uzbek. **UzEval-CS** tests understanding of **natural Uzbek–Russian code-switched speech**, taken from real YouTube podcasts, IT talks and news interviews.

🤗 **Dataset:** [OrifjonKenjayev/uzeval-cs](https://huggingface.co/datasets/OrifjonKenjayev/uzeval-cs)

## Main result

Every language model we tested understands the same content **worse when it is code-switched** than when it is in clean Uzbek. The gap is 3 to 8 points for the 8 independent models, and its 95% confidence interval excludes zero for every model.

1,101 multiple-choice questions. Each model answers every question three times, from the original **mixed** sentence, from a **clean Uzbek** version and from a **clean Russian** version of the same sentence.

| Model | Mixed (original) | Clean Uzbek | Clean Russian | **CS penalty** [95% CI] |
|---|---|---|---|---|
| Gemma-3-12B | 91.9% | 95.1% | 96.2% | +3.2 [+1.5, +4.8] |
| Qwen2.5-7B + [Uzbek LoRA](https://huggingface.co/OrifjonKenjayev/qwen2.5-7b-uzbek-lora) | 87.2% | 91.8% | 95.9% | +4.6 [+2.9, +6.4] |
| Qwen3-8B | 83.1% | 88.0% | 93.0% | +4.9 [+2.6, +6.9] |
| behbudiy Llama-3.1-8B-Uz | 78.9% | 87.3% | 88.7% | +8.4 [+6.2, +10.4] |
| behbudiy Mistral-7B-Uz | 78.0% | 85.9% | 84.5% | +7.9 [+5.5, +10.2] |
| Llama-3.1-8B-Instruct | 77.8% | 84.0% | 90.6% | +6.2 [+3.9, +8.4] |
| Qwen2.5-7B-Instruct | 74.5% | 80.8% | 87.6% | +6.4 [+3.9, +8.9] |
| Mistral-7B-Instruct-v0.3 | 46.8% | 54.0% | 60.6% | +7.3 [+4.6, +9.9] |
| *Gemma-3-27B †* | *93.8%* | *96.8%* | *97.5%* | *+3.0* |
| *Qwen3-32B †* | *94.0%* | *96.3%* | *100.0%* | *+2.3* |
| *Qwen2.5-72B-Instruct-AWQ †* | *91.1%* | *94.4%* | *100.0%* | *+3.3* |

**CS penalty** = accuracy(clean Uzbek) − accuracy(mixed), with a paired bootstrap 95% interval. Random guessing = 25%.
† These models built the dataset (rewrites, questions, validation), so their scores are biased upward and they are not ranked.

**Observations**
- **Uzbek-specialized models are not more robust to code-switching.** The two behbudiy Uzbek fine-tunes gain on clean Uzbek but have the largest penalties (+7.9 and +8.4).
- An Uzbek LoRA on Qwen2.5-7B raises mixed-speech accuracy from 74.5% to 87.2% (+12.7) and lowers the penalty from +6.4 to +4.6, but does not remove it.
- 7 of the 8 independent models score highest on the clean **Russian** version, which suggests the difficulty is the mixing itself rather than the Russian content.

## How the benchmark was built

1. **Mining.** 255,697 transcript sentences from three Apache-2.0 Uzbek speech datasets by [islomov](https://huggingface.co/islomov) (podcasts in Tashkent dialect, IT talks, news) were scored with a Russian-in-Latin-script lexicon (`mining/mine.py`). 12,758 sentences had Russian signals.
2. **Detection check.** 2,000 candidates were classified by three open LLMs (Gemma-3-27B, Qwen3-32B, Qwen2.5-72B). A native Uzbek speaker labelled 100 random candidates: 97/100 contain Russian.
3. **Clean versions.** The three LLMs each rewrote 1,297 mixed sentences into clean Uzbek and clean Russian (`annotation/pipeline.py`). The prompt includes a table of colloquial markers (*uje, prosta, karoche, znachit*…) and six examples corrected by the human reviewer. Gemma-3-27B judged the candidates and picked the best version.
4. **Questions.** Gemma-3-27B wrote one Uzbek multiple-choice question per sentence that depends on the Russian or English words. Options are shuffled deterministically.
5. **Validation.** A question is kept only if **both** Qwen3-32B and Qwen2.5-72B answer it correctly from the clean **Russian** version. Validating on Russian is neutral between the two conditions being compared. (Validating on clean Uzbek instead gives 1,083 questions and penalties about 1–2 points larger; same conclusions.)

## Human validation

One native Uzbek speaker (limited Russian grammar knowledge) reviewed random samples:

| Review | What | Result |
|---|---|---|
| 1 | Does the mined sentence contain Russian? (n=100) | 97% yes; 78% Uzbek–Russian mixed, 19% fully Russian |
| 2 | First-version clean Uzbek rewrites (n=60) | 88% same meaning, 58% clean Uzbek |
| 3 | Final rewrites, after improving the prompt (n=60) | 87% same meaning, **83% clean Uzbek** (Fisher p = 0.005 vs Review 2) |

Sheets and notes are in [`human_review/`](human_review/). Remaining errors are mostly **misread Uzbek dialect and colloquial words** (e.g. *yoqib qoldi* "liked it" rewritten as "overheated"), not Russian.

## Limitations

- Clean versions and questions are **written by LLMs** and checked on samples, not item by item. About 1 in 8 sampled rewrites changed the meaning.
- Part of the penalty may come from the clean versions being slightly clearer than the original speech, not only from the language mixing.
- Transcripts come from the source datasets and were not re-checked against the audio.
- One human reviewer, who self-reports limited knowledge of Russian grammar.
- Gemma-3-12B shares a model family with the question writer (Gemma-3-27B), which may favour it.

## Speech track

The same problem exists for speech-to-text. We took 1,200 clips from the same YouTube sources, 600 with clear Uzbek-Russian code-switching and 600 with none, so the only difference is the mixing. Every model transcribed all of them, plus 300 FLEURS clips (read speech) and 300 Telegram voice messages for reference.

| Model | CER clean | CER mixed | **CS gap** [95% CI] | Russian words kept | Telegram WER | FLEURS WER |
|---|---|---|---|---|---|---|
| **Ours: [whisper-turbo-uzbek-cs](https://huggingface.co/OrifjonKenjayev/whisper-turbo-uzbek-cs)** | **5.3** | **7.9** | **+2.6** [+2.1, +3.2] | **81%** | **29.0** | 25.3 |
| Ovozify whisper-small-uz | 7.3 | 15.4 | +8.1 [+5.3, +12.0] | 73% | 37.6 | 16.9 |
| BuzzASR (whisper-large-v3) | 17.6 | 28.9 | +11.3 [+9.2, +13.5] | 13% | 50.8 | 18.6 |
| sarahai uzbek-stt-3 (wav2vec2) | 28.8 | 36.4 | +7.6 [+6.5, +8.6] | 4% | 86.7 | 69.2 |
| navai whisper-medium-uzbek | 29.1 | 40.0 | +11.0 [+8.5, +13.3] | 3% | 45.6 | 17.3 |
| Whisper-large-v3 (base) | 59.0 | 53.1 | −5.9 [−12.9, +1.0] | 31% | 133.9 | 94.5 |
| Whisper-large-v3-turbo (base) | 94.0 | 101.9 | +7.9 [−0.7, +17.1] | 33% | 156.4 | 112.3 |
| *rubaiSTT v2 ⚠* | *5.5* | *6.1* | *+0.6* | *89%* | *25.5* | *8.1* |
| *Kotib uzbek_stt_v1 ?* | *5.4* | *6.7* | *+1.3* | *88%* | *23.2* | *10.9* |
| *Abduqayum callcenter ?* | *5.8* | *7.9* | *+2.1* | *84%* | *24.2* | *24.4* |

Error rates in %, lower is better. CER = character error rate (robust to the many spelling variants of colloquial Uzbek). ⚠ states on its model card that it was trained on these source datasets. ? training data not disclosed, but reproduces the reference transcripts almost verbatim (capitals and commas included), so it very likely saw these clips. These three are not a fair test and are not ranked. Full report: [`results/asr_report.md`](results/asr_report.md).

**Findings**
- For every Uzbek speech model without known overlap, code-switching adds 7.6–11.3 CER points; for the best one, errors double.
- Most Uzbek fine-tunes erase the Russian: they keep 3–13% of Russian words and turn the rest into Uzbek-sounding nonsense (*neposredstvenno kak* → *nipasizmga*).
- Base Whisper keeps more Russian but cannot transcribe Uzbek (Cyrillic or Turkish spelling, repetition loops).

**Our model.** Whisper-large-v3-turbo fine-tuned for one epoch on 361 hours from the three source datasets, with all test clips **and their two neighbours on each side held out** (adjacent clips usually come from the same recording). It halves the mixed-speech error of the best existing open model and has the lowest error on the **independent** Telegram voice messages. Caveats: test and training clips share channels and speakers, so part of the in-domain gain may come from familiar voices; on read speech (FLEURS) it is weaker than models trained on FLEURS. Training code: [`asr/train_stt.py`](asr/train_stt.py).

## Repository layout

| Path | Contents |
|---|---|
| `data/uzeval_cs_v1.jsonl` | **The benchmark**: 1,101 items (mixed text, clean Uzbek, clean Russian, question, 4 options, answer, source row) |
| `data/items_1297.jsonl`, `data/pilot_2000.jsonl` | Sentences before filtering; the 2,000-sentence pilot with the human labels |
| `mining/` | Code-switching detector and review-sheet tools |
| `annotation/` | LLM rewriting, judging, question generation and answering (vLLM, OpenAI-compatible API) |
| `build_benchmark.py` | Rebuilds the benchmark and leaderboard from `results/llm_outputs/` |
| `results/` | Leaderboard, full reports, every model output |
| `human_review/` | The three review sheets |
| `paper/` | The paper (PDF) and its LaTeX source |
| `asr/` | Speech-to-text track: test set, evaluation, training of our model |
| `results/asr_outputs/` | Every speech model's transcripts of all 1,800 clips |

Reproduce the benchmark and leaderboard from the stored model outputs:

```bash
python build_benchmark.py
```

## Evaluate your own model

Ask each question three times, giving the passage as `text_mixed`, `clean_uz` and `clean_ru`, and compare accuracy. The prompt used for all models is in `annotation/pipeline.py` (`ANSWER`); serve your model with vLLM and run:

```bash
python annotation/pipeline.py answer --model <hf-model-id> --tag mymodel --out results/llm_outputs/answers_mymodel.jsonl --items data/items_1297.jsonl --outdir results/llm_outputs
python build_benchmark.py
```

## Citation

```bibtex
@misc{kenjayev2026uzevalcs,
  title     = {UzEval-CS: Do Language Models Understand Uzbek as It Is Actually Spoken? A Benchmark for Uzbek--Russian Code-Switching},
  author    = {Kenjayev, Orifjon},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25422255},
  url       = {https://doi.org/10.5281/zenodo.25422255},
  note      = {Preprint}
}
```

## License

Code: Apache-2.0. Data: Apache-2.0, following the source speech datasets. Clean versions and questions were generated with Gemma 3 (Gemma Terms of Use) and Qwen models.

## Citation

```bibtex
@misc{kenjayev2026uzevalcs,
  title  = {UzEval-CS: Evaluating Language Models on Natural Uzbek-Russian Code-Switching},
  author = {Kenjayev, Orifjon},
  year   = {2026},
  url    = {https://github.com/OrifjonKenjayev/uzeval-cs}
}
```
