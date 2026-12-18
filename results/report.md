# UzEval-CS pilot: consensus report

Models: gemma27, qwen3_32b, qwen72  |  items: 2000

## Type distribution (majority vote)

- mixed: 1566 (78.3%)
- no_russian: 216 (10.8%)
- all_russian: 149 (7.4%)
- no_majority: 53 (2.6%)
- loanwords_only: 16 (0.8%)

Complete (majority): 1910 / 2000

**Kept as benchmark items: 980** (mixed + complete + Uzbek evidence>=2 + >=2 Russian-free Uzbek rewrites + rewrites agree: chrF uz>=45.0, ru>=40.0)

## Model-vs-model agreement on type (Cohen's kappa)

- gemma27 vs qwen3_32b: agreement 82.0%, kappa 0.31 (n=1997)
- gemma27 vs qwen72: agreement 59.8%, kappa 0.23 (n=1997)
- qwen3_32b vs qwen72: agreement 65.0%, kappa 0.35 (n=1998)

## Agreement with the native-speaker labels (n=99)

- gemma27: 4-way accuracy 83.8%, kappa 0.37; contains-Russian accuracy 99.0%
- qwen3_32b: 4-way accuracy 75.8%, kappa 0.24; contains-Russian accuracy 90.9%
- qwen72: 4-way accuracy 75.8%, kappa 0.44; contains-Russian accuracy 83.8%
- majority: 4-way accuracy 78.8%, kappa 0.38; contains-Russian accuracy 91.9%

Confusion (human → majority): mixed→mixed: 69, all_russian→mixed: 12, all_russian→all_russian: 7, mixed→no_russian: 6, loanwords_only→loanwords_only: 2, mixed→no_majority: 2, mixed→all_russian: 1

## Rewrite agreement (mean pairwise chrF)

- clean_uz: mean 63.0
- clean_ru: mean 61.6

## Kept items by source

- podcasts: 570
- news: 209
- it: 201

## Human validation (single native Uzbek annotator, self-reported limited Russian)

### Review 1: detector output (n=100, random, stratified by score)
- Contains Russian (Y or R): 97/100
- Mixed (Y): 78; all Russian (R): 19; loanwords only (B): 2; unclear: 1
- Among kept benchmark items with a human label: 44/46 mixed (96%)

### Review 2: AI clean-Uzbek rewrites of kept items (n=60, random)
- Same meaning: 53/60 (88%)
- Natural Uzbek with no foreign words left: 35/60 (58%)
- Both: 34/60 (57%)
- Mean model-agreement chrF: 73.1 when meaning was kept vs 59.6 when it was not, so agreement predicts quality, but only weakly.

### Error types seen in Review 2
- **English words remain**: funding, heyt, chill, tutor, confidence boost, rent car, hard/art class. The speech is often **trilingual** (Uzbek–Russian–English).
- **Russian loanwords kept**: laminatsiya, plyonka, mikrovolnovka, vot.
- **Discourse markers translated literally**: uje → "allaqachon" where natural Uzbek uses "endi" or drops it; karoche → "qani" instead of "xullas".
- **Dialect and idiom misread**: mazasi qochib → "juda yaxshi bo'lib ketdi"; mestniy (local) → "xalqaro" (international).

## Human validation, Review 3 (v2 rewrites, 60 random validated items, seed 21)

| | Review 2 (v1 prompt) | Review 3 (v2 prompt) | Fisher exact p |
|---|---|---|---|
| Same meaning | 53/60 (88%) | 52/60 (87%) | 1.0 |
| Clean Uzbek | 35/60 (58%) | **50/60 (83%)** | 0.005 |
| Both | 34/60 (57%) | **49/60 (82%)** | 0.006 |

The v2 prompt (English words replaced too, marker table, few-shot examples from Review 2) fixed most leftover Russian/English words. Meaning preservation did not change.
Remaining errors (reviewer note: "Russian-English-Uzbek almost flawless, but dialect words sometimes misread"):
- Uzbek dialect / colloquial words misread: "yoqib qoldi" (liked it) -> "qizib ketdi" (overheated); "sanani qaradim" (checked the date); "oka" -> "otajon"; "stolni taqillatib" (knocking) -> "qo'llab-quvvatlab".
- Content words dropped ("miya") or the grammatical person changed (3rd -> 1st: "aloqalarim").
- "uje" still sometimes rendered as "endi" where "allaqachon" fits better, and a few loanwords kept (boksyorskiy).
Implication: the remaining weakness is Uzbek dialect understanding, not Russian; the clean-Uzbek references are good but not gold.
