"""
Build UzEval-CS v1 from the v2 GPU run.

Input : data/items_1297.jsonl, data/pilot_2000.jsonl, results/llm_outputs/*.jsonl
Output: data/uzeval_cs_v1.jsonl   benchmark items (mixed text, clean_uz, clean_ru, validated MCQ)
        results/leaderboard.md       accuracy on mixed / clean_uz / clean_ru + code-switching penalty
        review_3_v2_clean_uzbek.xlsx   60 random clean_uz rewrites for a quick human re-check

A question is VALID if both independent validators (Qwen2.5-72B, Qwen3-32B) answer it correctly
from the clean RUSSIAN version. Validating on Russian is neutral between the two Uzbek conditions we compare
(mixed vs clean Uzbek); validating on clean Uzbek would favour clean Uzbek. Gemma wrote the questions, so it is
not used as a validator. CS penalty comes with a 95% paired bootstrap interval.
"""
import json, os, random, sys
VALIDATE_ON = "clean_ru"
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "annotation"))
from pipeline import load_refs, read_jsonl          # same candidate/letter logic as on the server

OUT2 = os.path.join(HERE, "results", "llm_outputs")
SRC = {"podcasts": "islomov/podcasts_tashkent_dialect_youtube_uzbek_speech_dataset",
       "it": "islomov/it_youtube_uzbek_speech_dataset", "news": "islomov/news_youtube_uzbek_speech_dataset"}
VALIDATORS = ["qwen72_annotator", "qwen3_32b_annotator"]
ANNOTATORS = {"qwen72_annotator", "qwen3_32b_annotator", "gemma27_annotator"}
NAMES = {
    "ours_uz_lora": "Qwen2.5-7B + our Uzbek LoRA", "qwen25_7b": "Qwen2.5-7B-Instruct",
    "qwen3_8b": "Qwen3-8B", "behbudiy_llama8b_uz": "behbudiy Llama-3.1-8B-Uz",
    "behbudiy_mistral7b_uz": "behbudiy Mistral-7B-Uz", "gemma3_12b": "Gemma-3-12B",
    "llama31_8b": "Llama-3.1-8B-Instruct", "mistral7b": "Mistral-7B-Instruct-v0.3",
    "qwen72_annotator": "Qwen2.5-72B (validator)", "qwen3_32b_annotator": "Qwen3-32B (validator)",
    "gemma27_annotator": "Gemma-3-27B (question writer)",
}

def main():
    items = {x["uid"]: x for x in read_jsonl(os.path.join(HERE, "data", "items_1297.jsonl"))}
    pilot = read_jsonl(os.path.join(HERE, "data", "pilot_2000.jsonl"))          # uid csNNNNN = line NNNNN
    refs = load_refs(OUT2)
    qs = {r["key"]: r["result"] for r in read_jsonl(os.path.join(OUT2, "questions.jsonl")) if r["ok"]}
    answers = {}
    for p in sorted(os.listdir(OUT2)):
        if p.startswith("answers_"):
            tag = p[len("answers_"):-len(".jsonl")]
            answers[tag] = {r["key"]: r["result"]["pred"] for r in read_jsonl(os.path.join(OUT2, p)) if r["ok"]}

    judged = len(refs)
    uz_ok = sum(1 for r in refs.values() if r["clean_uz"])
    ru_ok = sum(1 for r in refs.values() if r["clean_ru"])

    missing_val = [v for v in VALIDATORS if v not in answers]
    if missing_val:
        print("WARNING: validator answers missing:", missing_val, "- using all generated questions")
    valid = [u for u in qs if refs.get(u, {}).get("clean_uz") and refs[u].get("clean_ru")
             and all(answers.get(v, {}).get(f"{u}|{VALIDATE_ON}") == qs[u]["answer"] for v in VALIDATORS if v in answers)]

    with open(os.path.join(HERE, "data", "uzeval_cs_v1.jsonl"), "w", encoding="utf-8") as f:
        for u in valid:
            x = items[u]
            src = pilot[int(u[2:])]
            assert src["text"] == x["text"]
            f.write(json.dumps({"id": u, "source": x["dataset"], "source_dataset": SRC[x["dataset"]],
                                "source_row_id": src["row_id"], "text_mixed": x["text"],
                                "clean_uz": refs[u]["clean_uz"], "clean_ru": refs[u]["clean_ru"],
                                "question": qs[u]["question"], "options": qs[u]["options"],
                                "answer": qs[u]["answer"]}, ensure_ascii=False) + "\n")

    # ---------------- leaderboard
    rows = []
    for tag, ans in answers.items():
        acc = {}
        for v in ("mixed", "clean_uz", "clean_ru"):
            keys = [u for u in valid if f"{u}|{v}" in ans]
            acc[v] = (sum(ans[f"{u}|{v}"] == qs[u]["answer"] for u in keys) / len(keys) if keys else None, len(keys))
        both = [u for u in valid if f"{u}|mixed" in ans and f"{u}|clean_uz" in ans]
        d = [(ans[f"{u}|clean_uz"] == qs[u]["answer"]) - (ans[f"{u}|mixed"] == qs[u]["answer"]) for u in both]
        rng = random.Random(0)
        bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000)) if d else []
        acc["ci"] = (bs[50] * 100, bs[1949] * 100) if bs else None
        rows.append((tag, acc))
    def sortkey(r):
        return (r[0] in ANNOTATORS, -(r[1]["mixed"][0] or 0))
    rows.sort(key=sortkey)

    L = ["# UzEval-CS v1: pilot leaderboard\n",
         f"- Sentences with judged rewrites: {judged}; clean_uz accepted: {uz_ok}; clean_ru accepted: {ru_ok}",
         f"- Questions generated: {len(qs)}; **validated questions (benchmark size): {len(valid)}**",
         f"- Validators: {', '.join(VALIDATORS)} (must both answer correctly from the clean Russian version)\n",
         "Accuracy on the same questions when the passage is given as the original mixed speech vs clean Uzbek vs clean Russian.",
         "**CS penalty** = accuracy(clean Uzbek) − accuracy(mixed). Rows marked † helped build or validate the data, so their scores are biased upward.\n",
         "| Model | Mixed (original) | Clean Uzbek | Clean Russian | CS penalty [95% CI] |", "|---|---|---|---|---|"]
    for tag, acc in rows:
        f = lambda v: f"{acc[v][0]:.1%}" if acc[v][0] is not None else "–"
        pen = (f"{(acc['clean_uz'][0] - acc['mixed'][0]) * 100:+.1f} [{acc['ci'][0]:+.1f}, {acc['ci'][1]:+.1f}]"
               if acc["mixed"][0] is not None and acc["clean_uz"][0] is not None and acc["ci"] else "–")
        name = NAMES.get(tag, tag) + (" †" if tag in ANNOTATORS else "")
        L.append(f"| {name} | {f('mixed')} | {f('clean_uz')} | {f('clean_ru')} | {pen} |")
    L.append(f"\nRandom guessing = 25%. n = {len(valid)} questions.")
    open(os.path.join(HERE, "results", "leaderboard.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))

    # ---------------- review sheet 3: re-check the new clean Uzbek rewrites
    if os.path.exists(os.path.join(HERE, "human_review", "review_3_v2_clean_uzbek.xlsx")):
        return                                   # never overwrite a sheet that may already be filled in
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError:
        return
    random.seed(21)
    pick = random.sample(valid, min(60, len(valid)))
    wb = Workbook(); ws = wb.active; ws.title = "Review"
    ws.append(["#", "Original (mixed)", "Clean Uzbek (AI, v2)", "Same meaning?", "Clean Uzbek?", "Notes", "id"])
    for i, u in enumerate(pick, 1):
        ws.append([i, items[u]["text"], refs[u]["clean_uz"], "", "", "", u])
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F4E78")
    for row in ws.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
        for c in row[3:6]: c.fill = PatternFill("solid", fgColor="FFF2CC")
    for col, w in zip("ABCDEFG", [5, 60, 60, 14, 13, 30, 10]): ws.column_dimensions[col].width = w
    dv = DataValidation(type="list", formula1='"Y,N"', allow_blank=True); ws.add_data_validation(dv); dv.add(f"D2:E{ws.max_row}")
    ws.freeze_panes = "B2"
    wb.save(os.path.join(HERE, "human_review", "review_3_v2_clean_uzbek.xlsx"))
    print("wrote review_3_v2_clean_uzbek.xlsx")

if __name__ == "__main__":
    main()
