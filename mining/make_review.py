"""
Build a 100-item review sheet (opens in Excel) to measure how precise the miner is.
Stratified: across datasets and across score bands (borderline items included on purpose).

Usage: python make_review.py      -> review_sheet.csv
Fill in for each row:
  is_cs     : Y = real Uzbek-Russian code-switching (both languages in the sentence)
              R = the whole sentence is Russian (no Uzbek)
              B = only established loanwords (telefon, karta...), not real switching
              N = no Russian at all (false alarm)
  transcript_ok : Y / N  (is the transcript roughly what a person would say?)
  notes     : optional
"""
import csv, json, os, random
from collections import defaultdict

random.seed(42)
HERE = os.path.dirname(os.path.abspath(__file__))
cands = [json.loads(l) for l in open(os.path.join(HERE, "data", "candidates.jsonl"), encoding="utf-8")]

def band(s):
    return "low(2-3)" if s <= 3 else "mid(4-5)" if s <= 5 else "high(6+)"

groups = defaultdict(list)
for c in cands:
    groups[(c["dataset"], band(c["score"]))].append(c)

N = 100
keys = sorted(groups)
per = max(1, N // len(keys))
picked = []
for k in keys:
    picked += random.sample(groups[k], min(per, len(groups[k])))
rest = [c for c in cands if c not in picked]
picked += random.sample(rest, max(0, N - len(picked)))
random.shuffle(picked)
picked = picked[:N]

with open(os.path.join(HERE, "review_sheet.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["n", "text", "detected_markers", "is_cs (Y=mixed / R=all Russian / B=loanwords only / N=no Russian)", "transcript_ok (Y/N)", "notes",
                "dataset", "score", "row_id"])
    for i, c in enumerate(picked, 1):
        m = c["markers"]
        markers = ", ".join(sorted(set(m["strong"] + m["phrases"] + m["weak"] + m["suffix"] + m["cyrillic"])))
        w.writerow([i, c["text"], markers, "", "", "", c["dataset"], c["score"], c["row_id"]])

print("wrote review_sheet.csv with", len(picked), "items;",
      {k: len(v) for k, v in groups.items()})
