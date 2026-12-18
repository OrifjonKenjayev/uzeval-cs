import json, re
from collections import Counter, defaultdict
from openpyxl import load_workbook
ws = load_workbook("review_sheet.xlsx")["Review"]
rows = []
for r in ws.iter_rows(min_row=2, values_only=True):
    n, text, markers, cs, ok, notes, ds, score, rid = r[:9]
    rows.append(dict(n=n, text=text, markers=markers or "", cs=(cs or "").strip().upper(),
                     ok=(ok or "").strip().upper(), notes=notes or "", score=score))
lab = [r for r in rows if r["cs"]]
print("labelled:", len(lab), "/", len(rows))
c = Counter(r["cs"] for r in lab); print("is_cs:", dict(c))
print("transcript_ok:", dict(Counter(r["ok"] for r in rows if r["ok"])))
real = sum(c[k] for k in "YR")
print(f"precision (Y or R = real Russian): {real}/{len(lab)} = {real/len(lab):.0%}")
print(f"precision (Y only = mixed):        {c['Y']}/{len(lab)} = {c['Y']/len(lab):.0%}")
band = lambda s: "low(2-3)" if s <= 3 else "mid(4-5)" if s <= 5 else "high(6+)"
by = defaultdict(Counter)
for r in lab: by[band(r["score"])][r["cs"]] += 1
for b in ["low(2-3)", "mid(4-5)", "high(6+)"]:
    t = sum(by[b].values()); print(f"  {b}: {dict(by[b])}  real={sum(by[b][k] for k in 'YR')}/{t}")
# marker-level: which markers appear in false alarms (B/N)
good, bad = Counter(), Counter()
for r in lab:
    for m in [x.strip() for x in r["markers"].split(",") if x.strip()]:
        (good if r["cs"] in "YR" else bad)[m] += 1
print("markers in B/N rows:", bad.most_common(25))
print("--- B/N rows ---")
for r in lab:
    if r["cs"] in "BN": print(r["n"], r["cs"], r["score"], "|", r["markers"], "|", r["text"][:150], "|", r["notes"])
print("--- notes ---")
for r in rows:
    if r["notes"]: print(r["n"], r["cs"], "|", r["notes"])
