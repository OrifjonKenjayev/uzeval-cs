"""
UzEval-CS step 3: combine the per-model annotations into a consensus set.

Inputs : brev/pilot.jsonl, outputs/<model>.jsonl  (one file per model)
Outputs: data/consensus.jsonl   every item with votes + agreement scores
         data/uzeval_cs_v0.jsonl  the kept benchmark items (mixed, complete, consistent rewrites)
         data/report.md         numbers for the paper

Keep rule (all must hold):
  - majority (>=2 of 3) type == "mixed"
  - majority complete == true
  - clean rewrites agree: mean pairwise chrF >= THRESH for both clean_uz and clean_ru
"""
import glob, json, os, sys
from mine import score as ru_score
from uz_evidence import uz_score
from collections import Counter, defaultdict
from itertools import combinations

HERE = os.path.dirname(os.path.abspath(__file__))
THRESH_UZ, THRESH_RU = 45.0, 40.0

# ------------------------------------------------------------- chrF (no deps)
def _ngrams(s, n):
    s = " ".join(s.split())
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))

def chrf(hyp, ref, n_max=6, beta=2.0):
    precs, recs = [], []
    for n in range(1, n_max + 1):
        h, r = _ngrams(hyp, n), _ngrams(ref, n)
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        precs.append(overlap / sum(h.values())); recs.append(overlap / sum(r.values()))
    if not precs:
        return 0.0
    p, r = sum(precs) / len(precs), sum(recs) / len(recs)
    if p + r == 0:
        return 0.0
    return 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r)

def sym_chrf(a, b):
    return (chrf(a, b) + chrf(b, a)) / 2

def medoid(texts):
    """the rewrite most similar to the others, used as the reference"""
    if len(texts) == 1:
        return texts[0], 100.0
    scores = [sum(sym_chrf(t, u) for u in texts if u is not t) / (len(texts) - 1) for t in texts]
    i = max(range(len(texts)), key=scores.__getitem__)
    pair = [sym_chrf(a, b) for a, b in combinations(texts, 2)]
    return texts[i], sum(pair) / len(pair)

# ------------------------------------------------------------- agreement stats
def kappa(a, b):
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

HUMAN_MAP = {"Y": "mixed", "R": "all_russian", "B": "loanwords_only", "N": "no_russian"}

def main():
    pilot = {json.loads(l)["uid"]: json.loads(l) for l in open(os.path.join(HERE, "brev", "pilot.jsonl"), encoding="utf-8")}
    files = sorted(glob.glob(os.path.join(HERE, "outputs", "*.jsonl")))
    if len(files) < 2:
        sys.exit("need at least 2 model output files in outputs/")
    models = [os.path.splitext(os.path.basename(f))[0] for f in files]
    ann = defaultdict(dict)                      # uid -> model -> result
    for m, f in zip(models, files):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r.get("ok") and r.get("result"):
                ann[r["uid"]][m] = r["result"]

    rows, kept = [], []
    for uid, item in pilot.items():
        res = ann.get(uid, {})
        types = {m: r["type"] for m, r in res.items()}
        tcount = Counter(types.values())
        maj_type, maj_n = (tcount.most_common(1)[0] if tcount else (None, 0))
        comp_n = sum(1 for r in res.values() if r["complete"])
        uz_all = [r["clean_uz"].strip() for r in res.values() if r["clean_uz"].strip()]
        uz = [t for t in uz_all if ru_score(t)[0] == 0]      # rewrites that really removed the Russian
        ru = [r["clean_ru"].strip() for r in res.values() if r["clean_ru"].strip()]
        ref_uz, agr_uz = medoid(uz) if uz else ("", 0.0)
        ref_ru, agr_ru = medoid(ru) if ru else ("", 0.0)
        row = {
            "uid": uid, "dataset": item["dataset"], "text": item["text"],
            "n_models": len(res), "votes": types,
            "type": maj_type if maj_n >= 2 else "no_majority", "type_votes": maj_n,
            "complete": comp_n >= 2, "complete_votes": comp_n,
            "clean_uz": ref_uz, "clean_ru": ref_ru,
            "agree_uz_chrf": round(agr_uz, 1), "agree_ru_chrf": round(agr_ru, 1),
            "uz_evidence": uz_score(item["text"]), "clean_uz_ok": len(uz),
            "russian_words": sorted({w for r in res.values() for w in r.get("russian_words", [])}),
        }
        if "human_is_cs" in item:
            row["human_is_cs"] = item["human_is_cs"]
        row["keep"] = (row["type"] == "mixed" and row["complete"] and len(res) >= 2
                       and row["uz_evidence"] >= 2          # filters most all-Russian sentences
                       and len(uz) >= 2                     # >=2 models produced Russian-free Uzbek
                       and agr_uz >= THRESH_UZ and agr_ru >= THRESH_RU)
        rows.append(row)
        if row["keep"]:
            kept.append({k: row[k] for k in ("uid", "dataset", "text", "clean_uz", "clean_ru",
                                             "russian_words", "agree_uz_chrf", "agree_ru_chrf")})

    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with open(os.path.join(HERE, "data", "consensus.jsonl"), "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(HERE, "data", "uzeval_cs_v0.jsonl"), "w", encoding="utf-8") as f:
        for r in kept: f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---------------- report
    L = [f"# UzEval-CS pilot: consensus report\n", f"Models: {', '.join(models)}  |  items: {len(rows)}\n"]
    L.append("## Type distribution (majority vote)\n")
    for t, c in Counter(r["type"] for r in rows).most_common():
        L.append(f"- {t}: {c} ({c/len(rows):.1%})")
    L.append(f"\nComplete (majority): {sum(r['complete'] for r in rows)} / {len(rows)}")
    L.append(f"\n**Kept as benchmark items: {len(kept)}** (mixed + complete + Uzbek evidence>=2 + >=2 Russian-free Uzbek rewrites + rewrites agree: chrF uz>={THRESH_UZ}, ru>={THRESH_RU})\n")

    L.append("## Model-vs-model agreement on type (Cohen's kappa)\n")
    for a, b in combinations(models, 2):
        common = [u for u in ann if a in ann[u] and b in ann[u]]
        if common:
            ka = kappa([ann[u][a]["type"] for u in common], [ann[u][b]["type"] for u in common])
            acc = sum(ann[u][a]["type"] == ann[u][b]["type"] for u in common) / len(common)
            L.append(f"- {a} vs {b}: agreement {acc:.1%}, kappa {ka:.2f} (n={len(common)})")

    hum = [r for r in rows if r.get("human_is_cs") in HUMAN_MAP]
    if hum:
        L.append(f"\n## Agreement with the native-speaker labels (n={len(hum)})\n")
        gold = [HUMAN_MAP[r["human_is_cs"]] for r in hum]
        for m in models + ["majority"]:
            pred = [(r["type"] if m == "majority" else r["votes"].get(m, "missing")) for r in hum]
            acc = sum(p == g for p, g in zip(pred, gold)) / len(gold)
            # binary: contains Russian (mixed/all_russian) vs not
            bin_acc = sum((p in ("mixed", "all_russian")) == (g in ("mixed", "all_russian")) for p, g in zip(pred, gold)) / len(gold)
            L.append(f"- {m}: 4-way accuracy {acc:.1%}, kappa {kappa(pred, gold):.2f}; contains-Russian accuracy {bin_acc:.1%}")
        conf = Counter((HUMAN_MAP[r["human_is_cs"]], r["type"]) for r in hum)
        L.append("\nConfusion (human → majority): " + ", ".join(f"{h}→{p}: {c}" for (h, p), c in conf.most_common()))

    agr = [r["agree_uz_chrf"] for r in rows if r["n_models"] >= 2]
    agr_ru = [r["agree_ru_chrf"] for r in rows if r["n_models"] >= 2]
    if agr:
        L.append(f"\n## Rewrite agreement (mean pairwise chrF)\n\n- clean_uz: mean {sum(agr)/len(agr):.1f}\n- clean_ru: mean {sum(agr_ru)/len(agr_ru):.1f}")
    L.append("\n## Kept items by source\n")
    for d, c in Counter(r["dataset"] for r in kept).most_common():
        L.append(f"- {d}: {c}")
    open(os.path.join(HERE, "data", "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))

if __name__ == "__main__":
    main()
