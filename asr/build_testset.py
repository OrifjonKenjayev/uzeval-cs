"""Select a mixed vs clean clip test set from the three islomov speech datasets (clip-level labels).

mixed : lexicon score >= 4 (clear Russian), plus Uzbek evidence
clean : lexicon score 0 AND no word that the 3 LLM annotators flagged as Russian in the text pilot
"""
import collections, json, os, random, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "mining"))
from mine import score as ru_score
from uz_evidence import uz_score

TOK = re.compile(r"[a-zʻ’']+")
def toks(t): return [w.strip("'ʻ’") for w in TOK.findall(t.lower())]

# Russian (Latin-script) word list: words flagged by the LLM annotators at least twice
cnt = collections.Counter()
for m in ["gemma27", "qwen3_32b", "qwen72"]:
    for l in open(os.path.join(ROOT, "results", "llm_outputs_v0", f"{m}.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        if r.get("ok"):
            # single-word entries only: multi-word entries often include the Uzbek words around the Russian ones
            cnt.update({t[0] for x in (r["result"].get("russian_words") or []) for t in [toks(str(x))] if len(t) == 1 and len(t[0]) >= 3})
UZ_COMMON = {"shu", "bu", "va", "lekin", "ham", "bilan", "uchun", "dollar", "linkedin", "internet", "telefon",
             "biznes", "kompaniya", "mashina", "metro", "dokument", "kino", "film", "sport", "futbol", "proyekt"}
UZ_LETTERS = re.compile(r"o'|g'|oʻ|gʻ|o’|g’|q")      # letters that only Uzbek spelling uses
RU = {w for w, c in cnt.items() if c >= 2 and w not in UZ_COMMON and not UZ_LETTERS.search(w)}
# drop everyday Uzbek words the annotators sometimes flagged: frequent in news speech, not in our Russian lexicon
import mine
LEX = {w for name in ("STRONG", "WEAK") for w in getattr(mine, name, [])}
df = collections.Counter()
news = [json.loads(l)["text"] for l in open(os.path.join(ROOT, "mining", "data", "raw_news.jsonl"), encoding="utf-8")]
for t in news: df.update(set(toks(t)))
RU = {w for w in RU if w in LEX or df[w] / len(news) < 0.004}
CYR = re.compile(r"[\u0400-\u04FF]")
N_PER = 200
random.seed(13)
out, stats = [], {}
for ds in ["podcasts", "it", "news"]:
    mixed, clean = [], []
    for l in open(os.path.join(ROOT, "mining", "data", f"raw_{ds}.jsonl"), encoding="utf-8"):
        r = json.loads(l); t = r["text"].strip(); n = len(t.split())
        if not (6 <= n <= 70) or CYR.search(t):
            continue
        s, _ = ru_score(t); u = uz_score(t); ws = toks(t)
        ru_hits = sorted({w for w in ws if w in RU})
        if s >= 4 and u >= 3 and ru_hits:
            mixed.append({"id": r["id"], "text": t, "ru_words": ru_hits, "ru_core": sorted(set(ws) & LEX)})
        elif s == 0 and u >= 3 and not ru_hits:
            clean.append({"id": r["id"], "text": t, "ru_words": [], "ru_core": []})
    stats[ds] = {"mixed_pool": len(mixed), "clean_pool": len(clean)}
    for lab, pool in (("mixed", mixed), ("clean", clean)):
        for x in random.sample(pool, min(N_PER, len(pool))):
            out.append({"dataset": ds, "label": lab, **x})
json.dump(out, open(os.path.join(HERE, "testset.json"), "w", encoding="utf-8"), ensure_ascii=False)
print("russian word list:", len(RU)); print(stats, "selected", len(out))
