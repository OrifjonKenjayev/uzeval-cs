"""
UzEval-CS step 1: mine naturally occurring Uzbek-Russian code-switching
from public Apache-2.0 Uzbek speech transcripts.

Usage:  python mine.py            (download + detect; resumes from cache)
Output: data/raw_<name>.jsonl     all transcript rows (id, text)
        data/candidates.jsonl     sentences with Russian signals, scored
        data/stats.json           per-dataset counts + marker frequencies
"""
import json, os, re, sys, time, random, urllib.request, urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

DATASETS = {
    "podcasts": "islomov/podcasts_tashkent_dialect_youtube_uzbek_speech_dataset",
    "it":       "islomov/it_youtube_uzbek_speech_dataset",
    "news":     "islomov/news_youtube_uzbek_speech_dataset",
}
API = "https://datasets-server.huggingface.co"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- download
def get(url, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "uzeval-research"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            wait = 2 ** i + random.random()
            print(f"  retry {i+1} ({e}) in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed: {url}")

def download(name, ds):
    path = os.path.join(OUT, f"raw_{name}.jsonl")
    if os.path.exists(path):
        print(f"[{name}] cached")
        return [json.loads(l) for l in open(path, encoding="utf-8")]
    try:   # fast path: read only the id/text columns from the auto-converted Parquet files
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        files = sorted(fs.glob(f"datasets/{ds}@~parquet/default/train/*.parquet"))
        out = []
        for i, f in enumerate(files):
            t = pq.read_table(f, columns=["id", "text"], filesystem=fs)
            out += [{"id": a, "text": b or ""} for a, b in zip(t["id"].to_pylist(), t["text"].to_pylist())]
            print(f"[{name}] parquet {i+1}/{len(files)}: {len(out)} rows", flush=True)
        with open(path, "w", encoding="utf-8") as fo:
            for r in out:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        return out
    except ImportError:
        print(f"[{name}] pyarrow/huggingface_hub not installed; falling back to the slow rows API")
    n = get(f"{API}/size?dataset={ds}")["size"]["splits"][0]["num_rows"]
    offsets = list(range(0, n, 100))
    def page(off):
        try:
            rows = get(f"{API}/rows?dataset={ds}&config=default&split=train&offset={off}&length=100", tries=4)["rows"]
        except RuntimeError:
            return off, None                      # retry later, don't crash the whole run
        return off, [{"id": r["row"].get("id", f"{off+i}"), "text": r["row"].get("text") or ""} for i, r in enumerate(rows)]
    pages, failed = {}, []
    with ThreadPoolExecutor(max_workers=3) as ex:
        for k, (off, rows) in enumerate(ex.map(page, offsets)):
            if rows is None:
                failed.append(off)
            else:
                pages[off] = rows
            if k % 25 == 0:
                print(f"[{name}] {k * 100}/{n}")
    for off in failed:                            # second pass, sequential and patient
        rows = None
        for _ in range(5):
            time.sleep(10)
            rows = page(off)[1]
            if rows:
                break
        pages[off] = rows or []
        if not rows:
            print(f"[{name}] gave up on offset {off}")
    out = [r for off in sorted(pages) for r in pages[off]]
    if failed:
        print(f"[{name}] retried {len(failed)} pages")
    with open(path, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{name}] saved {len(out)} rows")
    return out

# ---------------------------------------------------------------- detection
# STRONG: Russian function words / discourse markers / phrases. These are rarely
# established Uzbek loanwords, so they are good evidence of code-switching.
STRONG = """uje uzhe voobshe voobshche vobshe koroche prosto tipa konechno kaneshna kanechno
normalno kstati davay davayte seychas sechas xorosho horosho ladno chto shto kak eto vot
net yest mojno mozhno nado nelzya srazu opyat vsyo vso potom zachem pochemu sobstvenno
naprimer vmeste tolko imenno tochno prichem poetomu obshem vobshem slushay slushayte
molodets spasibo pojaluysta pozhaluysta izvini izvinite zdravstvuyte privet ochen
sovsem chut ili ili esli kogda togda tojе toje tozhe tam zdes kotoryy kotoraya kotoroye
navernoe naverno vrode kajetsya kazhetsya znachit dopustim konkretno realno sto procent
vsegda nikogda inogda chasto redko bolshe menshe luchshe xuje huje
xarasho kharasho napryamoy pryam pryamo gde mne shtobi chtobi chtoby proproboval poproboval
prosta patamushta pochti slishkom slishkim daje dazhe shas eshyo yeshyo yeyo takoy etot
nikak lyuboy primerno""".split()
# Added 2026-12-19 from the native-speaker review notes (words the miner had missed).
# Phrases (checked as substrings on the normalized text)
PHRASES = ["v obshem", "kak raz", "chut-chut", "to yest", "potomu chto", "tak chto",
           "na samom dele", "v printsipe", "v principe", "v lyubom sluchae", "po idee",
           "kak by", "eto samoe", "ne znayu", "ya dumayu", "u nas", "u vas", "na vsyakiy"]
# WEAK: Russian nouns/adjectives that are often (semi-)borrowed in Uzbek speech.
WEAK = """spravka zayavka srochno chastnaya chastnyy dengi perevod rabota nachalnik
zarplata ochered dogovor raschet schet skidka sdacha zakaz dostavka magazin rynok
bolnitsa vrach kvartira dom remont otdel otdelenie zavod uchastok podezd svet gaz
voda zapchast mashina dorogoy deshevyy normalnyy krasivyy plokhoy ploxoy novyy staryy
glavnyy obychnyy prostoy slojnyy svobodnyy zanyat zanyato gotovo otkryto zakryto
nedvijimost nedvizhimost semya bogatiy bogatyy posledniy gvozd pustoy znamenitiy grazniy
gryaznyy krinjoviy atsenka otsenka podarka usloviya podushka""".split()
SUFFIX = re.compile(r"\b[a-z]{3,}(tsya|tsa|nyy|naya|noye|nyye|skiy|skaya|skoye|ovaniye|eniye|aniye|ovat|irovat)\b")
CYR = re.compile(r"[\u0400-\u04FF]+")
WORD = re.compile(r"[a-zʻʼ'`\-]+")

STRONG_SET, WEAK_SET = set(STRONG), set(WEAK)
# Uzbek words that collide with the lists above; never count them.
UZ_COLLISIONS = {"tam", "net", "kak", "dom", "svet", "gaz", "voda", "ili", "eto", "vot"}
STRONG_SET -= {"tam", "net", "kak", "eto", "vot", "ili"}   # too ambiguous alone
AMBIG_PAIRS = {"kak", "eto", "vot", "tam", "net", "ili"}   # count only if 2+ strong markers co-occur

def norm(s):
    s = s.lower().replace("ʻ", "'").replace("ʼ", "'").replace("`", "'").replace("‘", "'").replace("’", "'")
    return s

def score(text):
    t = norm(text)
    words = WORD.findall(t)
    strong = [w for w in words if w in STRONG_SET]
    phrases = [p for p in PHRASES if re.search(r"\b" + re.escape(p) + r"\b", t)]
    weak = [w for w in words if w in WEAK_SET and w not in UZ_COLLISIONS]
    suff = [m.group(0) for m in SUFFIX.finditer(t)]
    cyr = CYR.findall(text)
    ambig = [w for w in words if w in AMBIG_PAIRS]
    if len(strong) + len(phrases) >= 1:
        strong += ambig            # ambiguous words count only alongside a clear marker
    s = 2 * len(strong) + 3 * len(phrases) + len(weak) + 2 * len(suff) + 2 * len(cyr)
    return s, {"strong": strong, "phrases": phrases, "weak": weak, "suffix": suff, "cyrillic": cyr}

SENT = re.compile(r"(?<=[.!?])\s+")

def main():
    cands, stats = [], {}
    marker_freq = Counter()
    for name, ds in DATASETS.items():
        rows = download(name, ds)
        n_seg = n_sent = n_hit = 0
        for r in rows:
            if not r["text"].strip():
                continue
            n_seg += 1
            for sent in SENT.split(r["text"].strip()):
                if len(sent.split()) < 4:
                    continue
                n_sent += 1
                s, m = score(sent)
                if s >= 2:
                    n_hit += 1
                    for k, v in m.items():
                        for w in v:
                            marker_freq[f"{k}:{w}"] += 1
                    cands.append({"dataset": name, "row_id": r["id"], "text": sent,
                                  "context": r["text"], "score": s, "markers": m})
        stats[name] = {"segments": n_seg, "sentences": n_sent, "candidates": n_hit,
                       "rate": round(n_hit / max(n_sent, 1), 4)}
        print(f"[{name}] segments={n_seg} sentences={n_sent} candidates={n_hit}")
    with open(os.path.join(OUT, "candidates.jsonl"), "w", encoding="utf-8") as f:
        for c in sorted(cands, key=lambda c: -c["score"]):
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    stats["total_candidates"] = len(cands)
    stats["top_markers"] = marker_freq.most_common(80)
    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("total candidates:", len(cands))

if __name__ == "__main__":
    main()
