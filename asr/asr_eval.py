"""
UzEval-CS speech track: how much worse do open Uzbek speech-to-text models get on Uzbek-Russian mixed speech?

  python asr_eval.py fetch            # download the 1,200 selected clips (+ FLEURS and Telegram test clips)
  python asr_eval.py run  --model M   # transcribe every clip with one model  -> preds/<tag>.jsonl
  python asr_eval.py score            # WER / CER / Russian-word recall      -> asr_report.md
"""
import argparse, glob, io, json, os, re, sys, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "audio")
PREDS = os.path.join(os.path.dirname(HERE), "results", "asr_outputs")   # model transcripts
SRC = {"podcasts": "islomov/podcasts_tashkent_dialect_youtube_uzbek_speech_dataset",
       "it": "islomov/it_youtube_uzbek_speech_dataset",
       "news": "islomov/news_youtube_uzbek_speech_dataset"}
EXTRA = {"fleurs": ("meetkai/uzbek-asr-eval", "fleurs_uz_uz", 300),     # read speech, CC BY 4.0
         "telegram": ("meetkai/uzbek-asr-eval", "telegram_voice", 300)}  # casual voice messages, Apache 2.0

# Model list. "train_note" is what the model card says about training data (checked 2026-12-19).
MODELS = [
    ("openai/whisper-large-v3", "whisper_large_v3", "OpenAI base model, not Uzbek-specific"),
    ("openai/whisper-large-v3-turbo", "whisper_large_v3_turbo", "OpenAI base model, not Uzbek-specific"),
    ("navai-uz/whisper-medium-uzbek", "navai_medium", "Common Voice 22, FLEURS, FeruzaSpeech"),
    ("BuzzASR/uzbek", "buzzasr_large", "FLEURS"),
    ("Kotib/uzbek_stt_v1", "kotib_medium", "~1,600 h, sources not listed"),
    ("Abduqayum/whisper-uzbek-medium-callcenter", "abduqayum_callcenter", "780 h audiobooks/podcasts/talks"),
    ("OvozifyLabs/whisper-small-uz-v1", "ovozify_small", "not listed"),
    ("sarahai/uzbek-stt-3", "sarahai_w2v2", "laws/military data (wav2vec2)"),
    ("islomov/rubaistt_v2_medium", "rubaistt_v2", "TRAINED ON the podcasts + news datasets used here"),
]
OURS = [(os.path.expanduser("~/uz-whisper-turbo-cs"), "ours_turbo_cs",
         "OURS: Whisper-turbo fine-tuned on the 3 source datasets, test clips and neighbours held out")]
CONTAMINATED = {"rubaistt_v2": {"podcasts", "news"}}
LIKELY_OVERLAP = {"kotib_medium", "abduqayum_callcenter"}   # reproduce the reference transcripts almost verbatim; see report


# ----------------------------------------------------------------------------- fetch
def fetch():
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    os.makedirs(AUDIO, exist_ok=True)
    test = json.load(open(os.path.join(HERE, "testset.json"), encoding="utf-8"))
    api = HfApi()
    for ds, repo in SRC.items():
        want = {x["id"] for x in test if x["dataset"] == ds and not os.path.exists(os.path.join(AUDIO, f"{ds}_{x['id']}.bin"))}
        print(f"[fetch] {ds}: {len(want)} clips to get", flush=True)
        if not want:
            continue
        files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))
        for f in files:
            if not want:
                break
            p = hf_hub_download(repo, f, repo_type="dataset")
            t = pq.read_table(p, columns=["id"])
            ids = [str(i) for i in t.column("id").to_pylist()]
            idx = [i for i, v in enumerate(ids) if v in want]
            if idx:
                tab = pq.read_table(p, columns=["id", "audio"]).take(idx)
                for row in tab.to_pylist():
                    open(os.path.join(AUDIO, f"{ds}_{row['id']}.bin"), "wb").write(row["audio"]["bytes"])
                    want.discard(str(row["id"]))
            os.remove(os.path.realpath(p))          # keep the disk small
            print(f"  {f}: +{len(idx)}  (left {len(want)})", flush=True)
    # extra public test sets (first N rows are a fixed random sample, per the dataset card)
    extra = []
    for name, (repo, cfg, n) in EXTRA.items():
        rows, k = [], 0
        while len(rows) < n:                        # parquet copies made by Hugging Face (refs/convert/parquet)
            try:
                p = hf_hub_download(repo, f"{cfg}/test/{k:04d}.parquet", repo_type="dataset", revision="refs/convert/parquet")
            except Exception:
                break
            rows += pq.read_table(p, columns=["id", "audio", "transcription"]).to_pylist()
            k += 1
        for r in rows[:n]:
            rid = re.sub(r"[^\w.-]", "_", str(r["id"]))
            open(os.path.join(AUDIO, f"{name}_{rid}.bin"), "wb").write(r["audio"]["bytes"])
            extra.append({"dataset": name, "label": name, "id": rid, "text": r["transcription"], "ru_words": [], "ru_core": []})
        print(f"[fetch] {name}: {min(n, len(rows))} clips", flush=True)
    json.dump(extra, open(os.path.join(HERE, "extra_testset.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("FETCH DONE", len(os.listdir(AUDIO)), "files")


def all_items():
    items = json.load(open(os.path.join(HERE, "testset.json"), encoding="utf-8"))
    ex = os.path.join(HERE, "extra_testset.json")
    if os.path.exists(ex):
        items += json.load(open(ex, encoding="utf-8"))
    return items


def load_audio(path):
    return load_audio_bytes(open(path, "rb").read())


def load_audio_bytes(b):
    import numpy as np, soundfile as sf
    try:
        y, sr = sf.read(io.BytesIO(b), dtype="float32")
    except Exception:                                   # m4a/mp3/ogg: decode with PyAV (no system ffmpeg needed)
        import av
        with av.open(io.BytesIO(b)) as c:
            rs = av.AudioResampler(format="flt", layout="mono", rate=16000)
            parts = [f.to_ndarray().reshape(-1) for fr in c.decode(audio=0) for f in rs.resample(fr)]
            parts += [f.to_ndarray().reshape(-1) for f in rs.resample(None)]
        y, sr = np.concatenate(parts), 16000
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    return np.ascontiguousarray(y, dtype="float32")


# ----------------------------------------------------------------------------- run
def run(model, tag, batch):
    import torch
    from transformers import pipeline
    os.makedirs(PREDS, exist_ok=True)
    out = os.path.join(PREDS, f"{tag}.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["key"] for l in open(out, encoding="utf-8")}
    todo = [x for x in all_items() if f"{x['dataset']}_{x['id']}" not in done
            and os.path.exists(os.path.join(AUDIO, f"{x['dataset']}_{x['id']}.bin"))]
    print(f"[run] {tag}: {len(todo)} clips to do ({len(done)} done)", flush=True)
    if not todo:
        return
    asr = pipeline("automatic-speech-recognition", model=model, torch_dtype=torch.float16, device="cuda:0")
    is_whisper = asr.model.config.model_type == "whisper"
    kw = {"generate_kwargs": {"language": "uzbek", "task": "transcribe"}} if is_whisper else {}
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            audio = [{"raw": load_audio(os.path.join(AUDIO, f"{x['dataset']}_{x['id']}.bin")), "sampling_rate": 16000} for x in chunk]
            try:
                res = asr(audio, batch_size=batch, chunk_length_s=30, **kw)
            except Exception as e:        # some fine-tunes reject the language argument
                if kw:
                    print("  retry without language:", str(e)[:150], flush=True)
                    kw = {}
                    audio = [{"raw": load_audio(os.path.join(AUDIO, f"{x['dataset']}_{x['id']}.bin")), "sampling_rate": 16000} for x in chunk]
                    res = asr(audio, batch_size=batch, chunk_length_s=30)
                else:
                    raise
            for x, r in zip(chunk, res):
                f.write(json.dumps({"key": f"{x['dataset']}_{x['id']}", "hyp": r["text"]}, ensure_ascii=False) + "\n")
            f.flush()
            if (i // batch) % 10 == 0:
                print(f"  {i + len(chunk)}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    print(f"DONE [run] {tag} in {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- score
CYR2LAT = dict(zip("абвгдезийклмнопрстуфхцчшыэюяёжщъьқғҳўі",
                   ["a", "b", "v", "g", "d", "e", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "f", "x",
                    "ts", "ch", "sh", "i", "e", "yu", "ya", "yo", "j", "sh", "", "", "q", "g'", "h", "o'", "i"]))
APOS = "ʻʼ’‘`´ʹ′"


def norm(t):
    t = unicodedata.normalize("NFC", t.lower())
    for a in APOS:
        t = t.replace(a, "'")
    t = "".join(CYR2LAT.get(c, c) for c in t)
    t = re.sub(r"[^\w' ]+", " ", t)
    t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)          # quotes, not the o'/g' apostrophe
    return re.sub(r"\s+", " ", t).strip()


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score():
    import jiwer, random, statistics
    items = {f"{x['dataset']}_{x['id']}": x for x in all_items()}
    SRCS = ("podcasts", "it", "news")
    rows = []
    for tag_file in sorted(glob.glob(os.path.join(PREDS, "*.jsonl"))):
        tag = os.path.basename(tag_file)[:-6]
        hyp = {json.loads(l)["key"]: json.loads(l)["hyp"] for l in open(tag_file, encoding="utf-8")}
        clip = {}                                   # key -> (ref, hyp, wer, cer, halluc)
        for k, x in items.items():
            if k in hyp:
                R, H = norm(x["text"]) or "-", norm(hyp[k]) or "-"
                clip[k] = (R, H, jiwer.wer(R, H), jiwer.cer(R, H), len(H.split()) > 2 * len(R.split()) + 3)
        def grp(keys):
            R = [clip[k][0] for k in keys]; H = [clip[k][1] for k in keys]
            return {"wer": jiwer.wer(R, H), "cer": jiwer.cer(R, H), "med": statistics.median(clip[k][2] for k in keys),
                    "hal": sum(clip[k][4] for k in keys) / len(keys), "n": len(keys)}
        res = {}
        for ds in SRCS + ("fleurs", "telegram"):
            for lab in ("mixed", "clean", ds):
                keys = [k for k in clip if items[k]["dataset"] == ds and items[k]["label"] == lab]
                if keys:
                    res[(ds, lab)] = grp(keys)
        for lab in ("mixed", "clean"):
            keys = [k for k in clip if items[k]["label"] == lab]
            if keys:
                res[("all", lab)] = grp(keys)
        # bootstrap CI of the CER gap: per-clip character errors computed once, clips resampled within source and label
        err = {k: (clip[k][3] * len(clip[k][0]), len(clip[k][0])) for k in clip}
        rng = random.Random(0); gaps = []
        pools = {(d, l): [err[k] for k in clip if items[k]["dataset"] == d and items[k]["label"] == l] for d in SRCS for l in ("mixed", "clean")}
        if all(pools.values()):
            for _ in range(2000):
                g = 0
                for d in SRCS:
                    c = {}
                    for l in ("mixed", "clean"):
                        pl = pools[(d, l)]; ks = [pl[rng.randrange(len(pl))] for _ in pl]
                        c[l] = sum(e for e, _ in ks) / sum(n for _, n in ks)
                    g += c["mixed"] - c["clean"]
                gaps.append(g / len(SRCS))
            gaps.sort()
        res["gap_ci"] = (gaps[50] * 100, gaps[1949] * 100) if gaps else None
        hit = fuzzy = tot = 0
        for k in clip:
            if items[k]["label"] == "mixed":
                hw = set(clip[k][1].split())
                for w in items[k]["ru_core"]:
                    tot += 1; hit += w in hw
                    fuzzy += any(lev(w, h) <= max(1, len(w) // 4) for h in hw)
        res["ru_recall"] = (hit / tot if tot else None, fuzzy / tot if tot else None, tot)
        rows.append((tag, res))

    def avg(res, lab, m):
        v = [res[(d, lab)][m] for d in SRCS if (d, lab) in res]
        return sum(v) / len(v) if len(v) == 3 else None
    notes = {t: n for _, t, n in MODELS + OURS}
    pc = lambda v: f"{v * 100:.1f}" if v is not None else "–"
    sg = lambda v: f"{v * 100:+.1f}" if v is not None else "–"
    L = ["# UzEval-CS speech track\n",
         "1,200 real YouTube speech clips from three sources (podcasts, IT talks, news/interviews): 200 **mixed** "
         "(clear Uzbek-Russian code-switching) and 200 **clean** (no Russian detected) per source. FLEURS (read speech) and "
         "Telegram (voice messages) are 300-clip samples of public test sets, for reference. All models: same greedy decoding, "
         "30 s chunks, Uzbek language token where the model accepts it.\n",
         "- **CER / WER**: character / word error rate in %, lower is better, averaged over the three sources.",
         "- **CS gap**: CER(mixed) − CER(clean), with a 95% bootstrap interval. CER is used because word errors are inflated by spelling variants.",
         "- **RU kept**: share of Russian words in the reference that appear in the transcript (exact / allowing small spelling differences).",
         "- **Halluc.**: share of clips whose transcript is more than twice as long as the reference (repetition loops).\n",
         "References are the datasets' own transcripts and were not re-checked by ear, so absolute numbers are noisy; "
         "comparisons between models on the same clips are the meaningful part.\n",
         "| Model | CER clean | CER mixed | **CS gap** (CER) [95% CI] | WER clean | WER mixed | RU kept | Halluc. | FLEURS WER | Telegram WER | Training data (model card) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows.sort(key=lambda r: (r[0] in CONTAMINATED or r[0] in LIKELY_OVERLAP, avg(r[1], "mixed", "cer") or 9))
    for tag, res in rows:
        cc, cm = avg(res, "clean", "cer"), avg(res, "mixed", "cer")
        gap = f"{sg(cm - cc)} [{res['gap_ci'][0]:+.1f}, {res['gap_ci'][1]:+.1f}]" if cc is not None and res["gap_ci"] else "–"
        rr = res["ru_recall"]; rec = f"{rr[0] * 100:.0f}% / {rr[1] * 100:.0f}%" if rr[0] is not None else "–"
        hal = (res[("all", "mixed")]["hal"] * res[("all", "mixed")]["n"] + res[("all", "clean")]["hal"] * res[("all", "clean")]["n"]) / (res[("all", "mixed")]["n"] + res[("all", "clean")]["n"])
        g = lambda k: pc(res[k]["wer"]) if k in res else "–"
        name = tag + (" ⚠" if tag in CONTAMINATED else " ?" if tag in LIKELY_OVERLAP else "")
        L.append(f"| {name} | {pc(cc)} | {pc(cm)} | {gap} | {pc(avg(res, 'clean', 'wer'))} | {pc(avg(res, 'mixed', 'wer'))} | {rec} | {hal * 100:.1f}% "
                 f"| {g(('fleurs', 'fleurs'))} | {g(('telegram', 'telegram'))} | {notes.get(tag, '')} |")
    L.append("\n⚠ trained on the podcasts and news datasets these clips come from (stated on the model card).  "
             "? training data not disclosed; its accuracy on these clips is far above the other models, which suggests overlap.\n")
    L.append("## Per source (CER %, mixed / clean)\n")
    L.append("| Model | Podcasts | IT | News |")
    L.append("|---|---|---|---|")
    for tag, res in rows:
        cell = lambda d: f"{pc(res.get((d, 'mixed'), {}).get('cer'))} / {pc(res.get((d, 'clean'), {}).get('cer'))}"
        L.append(f"| {tag} | {cell('podcasts')} | {cell('it')} | {cell('news')} |")
    open(os.path.join(HERE, "asr_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "run", "score", "models"])
    ap.add_argument("--model"); ap.add_argument("--tag"); ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch()
    elif a.cmd == "run":
        run(a.model, a.tag, a.batch)
    elif a.cmd == "models":
        for m, t, _ in MODELS:
            print(m, t)
    else:
        score()
