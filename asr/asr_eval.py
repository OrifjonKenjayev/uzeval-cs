"""
UzEval-CS speech track: how much worse do open Uzbek speech-to-text models get on Uzbek-Russian mixed speech?

  python asr_eval.py fetch            # download the 1,200 selected clips (+ FLEURS and Telegram test clips)
  python asr_eval.py run  --model M   # transcribe every clip with one model  -> preds/<tag>.jsonl
  python asr_eval.py score            # WER / CER / Russian-word recall      -> asr_report.md
"""
import argparse, glob, io, json, os, re, sys, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "audio")
PREDS = os.path.join(HERE, "preds")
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
CONTAMINATED = {"rubaistt_v2": {"podcasts", "news"}}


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
    import numpy as np, soundfile as sf
    b = open(path, "rb").read()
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
    import jiwer
    items = {f"{x['dataset']}_{x['id']}": x for x in all_items()}
    groups = [("podcasts", "mixed"), ("podcasts", "clean"), ("it", "mixed"), ("it", "clean"),
              ("news", "mixed"), ("news", "clean"), ("fleurs", "fleurs"), ("telegram", "telegram")]
    rows = []
    for tag_file in sorted(glob.glob(os.path.join(PREDS, "*.jsonl"))):
        tag = os.path.basename(tag_file)[:-6]
        hyp = {json.loads(l)["key"]: json.loads(l)["hyp"] for l in open(tag_file, encoding="utf-8")}
        res = {}
        for ds, lab in groups:
            keys = [k for k, x in items.items() if x["dataset"] == ds and x["label"] == lab and k in hyp]
            if not keys:
                continue
            R = [norm(items[k]["text"]) or "-" for k in keys]
            H = [norm(hyp[k]) or "-" for k in keys]
            res[(ds, lab)] = (jiwer.wer(R, H), jiwer.cer(R, H), len(keys))
        # Russian-word recall on mixed clips: did the transcript keep the Russian words?
        hit = fuzzy = tot = 0
        for k, x in items.items():
            if x["label"] == "mixed" and k in hyp:
                hw = set(norm(hyp[k]).split())
                for w in x["ru_core"]:
                    tot += 1
                    hit += w in hw
                    fuzzy += any(lev(w, h) <= max(1, len(w) // 4) for h in hw)
        res["ru_recall"] = (hit / tot if tot else None, fuzzy / tot if tot else None, tot)
        rows.append((tag, res))

    def avg(res, lab):
        v = [res[(d, lab)][0] for d in ("podcasts", "it", "news") if (d, lab) in res]
        return sum(v) / len(v) if v else None
    notes = {t: n for _, t, n in MODELS}
    pc = lambda v: f"{v * 100:.1f}" if v is not None else "–"
    L = ["# UzEval-CS speech track: pilot results\n",
         "WER % (lower is better) on real YouTube speech clips: **mixed** = clear Uzbek-Russian code-switching, "
         "**clean** = no Russian detected, same three sources (podcasts, IT talks, news/interviews), 200 clips per cell. "
         "FLEURS (read speech) and Telegram (voice messages) are 300-clip samples of public test sets, for reference.\n",
         "**CS gap** = WER(mixed) − WER(clean), averaged over the three sources. "
         "**RU recall** = share of Russian words in the reference that appear in the transcript (exact / allowing small spelling differences).\n",
         "References are the datasets' own transcripts and were not re-checked by ear. In our earlier text review, "
         "about 30% of podcast transcripts had problems (mostly disfluent fragments), so absolute WERs are inflated; "
         "the comparison between models on the same clips is the meaningful part.\n",
         "| Model | Clean | Mixed | **CS gap** | RU recall | FLEURS | Telegram | Training data (model card) |",
         "|---|---|---|---|---|---|---|---|"]
    rows.sort(key=lambda r: (r[0] in CONTAMINATED, avg(r[1], "mixed") or 9))
    for tag, res in rows:
        c, m = avg(res, "clean"), avg(res, "mixed")
        gap = f"+{(m - c) * 100:.1f}" if c is not None and m is not None else "–"
        rr = res["ru_recall"]
        rec = f"{rr[0] * 100:.0f}% / {rr[1] * 100:.0f}%" if rr[0] is not None else "–"
        g = lambda k: pc(res[k][0]) if k in res else "–"
        name = tag + (" ⚠" if tag in CONTAMINATED else "")
        L.append(f"| {name} | {pc(c)} | {pc(m)} | {gap} | {rec} | {g(('fleurs', 'fleurs'))} | {g(('telegram', 'telegram'))} | {notes.get(tag, '')} |")
    L.append("\n⚠ trained on the podcasts and news datasets these clips come from, so its numbers there are not a fair test.\n")
    L.append("## Per source (WER %, mixed / clean)\n")
    L.append("| Model | Podcasts | IT | News |")
    L.append("|---|---|---|---|")
    for tag, res in rows:
        cell = lambda d: f"{pc(res.get((d, 'mixed'), (None,))[0])} / {pc(res.get((d, 'clean'), (None,))[0])}"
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
