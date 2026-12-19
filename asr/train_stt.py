"""
Fine-tune Whisper-large-v3-turbo on real Uzbek (incl. Uzbek-Russian mixed) speech, with the UzEval-CS test clips held out.

  python train_stt.py prep              # download source parquet files, build the training index (no GPU)
  python train_stt.py train --smoke     # 5 steps on 64 clips: checks everything works
  python train_stt.py train             # full training -> ~/uz-whisper-turbo-cs

Held out from training: every test clip id, plus its 2 neighbours on each side (clips next to each other usually come
from the same recording), so the model never hears the test audio and rarely hears the same minute of a conversation.
"""
import argparse, io, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/stt_data")
OUT = os.path.expanduser("~/uz-whisper-turbo-cs")
BASE = "openai/whisper-large-v3-turbo"
SRC = {"podcasts": "islomov/podcasts_tashkent_dialect_youtube_uzbek_speech_dataset",
       "it": "islomov/it_youtube_uzbek_speech_dataset",
       "news": "islomov/news_youtube_uzbek_speech_dataset"}
NEIGHBOURS = 2
MAX_SEC, MIN_SEC, MAX_LABEL_TOKENS = 30.0, 1.0, 440


def prep():
    import shutil
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    os.makedirs(DATA, exist_ok=True)
    free = shutil.disk_usage(DATA).free / 1e9
    print(f"free disk: {free:.0f} GB", flush=True)
    if free < 45:
        sys.exit("Not enough disk space (need ~45 GB). Stopping.")
    test = json.load(open(os.path.join(HERE, "testset.json"), encoding="utf-8"))
    held = {}
    for x in test:
        w = len(x["id"]); n = int(x["id"])
        for d in range(-NEIGHBOURS, NEIGHBOURS + 1):
            held.setdefault(x["dataset"], set()).add(str(n + d).zfill(w))
    api = HfApi(); index = []; stats = {}
    for ds, repo in SRC.items():
        files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))
        kept = dropped_test = dropped_len = 0
        for f in files:
            p = hf_hub_download(repo, f, repo_type="dataset", local_dir=os.path.join(DATA, ds))
            t = pq.read_table(p, columns=["id", "audio", "text"])
            ids, texts, audio = t.column("id").to_pylist(), t.column("text").to_pylist(), t.column("audio")
            for i, (rid, txt) in enumerate(zip(ids, texts)):
                if str(rid) in held.get(ds, ()):
                    dropped_test += 1; continue
                b = audio[i].as_py()["bytes"]
                try:
                    info = sf.info(io.BytesIO(b)); dur = info.frames / info.samplerate
                except Exception:
                    try:                                    # not wav/flac: ask PyAV for the duration
                        import av
                        with av.open(io.BytesIO(b)) as c:
                            dur = float(c.duration / 1e6) if c.duration else -1
                    except Exception:
                        dur = -1
                if not (MIN_SEC <= dur <= MAX_SEC) or not txt or not txt.strip():
                    dropped_len += 1; continue
                index.append({"file": p, "row": i, "text": txt.strip(), "dataset": ds, "sec": round(dur, 2)})
                kept += 1
            print(f"  {ds} {f}: kept so far {kept}", flush=True)
            if kept == 0:
                sys.exit(f"No usable clips in the first file of {ds}: audio format problem. Stopping.")
        stats[ds] = {"kept": kept, "held_out_test_and_neighbours": dropped_test, "dropped_length_or_empty": dropped_len,
                     "hours": round(sum(x["sec"] for x in index if x["dataset"] == ds) / 3600, 1)}
    random.Random(0).shuffle(index)
    json.dump(index, open(os.path.join(DATA, "train_index.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(stats, open(os.path.join(HERE, "train_stats.json"), "w"), indent=1)
    print("PREP DONE", json.dumps(stats), flush=True)


def extract():
    """Unpack every training clip into its own file once (random access into big parquet files is slow), then
    delete the parquet files."""
    import pyarrow.parquet as pq
    idxp = os.path.join(DATA, "train_index.json"); index = json.load(open(idxp, encoding="utf-8"))
    if all("path" in x for x in index):
        return index
    out = os.path.join(DATA, "clips"); os.makedirs(out, exist_ok=True)
    byfile = {}
    for n, x in enumerate(index):
        byfile.setdefault(x["file"], []).append(n)
    for k, (f, ns) in enumerate(byfile.items()):
        col = pq.read_table(f, columns=["audio"]).column("audio")
        for n in ns:
            p = os.path.join(out, f"{n}.bin")
            open(p, "wb").write(col[index[n]["row"]].as_py()["bytes"])
            index[n]["path"] = p
        os.remove(f)
        print(f"  extracted {k + 1}/{len(byfile)} files", flush=True)
    json.dump(index, open(idxp, "w", encoding="utf-8"), ensure_ascii=False)
    return index


class SpeechSet:
    def __init__(self, index, fe, tok):
        self.index, self.fe, self.tok, self.tables = index, fe, tok, {}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        import numpy as np
        x = self.index[i]
        b = open(x["path"], "rb").read()
        sys.path.insert(0, HERE)
        from asr_eval import load_audio_bytes
        y = load_audio_bytes(b)
        feats = self.fe(np.ascontiguousarray(y), sampling_rate=16000, return_tensors="np").input_features[0]
        labels = self.tok(x["text"]).input_ids[:MAX_LABEL_TOKENS]
        return {"input_features": feats, "labels": labels}


class Collator:
    def __init__(self, tok, start_id):
        self.tok, self.start_id = tok, start_id

    def __call__(self, batch):
        import numpy as np, torch
        feats = torch.from_numpy(np.stack([b["input_features"] for b in batch]))
        L = max(len(b["labels"]) for b in batch)
        lab = torch.full((len(batch), L), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            lab[i, :len(b["labels"])] = torch.tensor(b["labels"])
        if (lab[:, 0] == self.start_id).all():     # the model adds the start token itself
            lab = lab[:, 1:]
        return {"input_features": feats, "labels": lab}


def train(smoke, batch, accum, lr, epochs):
    import torch
    from transformers import (WhisperForConditionalGeneration, WhisperProcessor, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments)
    index = extract()
    if smoke:
        index = index[:64]
    proc = WhisperProcessor.from_pretrained(BASE, language="uzbek", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float32)
    model.generation_config.language = "uzbek"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    model.config.use_cache = False
    ds = SpeechSet(index, proc.feature_extractor, proc.tokenizer)
    steps = 5 if smoke else max(1, int(len(ds) * epochs / (batch * accum)))
    print(f"[train] {len(ds)} clips, {steps} steps, batch {batch}x{accum}", flush=True)
    args = Seq2SeqTrainingArguments(
        output_dir=OUT + ("_smoke" if smoke else ""), per_device_train_batch_size=batch,
        gradient_accumulation_steps=accum, learning_rate=lr, warmup_steps=0 if smoke else min(200, steps // 10),
        max_steps=steps, lr_scheduler_type="linear", bf16=True, logging_steps=1 if smoke else 25,
        save_strategy="no", report_to=[], dataloader_num_workers=12, dataloader_persistent_workers=not smoke,
        remove_unused_columns=False, gradient_checkpointing=False, weight_decay=0.0)
    tr = Seq2SeqTrainer(model=model, args=args, train_dataset=ds,
                        data_collator=Collator(proc.tokenizer, model.config.decoder_start_token_id))
    t0 = time.time(); tr.train()
    print(f"[train] finished in {time.time() - t0:.0f}s", flush=True)
    if not smoke:
        model.config.use_cache = True
        model.save_pretrained(OUT); proc.save_pretrained(OUT)
        print("SAVED", OUT, flush=True)
    print("TRAIN DONE" if not smoke else "SMOKE OK", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=1.0)
    a = ap.parse_args()
    prep() if a.cmd == "prep" else train(a.smoke, a.batch, a.accum, a.lr, a.epochs)
