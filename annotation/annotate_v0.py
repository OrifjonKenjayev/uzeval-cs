"""
UzEval-CS step 2: annotate each mined sentence with one LLM served by vLLM
(OpenAI-compatible server on localhost:8000).

For every sentence the model returns JSON:
  type          mixed | all_russian | loanwords_only | no_russian
  complete      true / false   (complete thought vs fragment/garbled)
  russian_words list of Russian words/phrases as written
  clean_uz      same meaning in clean standard Uzbek (Latin)
  clean_ru      same meaning in clean Russian (Cyrillic)

Usage: python process.py --model openai/gpt-oss-120b --out outputs/gptoss.jsonl
Resumable: already-done uids in --out are skipped.
"""
import argparse, asyncio, json, os, re
from openai import AsyncOpenAI

SYSTEM = "You are an expert linguist, a native speaker of Uzbek and fluent in Russian. You answer with JSON only."

PROMPT = """Below is one transcribed sentence of spontaneous speech from Uzbekistan (podcast / YouTube).
Uzbek is written in Latin script. Russian words are often ALSO written in Latin letters with informal Uzbek-style spelling,
e.g. "uje" = уже, "prosta" = просто, "shtobi" = чтобы, "xarasho" = хорошо, "tipa" = типа.

Sentence: <<<{text}>>>

Return ONLY a JSON object with exactly these keys:
- "type": one of
    "mixed"          = the sentence contains both Uzbek and Russian words/phrases (real code-switching),
    "all_russian"    = the sentence is entirely Russian,
    "loanwords_only" = the only Russian-origin words are established Uzbek loanwords that Uzbeks use as normal Uzbek words (e.g. mashina, kvartira, telefon, texnika),
    "no_russian"     = no Russian at all.
- "complete": true if it is a complete, understandable thought; false if it is a fragment, cut off, or garbled.
- "russian_words": list of the Russian (non-loanword) words or phrases exactly as they appear in the sentence.
- "clean_uz": the same meaning in natural, standard Uzbek (Latin script), with every Russian word replaced by an Uzbek equivalent. Keep the speaker's tone; do not add or remove information.
- "clean_ru": the same meaning in natural Russian (Cyrillic script).

Example output:
{{"type": "mixed", "complete": true, "russian_words": ["prosta"], "clean_uz": "Shunchaki siz o'rganib qolasiz.", "clean_ru": "Вы просто привыкаете."}}"""

TYPES = {"mixed", "all_russian", "loanwords_only", "no_russian"}

def extra_body_for(model):
    m = model.lower()
    if "gpt-oss" in m:
        return {"reasoning_effort": "low"}
    if "qwen3" in m:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {}

def parse(text):
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if d.get("type") not in TYPES or not isinstance(d.get("clean_uz"), str) or not isinstance(d.get("clean_ru"), str):
        return None
    d["complete"] = bool(d.get("complete"))
    d["russian_words"] = d.get("russian_words") or []
    return d

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", default="pilot.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=48)
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.input, encoding="utf-8")]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["uid"] for l in open(a.out, encoding="utf-8")}
    todo = [x for x in items if x["uid"] not in done]
    print(f"{a.model}: {len(todo)} to do ({len(done)} already done)", flush=True)

    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="local")
    sem = asyncio.Semaphore(a.concurrency)
    extra = extra_body_for(a.model)
    lock = asyncio.Lock()
    fout = open(a.out, "a", encoding="utf-8")
    stats = {"ok": 0, "fail": 0}

    async def one(x):
        async with sem:
            result, raw = None, ""
            for attempt in range(2):
                try:
                    r = await client.chat.completions.create(
                        model=a.model,
                        messages=[{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": PROMPT.format(text=x["text"])}],
                        temperature=0.0 if attempt == 0 else 0.3,
                        max_tokens=1500,
                        extra_body=extra,
                    )
                    raw = r.choices[0].message.content or ""
                    result = parse(raw)
                    if result:
                        break
                except Exception as e:
                    raw = f"ERROR: {e}"
            rec = {"uid": x["uid"], "model": a.model, "ok": result is not None,
                   "result": result, "raw": None if result else raw[:2000]}
            async with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
                stats["ok" if result else "fail"] += 1
                n = stats["ok"] + stats["fail"]
                if n % 100 == 0:
                    print(f"  {n}/{len(todo)}  ok={stats['ok']} fail={stats['fail']}", flush=True)

    await asyncio.gather(*(one(x) for x in todo))
    fout.close()
    print(f"DONE {a.model}: ok={stats['ok']} fail={stats['fail']}", flush=True)

if __name__ == "__main__":
    asyncio.run(main())
