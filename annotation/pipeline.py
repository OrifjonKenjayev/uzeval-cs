"""
UzEval-CS v2 pipeline. Talks to a vLLM OpenAI-compatible server on localhost:8000.

Steps (each resumable; finished keys in --out are skipped):
  rewrite  --model M --out outputs2/rewrite_<tag>.jsonl
           clean Uzbek + clean Russian versions of each mixed sentence (improved prompt, few-shot)
  judge    --model M --out outputs2/judge.jsonl
           picks the best clean_uz / clean_ru among all rewrite_*.jsonl candidates
  qgen     --model M --out outputs2/questions.jsonl
           one Uzbek multiple-choice question per item (needs judge.jsonl)
  answer   --model M --tag T --out outputs2/answers_<tag>.jsonl
           answers every question on 3 variants of the passage: mixed / clean_uz / clean_ru
"""
import argparse, asyncio, glob, json, os, random, re
from openai import AsyncOpenAI

# ----------------------------------------------------------------------------- prompts
SYSTEM = "You are an expert linguist, a native speaker of Uzbek (including Tashkent colloquial speech) and fluent in Russian and English."

MARKERS = """uje -> endi / hozir (or drop it if it is only a filler; NOT "allaqachon" unless it really means "already")
prosta -> shunchaki | znachit -> demak | tipa -> go'yo / (drop if filler) | karoche/koroche -> xullas
vot -> mana / (drop if filler) | konechno -> albatta | naprimer -> masalan | voobshe -> umuman
srazu -> darhol / darrov | realno -> rostdan ham / chindan ham | davay -> qani / keling | daje -> hatto
chtobi/shtobi -> ...ish uchun / toki | pryam -> rosa / juda | takoy -> shunday | lyuboy -> har qanday
to yest -> ya'ni | potom -> keyin | dopustim -> aytaylik | v printsipe -> umuman olganda"""

FEWSHOT = [
    ("Nima qilmangki, uje bir-biriga, uje bir-biri bilan kelisha olmaydi.",
     "Nima qilsangiz ham, endi bir-biri bilan kelisha olmaydi.",
     "Что бы вы ни делали, они уже не могут договориться друг с другом."),
    ("Uje bu odam mazasi qochib battar anaqa boʻlgandan keyin hamma telefon qildi, gʻovur-gʻovur boʻlib ketdi.",
     "Bu odamning tobi qochib, ahvoli battar yomonlashgandan keyin hamma qo'ng'iroq qildi, g'ala-g'ovur bo'lib ketdi.",
     "Когда этому человеку стало плохо, а потом ещё хуже, все начали звонить, поднялся шум."),
    ("Agar shunaqa nima bo'lganda, o'shani organizovat qilsak bo'ladi, bo'lardi funding bo'lganda.",
     "Agar moliyalashtirish bo'lganida, uni tashkil qilsak bo'lar edi.",
     "Если бы было финансирование, мы могли бы это организовать."),
    ("Bonuslari ham bor, ovqatini ham yopib berasiz, projivaniye ham bor, karochi, bosh og'rimaydi.",
     "Bonuslari ham bor, ovqatini ham to'lab berasiz, yashash joyi ham bor, xullas, bosh og'rimaydi.",
     "Есть и бонусы, еду вы оплачиваете, проживание тоже есть, короче, голова не болит."),
    ("Prosta ular mestniy rinokda populyarniy bo'lgan-da, tushunyapsizmi?",
     "Shunchaki ular mahalliy bozorda mashhur bo'lgan-da, tushunyapsizmi?",
     "Просто они были популярны на местном рынке, понимаете?"),
    ("Televizor bu yoqqa ham udobstvo qilib olganman, chtobi misol yotib bemalol chill ko'rib o'tirish uchun.",
     "Televizorni bu yoqqa ham qulay qilib qo'yganman, yotib bemalol maza qilib ko'rish uchun.",
     "Телевизор я тоже поставил сюда для удобства, чтобы лёжа спокойно смотреть и отдыхать."),
]

REWRITE = """Below is one transcribed sentence of spontaneous speech from Uzbekistan. It mixes Uzbek with Russian
(Russian is often written in Latin letters with Uzbek-style spelling, e.g. "uje" = уже, "shtobi" = чтобы) and sometimes English.

Write two clean versions with EXACTLY the same meaning:
1. "clean_uz": natural, standard Uzbek (Latin script) as a native speaker would write it.
   - Replace EVERY Russian word AND every English word (funding, chill, tutor, hate/heyt, rent car...) with natural Uzbek.
   - Keep only loanwords that are normal everyday Uzbek (telefon, mashina, internet, kompyuter, televizor, video, biznes).
   - Colloquial discourse markers must become natural Uzbek, not literal dictionary words:
{markers}
   - Understand Tashkent colloquial words and idioms correctly (e.g. "mazasi qochib" = feeling unwell, "aya/ayam" = mother).
   - Remove stutters and repeated words, but do NOT add or drop any information.
2. "clean_ru": the same meaning in natural Russian (Cyrillic).

Examples:
{examples}

Sentence: <<<{text}>>>

Return ONLY a JSON object: {{"clean_uz": "...", "clean_ru": "..."}}"""

JUDGE = """Original sentence (spontaneous Uzbek speech mixed with Russian/English):
<<<{text}>>>

Candidate clean UZBEK versions:
{uz_cands}

Candidate clean RUSSIAN versions:
{ru_cands}

For each language choose the best candidate. A good candidate: (1) has exactly the same meaning as the original,
nothing added or lost; (2) is natural, fluent language; (3) for Uzbek: contains NO Russian or English words except
everyday Uzbek loanwords (telefon, mashina, internet...). Mark "ok": false if even the best one fails any criterion.

Return ONLY JSON: {{"best_uz": "<letter>", "uz_ok": true/false, "best_ru": "<letter>", "ru_ok": true/false}}"""

QGEN = """Here is a sentence of spontaneous Uzbek speech mixed with Russian/English, and its meaning in clean Uzbek.

Original: <<<{text}>>>
Meaning (clean Uzbek): <<<{clean_uz}>>>

Write ONE multiple-choice question IN UZBEK that tests whether a reader understood what the speaker says.
- The correct answer must depend on understanding the Russian/English words in the original (e.g. what they mean in context).
- Exactly one option is correct; the other three must be plausible but clearly wrong (e.g. a common misreading of a Russian word, or the opposite meaning).
- Do not copy the sentence's exact wording into the correct option; paraphrase it.
- All options in Uzbek, similar length.

Return ONLY JSON: {{"question": "...", "options": ["...", "...", "...", "..."], "answer": <1-4>}}"""

ANSWER = """Matn: {passage}

Savol: {question}
1) {o1}
2) {o2}
3) {o3}
4) {o4}

Faqat to'g'ri javob raqamini yozing (1, 2, 3 yoki 4)."""

# ----------------------------------------------------------------------------- helpers
def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []

def parse_json(text):
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None

def extra_body_for(model):
    m = model.lower()
    if "gpt-oss" in m:
        return {"reasoning_effort": "low"}
    if "qwen3" in m:
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {}

async def run_jobs(model, jobs, out, validate, max_tokens=1200, concurrency=48, label="", system=True):
    """jobs: list of (key, user_prompt, meta). validate(text, meta) -> dict or None."""
    done = {r["key"] for r in read_jsonl(out)}
    todo = [j for j in jobs if j[0] not in done]
    print(f"[{label}] {model}: {len(todo)} to do ({len(done)} done)", flush=True)
    if not todo:
        return
    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="local", timeout=600)
    sem, lock = asyncio.Semaphore(concurrency), asyncio.Lock()
    extra = extra_body_for(model)
    f = open(out, "a", encoding="utf-8")
    stats = {"ok": 0, "fail": 0}

    async def one(key, prompt, meta):
        async with sem:
            res, raw = None, ""
            for attempt in range(2):
                try:
                    r = await client.chat.completions.create(
                        model=model, messages=([{"role": "system", "content": SYSTEM}] if system else [])
                                               + [{"role": "user", "content": prompt}],
                        temperature=0.0 if attempt == 0 else 0.4, max_tokens=max_tokens, extra_body=extra)
                    raw = r.choices[0].message.content or ""
                    res = validate(raw, meta)
                    if res is not None:
                        break
                except Exception as e:
                    raw = f"ERROR: {e}"
            async with lock:
                f.write(json.dumps({"key": key, "model": model, "ok": res is not None, "result": res,
                                    "raw": None if res is not None else raw[:1500]}, ensure_ascii=False) + "\n")
                f.flush()
                stats["ok" if res is not None else "fail"] += 1
                n = stats["ok"] + stats["fail"]
                if n % 200 == 0:
                    print(f"  {n}/{len(todo)} ok={stats['ok']} fail={stats['fail']}", flush=True)

    await asyncio.gather(*(one(*j) for j in todo))
    f.close()
    print(f"DONE [{label}] {model}: ok={stats['ok']} fail={stats['fail']}", flush=True)

LETTERS = "ABCDEFGH"

def load_candidates(outdir):
    """uid -> {"uz": [..], "ru": [..]} from all rewrite files (deduplicated, stable order)"""
    cands = {}
    for p in sorted(glob.glob(os.path.join(outdir, "rewrite_*.jsonl"))):
        for r in read_jsonl(p):
            if not r["ok"]:
                continue
            c = cands.setdefault(r["key"], {"uz": [], "ru": []})
            for lang in ("uz", "ru"):
                t = r["result"][f"clean_{lang}"].strip()
                if t and t not in c[lang]:
                    c[lang].append(t)
    return cands

def load_refs(outdir):
    """uid -> chosen clean_uz/clean_ru (only where the judge says ok)"""
    cands = load_candidates(outdir)
    refs = {}
    for r in read_jsonl(os.path.join(outdir, "judge.jsonl")):
        if not r["ok"]:
            continue
        j, c = r["result"], cands.get(r["key"])
        if not c:
            continue
        refs[r["key"]] = {"clean_uz": c["uz"][LETTERS.index(j["best_uz"])] if j["uz_ok"] else None,
                          "clean_ru": c["ru"][LETTERS.index(j["best_ru"])] if j["ru_ok"] else None}
    return refs

# ----------------------------------------------------------------------------- steps
def step_rewrite(a, items):
    examples = "\n".join(f'Sentence: {o}\n{{"clean_uz": "{u}", "clean_ru": "{r}"}}' for o, u, r in FEWSHOT)
    def val(raw, meta):
        d = parse_json(raw)
        if d and isinstance(d.get("clean_uz"), str) and isinstance(d.get("clean_ru"), str) and d["clean_uz"].strip():
            return {"clean_uz": d["clean_uz"].strip(), "clean_ru": d["clean_ru"].strip()}
        return None
    jobs = [(x["uid"], REWRITE.format(markers=MARKERS, examples=examples, text=x["text"]), None) for x in items]
    return run_jobs(a.model, jobs, a.out, val, label="rewrite")

def step_judge(a, items):
    cands = load_candidates(a.outdir)
    jobs = []
    for x in items:
        c = cands.get(x["uid"])
        if not c or not c["uz"] or not c["ru"]:
            continue
        uz = "\n".join(f"{LETTERS[i]}) {t}" for i, t in enumerate(c["uz"]))
        ru = "\n".join(f"{LETTERS[i]}) {t}" for i, t in enumerate(c["ru"]))
        jobs.append((x["uid"], JUDGE.format(text=x["text"], uz_cands=uz, ru_cands=ru), (len(c["uz"]), len(c["ru"]))))
    def val(raw, meta):
        d = parse_json(raw)
        if not d:
            return None
        bu, br = str(d.get("best_uz", "")).strip()[:1].upper(), str(d.get("best_ru", "")).strip()[:1].upper()
        if bu not in LETTERS[:meta[0]] or br not in LETTERS[:meta[1]]:
            return None
        return {"best_uz": bu, "uz_ok": bool(d.get("uz_ok")), "best_ru": br, "ru_ok": bool(d.get("ru_ok"))}
    return run_jobs(a.model, jobs, a.out, val, max_tokens=300, label="judge")

def step_qgen(a, items):
    refs = load_refs(a.outdir)
    jobs = [(x["uid"], QGEN.format(text=x["text"], clean_uz=refs[x["uid"]]["clean_uz"]), x["uid"])
            for x in items if x["uid"] in refs and refs[x["uid"]]["clean_uz"]]
    def val(raw, uid):
        d = parse_json(raw)
        try:
            opts, ans = [str(o).strip() for o in d["options"]], int(d["answer"])
            q = str(d["question"]).strip()
        except Exception:
            return None
        if len(opts) != 4 or not 1 <= ans <= 4 or len(set(opts)) != 4 or not q:
            return None
        # shuffle options deterministically so the correct answer position is balanced
        rnd = random.Random(uid)
        order = list(range(4)); rnd.shuffle(order)
        return {"question": q, "options": [opts[i] for i in order], "answer": order.index(ans - 1) + 1}
    return run_jobs(a.model, jobs, a.out, val, max_tokens=600, label="qgen")

def step_answer(a, items):
    refs = load_refs(a.outdir)
    text = {x["uid"]: x["text"] for x in items}
    jobs = []
    for r in read_jsonl(os.path.join(a.outdir, "questions.jsonl")):
        if not r["ok"]:
            continue
        uid, q = r["key"], r["result"]
        variants = {"mixed": text.get(uid), "clean_uz": refs.get(uid, {}).get("clean_uz"),
                    "clean_ru": refs.get(uid, {}).get("clean_ru")}
        for v, passage in variants.items():
            if passage:
                o = q["options"]
                jobs.append((f"{uid}|{v}", ANSWER.format(passage=passage, question=q["question"],
                                                         o1=o[0], o2=o[1], o3=o[2], o4=o[3]), None))
    def val(raw, meta):
        m = re.search(r"[1-4]", raw or "")
        return {"pred": int(m.group(0))} if m else None
    return run_jobs(a.served or a.model, jobs, a.out, val, max_tokens=20, concurrency=64, label=f"answer:{a.tag}", system=False)

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["rewrite", "judge", "qgen", "answer"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--served", default=None, help="name to send as 'model' (e.g. a LoRA adapter name)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default="items.jsonl")
    ap.add_argument("--outdir", default="outputs2")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    items = read_jsonl(a.items)
    coro = {"rewrite": step_rewrite, "judge": step_judge, "qgen": step_qgen, "answer": step_answer}[a.step](a, items)
    asyncio.run(coro)

if __name__ == "__main__":
    main()
