import re
# Uzbek evidence: letters/apostrophes Russian translit never uses, plus very common Uzbek words/suffixes.
UZ_CHARS = re.compile(r"(o'|g'|oʻ|gʻ|o‘|g‘|\bq|q\b|[a-z]q[a-z])")
UZ_WORDS = set("""va bu u men sen siz biz ular bilan uchun keyin endi mana masalan lekin ham yo'q bor emas edi
qilib qildi qiladi bo'ladi bo'lsa bo'lgan nima nega qanday shunaqa unaqa bunaqa kerak deb dedi deydi
yaxshi juda katta kichik hamma hech narsa odam odamlar vaqt yil kun uy ish pul aka opa ona ota bitta ikkita""".split())
UZ_SUFFIX = re.compile(r"\b[a-z']{3,}(lar|larni|larga|larda|lardan|ning|ni|ga|da|dan|ingiz|imiz|yapti|yapman|moqda|gan|ib|sa|man|miz|di|dim|dik)\b")
def uz_score(text):
    t = text.lower()
    words = re.findall(r"[a-zʻʼ'‘’`]+", t)
    return len(UZ_CHARS.findall(t)) + sum(w in UZ_WORDS for w in words) + len(UZ_SUFFIX.findall(t))
