import re

try:
    import emoji
    def strip_emoji(s: str) -> str:
        return emoji.replace_emoji(s, replace=" ")
except Exception:
    def strip_emoji(s: str) -> str:
        return s

ID_STOPWORDS = {
    "yang","dan","di","ke","dari","untuk","pada","dengan","atau","itu","ini","karena",
    "sudah","belum","lagi","agar","biar","bisa","tidak","tak","gak","nggak","ga","iya",
    "saja","aja","kok","dong","lah","pun","nya","kamu","anda","saya","aku","mereka",
    "kami","kita","dia","ia","sebagai","ada","jadi","sering","sangat","lebih","kurang"
}

SLANG_MAP = {
    "gak":"tidak","ga":"tidak","nggak":"tidak","enggak":"tidak","gk":"tidak",
    "ngga":"tidak","tdk":"tidak","bgt":"banget","bgtu":"begitu","bgtan":"bangetan",
    "aja":"saja","bikin":"membuat","udh":"sudah","sdh":"sudah","blm":"belum",
    "yg":"yang","tp":"tapi","tpi":"tapi","krn":"karena","dr":"dari","trs":"terus",
    "sm":"sama","gmn":"gimana","gimana":"bagaimana","lbh":"lebih"
}

def normalize_repetition(text: str, max_repeat: int = 2) -> str:
    # "baguuuusss" -> "baguus"
    return re.sub(r"(.)\1{%d,}" % (max_repeat,), r"\1" * max_repeat, text)

def preproc_for_tfidf(text: str) -> str:
    """
    Preprocessor string->string untuk TfidfVectorizer.
    Pastikan nama fungsinya tidak diubah agar kompatibel dengan model tersimpan.
    """
    s = str(text).lower()
    s = strip_emoji(s)
    s = re.sub(r"http\S+|www\.\S+", " ", s)  # URL
    s = re.sub(r"[@#]\w+", " ", s)           # mention/hashtag
    s = re.sub(r"[^a-z0-9\s]", " ", s)       # non-alnum
    s = normalize_repetition(s, max_repeat=2)
    toks = s.split()
    toks = [SLANG_MAP.get(t, t) for t in toks]
    toks = [t for t in toks if t not in ID_STOPWORDS and len(t) > 1]
    return " ".join(toks)

def map_score_to_label(score: int) -> str:
    # 1-2 = negatif, 3 = netral, 4-5 = positif
    try:
        sc = int(score)
    except Exception:
        return "netral"
    if sc <= 2: return "negatif"
    if sc == 3: return "netral"
    return "positif"
