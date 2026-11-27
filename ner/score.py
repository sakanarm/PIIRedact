"""ตัววัดผลของงาน: span F1 แบบตรงขอบ + ตัววัดเชิงการปิดข้อมูล (รั่วระดับ entity, ตัวหลอก)

ใช้ได้กับทุกระบบ (NER ของเรา, baseline, LLM) ขอแค่ส่ง preds เป็น [(start, end, TYPE)] ต่อเอกสาร

doc ต้องมี:  text, spans [[s, e, TYPE, eid]]   อาจมี: negs [[s, e, KIND]], ignore [[s, e]]
  ignore = ช่วงที่จะปิดหรือไม่ปิดก็ได้ (เช่นชื่อผู้ขายใน cases_it) ช่วงทำนายที่อยู่ในนี้ทั้งช่วงจะถูกตัดทิ้งก่อนวัด
"""
import random
from collections import Counter, defaultdict

from labels import OPTIONAL_TYPES, TYPES

REQUIRED = [t for t in TYPES if t not in OPTIONAL_TYPES]


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "support": tp + fn}


def _mask(n, spans):
    m = bytearray(n)
    for s, e, *_ in spans:
        m[s:e] = b"\x01" * (e - s)
    return m


def thai_share(text):
    th = sum(1 for c in text if "฀" <= c <= "๿")
    en = sum(1 for c in text if c.isascii() and c.isalpha())
    return th / (th + en) if th + en else 0.0


def counts(doc, pred):
    """นับค่าดิบของเอกสารเดียว (ใช้รวมผล และใช้ bootstrap)"""
    text = doc["text"]
    n = len(text)
    ign = doc.get("ignore", [])
    pred = [tuple(p[:3]) for p in pred if not any(a <= p[0] and p[1] <= b for a, b in ign)]
    gold = [(s, e, t, eid) for s, e, t, eid in doc["spans"] if t in TYPES]
    c = Counter()
    gs = {(s, e, t) for s, e, t, _ in gold}
    ps = set(pred)
    for t in TYPES:
        g_t = {x for x in gs if x[2] == t}
        p_t = {x for x in ps if x[2] == t}
        c[f"tp:{t}"] += len(g_t & p_t)
        c[f"fp:{t}"] += len(p_t - g_t)
        c[f"fn:{t}"] += len(g_t - p_t)
    pm = _mask(n, pred)
    allowed = _mask(n, gold)
    for a, b in ign:
        allowed[a:b] = b"\x01" * (b - a)
    ents = defaultdict(lambda: True)
    for s, e, t, eid in gold:
        ok = all(pm[s:e])
        c[f"cov:{t}"] += ok
        c[f"tot:{t}"] += 1
        if t in REQUIRED:
            ents[eid] = ents[eid] and ok
    c["ent"] += len(ents)
    c["ent_leak"] += sum(1 for v in ents.values() if not v)
    c["doc_clean"] += all(ents.values())
    c["docs"] += 1
    for i in range(n):
        if pm[i] and not text[i].isspace():
            c["pchar"] += 1
            c["pchar_ok"] += allowed[i]
    for s, e, k in doc.get("negs", []):
        c[f"neg:{k}"] += 1
        c[f"neghit:{k}"] += any(pm[s:e])
    return c


def summarize(c):
    per_type = {t: _prf(c[f"tp:{t}"], c[f"fp:{t}"], c[f"fn:{t}"]) for t in TYPES}
    for t in TYPES:
        per_type[t]["coverage"] = c[f"cov:{t}"] / c[f"tot:{t}"] if c[f"tot:{t}"] else None

    def micro(types):
        return _prf(*(sum(c[f"{k}:{t}"] for t in types) for k in ("tp", "fp", "fn")))

    kinds = sorted({k.split(":", 1)[1] for k in c if k.startswith("neg:")})
    neg_n = sum(c[f"neg:{k}"] for k in kinds)
    req_tot = sum(c[f"tot:{t}"] for t in REQUIRED)
    return {
        "n_docs": c["docs"],
        "strict": {"micro": micro(TYPES), "micro_required": micro(REQUIRED), "per_type": per_type},
        "redaction": {
            "mention_recall": sum(c[f"cov:{t}"] for t in REQUIRED) / req_tot if req_tot else None,
            "entity_leak_rate": c["ent_leak"] / c["ent"] if c["ent"] else None,
            "doc_leak_free": c["doc_clean"] / c["docs"] if c["docs"] else None,
            "char_precision": c["pchar_ok"] / c["pchar"] if c["pchar"] else None,
        },
        "traps": {"n": neg_n,
                  "hit_rate": sum(c[f"neghit:{k}"] for k in kinds) / neg_n if neg_n else None,
                  "per_kind": {k: c[f"neghit:{k}"] / c[f"neg:{k}"] for k in kinds}},
    }


BUCKETS = [("th<40%", 0.0, 0.4), ("th40-70%", 0.4, 0.7), ("th>=70%", 0.7, 1.01)]


def score(docs, preds, by_bucket=True):
    per_doc = [counts(d, p) for d, p in zip(docs, preds)]
    out = summarize(sum(per_doc, Counter()))
    if by_bucket:
        out["by_thai_share"] = {}
        for name, lo, hi in BUCKETS:
            idx = [i for i, d in enumerate(docs) if lo <= thai_share(d["text"]) < hi]
            if idx:
                s = summarize(sum((per_doc[i] for i in idx), Counter()))
                out["by_thai_share"][name] = {"n_docs": len(idx), "f1": s["strict"]["micro"]["f1"],
                                              "entity_leak_rate": s["redaction"]["entity_leak_rate"]}
    return out


# ---------------------------------------------------------------- สถิติ
def metric_fn(path):
    """เช่น 'strict.micro.f1' หรือ 'redaction.entity_leak_rate'"""
    keys = path.split(".")

    def f(summary):
        v = summary
        for k in keys:
            v = v[k]
        return v
    return f


def bootstrap_ci(per_doc, path, n=1000, seed=0, alpha=0.05):
    """per_doc = [counts(...)] ; คืน (ค่าจริง, ล่าง, บน) โดยสุ่มเอกสารซ้ำ"""
    f = metric_fn(path)
    rng = random.Random(seed)
    k = len(per_doc)
    vals = sorted(f(summarize(sum((per_doc[rng.randrange(k)] for _ in range(k)), Counter()))) for _ in range(n))
    return f(summarize(sum(per_doc, Counter()))), vals[int(n * alpha / 2)], vals[int(n * (1 - alpha / 2)) - 1]


def paired_bootstrap(per_doc_a, per_doc_b, path, n=1000, seed=0, higher_is_better=True):
    """p-value ทางเดียวว่า A ดีกว่า B จริง (สัดส่วนรอบสุ่มที่ A ไม่ดีกว่า B)"""
    f = metric_fn(path)
    rng = random.Random(seed)
    k = len(per_doc_a)
    worse = 0
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        a = f(summarize(sum((per_doc_a[i] for i in idx), Counter())))
        b = f(summarize(sum((per_doc_b[i] for i in idx), Counter())))
        worse += (a <= b) if higher_is_better else (a >= b)
    return worse / n
