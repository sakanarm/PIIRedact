"""ตารางสำหรับ paper: วัดใหม่จาก preds ที่มีในเครื่องด้วยป้ายรอบ 2 (data/synth_v2)

- F1 ต่อประเภท (P/R/F1) ต่อ model
- F1 และ leak แยกตามสัดส่วนอักษรไทย
- leak ของโหมด deploy พร้อม bootstrap 95% CI (รวมทุก seed แบบ mean ของค่าจุด, CI ของ seed 1)
- ขอบเขต DOC_ID ในเฉลยสังเคราะห์: กี่ span ที่มีคำนำ "เลขที่" ติดมา (ขัดกับคู่มือ)

ใช้:  .venv/Scripts/python ner/paper_tables.py --out reports/paper_tables.md
ข้อมูลสังเคราะห์เท่านั้น (ไม่แตะ data/real)
"""
import argparse
import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import TYPES  # noqa: E402
from score import BUCKETS, bootstrap_ci, counts, score, thai_share  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

RUNS = {
    "WangchanBERTa": ("runs_v2", "ft_wangchanberta_s{}"),
    "PhayaThaiBERT": ("runs_v2", "ft_phayathaibert_s{}"),
    "XLM-R": ("runs_v2", "ft_xlmr_s{}"),
    "XLM-R + cue-drop": ("runs_v3", "ft2_xlmr_cue_s{}"),
}
SEEDS = (1, 2, 3)
DOCID_CUE = re.compile(r"^(สัญญา|ใบสั่งซื้อ|ใบเสนอราคา|หนังสือ|ประกาศ|โครงการ)?\s*(เลขที่|เลขที่สัญญา|No\.?|Ref\.?|ที่)\s*", re.I)


def load(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


BAD = []


def preds(run, s, docs, mode):
    p = run / f"preds_{s}.jsonl"
    if not p.exists():
        return None
    # โฟลเดอร์ต้องเป็น seed ตามชื่อจริง (พบ runs_v2/ft_xlmr_s3 ในเครื่องเป็นสำเนาของ seed 2)
    meta = json.load(open(run / "metrics.json", encoding="utf-8"))["meta"]
    if f"_s{meta['seed']}" != run.name[run.name.rfind("_s"):]:
        if run.name not in BAD:
            BAD.append(run.name)
            print(f"ข้าม {run}: metadata seed={meta['seed']} ไม่ตรงชื่อโฟลเดอร์", file=sys.stderr)
        return None
    by = {r["id"]: r for r in load(p)}
    if any(d["id"] not in by for d in docs):
        return None
    return [[tuple(x[:3]) for x in by[d["id"]][mode]] for d in docs]


def ms(xs, nd=3):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    if len(xs) == 1:
        return f"{xs[0]:.{nd}f}"
    return f"{st.mean(xs):.{nd}f} ± {st.stdev(xs):.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synth_v2")
    ap.add_argument("--out", default="reports/paper_tables.md")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    test = load(Path(a.data) / "test.jsonl")
    nocue = load(Path(a.data) / "test_nocue.jsonl")

    L = ["# ตารางสำหรับ paper (วัดใหม่ด้วยป้ายรอบ 2)", "",
         f"สร้างด้วย `ner/paper_tables.py` จาก preds ในเครื่อง ป้ายจาก `{a.data}` ค่า = mean ± sd ข้าม seed", ""]
    S = {}
    for name, (root, pat) in RUNS.items():
        for seed in SEEDS:
            run = Path(root) / pat.format(seed)
            for mode in ("ner", "deploy"):
                p = preds(run, "test", test, mode)
                if p is None:
                    continue
                S.setdefault((name, mode), []).append((seed, score(test, p), p))
    have = {k: [x[0] for x in v] for k, v in S.items()}
    if BAD:
        L += ["**ข้าม run ที่ seed ใน metadata ไม่ตรงชื่อโฟลเดอร์:** " + ", ".join(BAD), ""]
    L += ["seed ที่มี: " + "; ".join(f"{k[0]}/{k[1]} {v}" for k, v in have.items()), ""]

    # 1. ภาพรวม
    L += ["## 1. ภาพรวมบน test", "", "| Model | mode | F1 | P | R | leak | trap |", "|---|---|---|---|---|---|---|"]
    for (name, mode), xs in S.items():
        g = lambda f: ms([f(sc) for _, sc, _ in xs])  # noqa: E731
        L.append(f"| {name} | {mode} | {g(lambda s: s['strict']['micro']['f1'])} | {g(lambda s: s['strict']['micro']['p'])} | "
                 f"{g(lambda s: s['strict']['micro']['r'])} | {g(lambda s: s['redaction']['entity_leak_rate'])} | "
                 f"{g(lambda s: s['traps']['hit_rate'])} |")

    # 2. ตามสัดส่วนภาษาไทย
    L += ["", "## 2. แยกตามสัดส่วนอักษรไทย (test, โหมด ner)", ""]
    nb = {b: sum(lo <= thai_share(d['text']) < hi for d in test) for b, lo, hi in BUCKETS}
    L += ["| Model | " + " | ".join(f"F1 {b} (n={nb[b]})" for b, _, _ in BUCKETS) + " | "
          + " | ".join(f"leak {b}" for b, _, _ in BUCKETS) + " |", "|---" * 7 + "|"]
    for (name, mode), xs in S.items():
        if mode != "ner":
            continue
        f1 = [ms([sc["by_thai_share"][b]["f1"] for _, sc, _ in xs]) for b, _, _ in BUCKETS]
        lk = [ms([sc["by_thai_share"][b]["entity_leak_rate"] for _, sc, _ in xs], 4) for b, _, _ in BUCKETS]
        L.append(f"| {name} | " + " | ".join(f1 + lk) + " |")

    # 3. ต่อประเภท
    sup = Counter(t for d in test for _, _, t, _ in d["spans"])
    L += ["", "## 3. ต่อประเภท (test, โหมด ner, F1 mean ข้าม seed; P/R ของ XLM-R + cue-drop)", ""]
    names = [n for n in RUNS if (n, "ner") in S]
    L += ["| ประเภท | support | " + " | ".join(names) + " | P (cue-drop) | R (cue-drop) |", "|---" * (len(names) + 4) + "|"]
    for t in TYPES:
        row = [f"{st.mean([sc['strict']['per_type'][t]['f1'] for _, sc, _ in S[(n, 'ner')]]):.3f}" for n in names]
        cd = S.get(("XLM-R + cue-drop", "ner"), [])
        p_ = f"{st.mean([sc['strict']['per_type'][t]['p'] for _, sc, _ in cd]):.3f}" if cd else "–"
        r_ = f"{st.mean([sc['strict']['per_type'][t]['r'] for _, sc, _ in cd]):.3f}" if cd else "–"
        L.append(f"| {t} | {sup[t]} | " + " | ".join(row) + f" | {p_} | {r_} |")

    # 4. CI ของ leak
    L += ["", f"## 4. entity leak rate พร้อม bootstrap 95% CI (สุ่มเอกสาร {a.boot} รอบ)", "",
          "| Model | mode | ชุด | seed | leak | 95% CI | F1 | 95% CI |", "|---|---|---|---|---|---|---|---|"]
    for name in ("XLM-R", "XLM-R + cue-drop"):
        root, pat = RUNS[name]
        for mode in ("ner", "deploy"):
            for sname, docs in (("test", test), ("test_nocue", nocue)):
                for seed in SEEDS:
                    p = preds(Path(root) / pat.format(seed), sname, docs, mode)
                    if p is None:
                        continue
                    pd = [counts(d, x) for d, x in zip(docs, p)]
                    lk = bootstrap_ci(pd, "redaction.entity_leak_rate", n=a.boot)
                    f1 = bootstrap_ci(pd, "strict.micro.f1", n=a.boot)
                    L.append(f"| {name} | {mode} | {sname} | {seed} | {lk[0]:.4f} | [{lk[1]:.4f}, {lk[2]:.4f}] | "
                             f"{f1[0]:.4f} | [{f1[1]:.4f}, {f1[2]:.4f}] |")

    # 5. DOC_ID ที่มีคำนำติดมา
    did = [d["text"][s:e] for d in test for s, e, t, _ in d["spans"] if t == "DOC_ID"]
    cue = [x for x in did if DOCID_CUE.match(x) and DOCID_CUE.match(x).end() > 0]
    heads = Counter(DOCID_CUE.match(x).group(0).strip() for x in cue)
    L += ["", "## 5. ขอบเขต DOC_ID ในเฉลยสังเคราะห์ (test)", "",
          f"DOC_ID ทั้งหมด {len(did)} span, มีคำนำติดอยู่ในช่วง {len(cue)} span ({len(cue) / max(len(did), 1):.1%})",
          "", "คำนำที่พบ: " + ", ".join(f"`{k}` {v}" for k, v in heads.most_common(10))]
    if (("XLM-R + cue-drop", "ner") in S):
        # ถ้าตัดคำนำออกจากทั้งเฉลยและคำทำนาย F1 ของ DOC_ID เปลี่ยนเท่าไร
        def strip(text, s, e):
            m = DOCID_CUE.match(text[s:e])
            return (s + m.end(), e) if m and m.end() > 0 and s + m.end() < e else (s, e)
        def fix_docs(docs):
            out = []
            for d in docs:
                d2 = dict(d)
                d2["spans"] = [[*strip(d["text"], s, e), t, i] if t == "DOC_ID" else [s, e, t, i]
                               for s, e, t, i in d["spans"]]
                out.append(d2)
            return out
        tf = fix_docs(test)
        vals0, vals1 = [], []
        for seed, sc, p in S[("XLM-R + cue-drop", "ner")]:
            p2 = [[(*strip(d["text"], s, e), t) if t == "DOC_ID" else (s, e, t) for s, e, t in x] for d, x in zip(test, p)]
            vals0.append(sc["strict"]["per_type"]["DOC_ID"])
            vals1.append(score(tf, p2, by_bucket=False)["strict"]["per_type"]["DOC_ID"])
        L += ["", "XLM-R + cue-drop DOC_ID (ner) ก่อน/หลังตัดคำนำทั้งสองฝั่ง: "
              f"P {st.mean(v['p'] for v in vals0):.3f} → {st.mean(v['p'] for v in vals1):.3f}, "
              f"R {st.mean(v['r'] for v in vals0):.3f} → {st.mean(v['r'] for v in vals1):.3f}, "
              f"F1 {st.mean(v['f1'] for v in vals0):.3f} → {st.mean(v['f1'] for v in vals1):.3f}"]

    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("->", a.out)


if __name__ == "__main__":
    main()
