"""วิเคราะห์ผลหลาย run (จาก colab_finetune.ipynb) เป็นรายงาน markdown สำหรับเขียนบท Results

อ่าน runs/<name>_s<seed>/metrics.json + preds_<set>.jsonl แล้วสรุป:
  1. ตารางหลัก mean ± sd ข้าม seed (test / test_nocue / cases_it, โหมด ner และ deploy)
  2. แยกตามสัดส่วนภาษาไทยในเอกสาร (code-switching)
  3. F1 ต่อประเภทข้อมูล
  4. อัตราโดนตัวหลอกต่อชนิด
  5. ผลของการลบคำนำ (test -> test_nocue)
  6. paired bootstrap ระหว่าง encoder (จับคู่ seed เดียวกัน, สุ่มเอกสารซ้ำ)
  7. ablation freeze / unfreeze

ใช้:  .venv/Scripts/python ner/analyze_runs.py --runs runs_v2 --out reports/round1_results.md
พิมพ์เฉพาะตัวเลขสรุป ไม่อ่านเอกสารจริง (ข้อมูลทั้งหมดเป็นชุดสังเคราะห์)
"""
import argparse
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from labels import TYPES  # noqa: E402
from score import REQUIRED, counts  # noqa: E402

SETS = ["test", "test_nocue", "cases_it"]
NAMES = {"ft_xlmr": "XLM-R", "ft_phayathaibert": "PhayaThaiBERT", "ft_wangchanberta": "WangchanBERTa"}
MAIN = list(NAMES)


def get(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def ms(vals, nd=4):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}"
    return f"{st.mean(vals):.{nd}f} ± {st.stdev(vals):.{nd}f}"


def load(runs):
    out = defaultdict(dict)                       # name -> seed -> metrics
    for f in sorted(Path(runs).glob("*_s*/metrics.json")):
        m = re.match(r"(.+)_s(\d+)$", f.parent.name)
        out[m.group(1)][int(m.group(2))] = json.load(open(f, encoding="utf-8"))
    return out


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


# ---------------------------------------------------------------- bootstrap แบบ vectorized
def doc_arrays(docs, preds):
    """ต่อเอกสาร: tp, fp, fn (micro ทุกประเภท), จำนวน entity, entity ที่รั่ว"""
    rows = []
    for d, p in zip(docs, preds):
        c = counts(d, p)
        rows.append([sum(c[f"tp:{t}"] for t in TYPES), sum(c[f"fp:{t}"] for t in TYPES),
                     sum(c[f"fn:{t}"] for t in TYPES), c["ent"], c["ent_leak"]])
    return np.array(rows, dtype=np.float64)


def f1_of(a):
    tp, fp, fn = a[..., 0], a[..., 1], a[..., 2]
    return np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


def leak_of(a):
    return a[..., 4] / np.maximum(a[..., 3], 1)


def paired(A, B, n=2000, seed=0):
    """คืน (ΔF1, p ว่า A ไม่ได้ F1 สูงกว่า B, Δleak, p ว่า A ไม่ได้ leak ต่ำกว่า B)"""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(A), size=(n, len(A)))
    sa, sb = A[idx].sum(1), B[idx].sum(1)
    fa, fb = f1_of(sa), f1_of(sb)
    la, lb = leak_of(sa), leak_of(sb)
    tA, tB = A.sum(0), B.sum(0)
    return (float(f1_of(tA) - f1_of(tB)), float((fa <= fb).mean()),
            float(leak_of(tA) - leak_of(tB)), float((la >= lb).mean()))


# ---------------------------------------------------------------- รายงาน
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_v2")
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--out", default="reports/round1_results.md")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    R = load(a.runs)
    main_runs = [n for n in MAIN if n in R]
    L = []
    w = L.append

    w("# ผลการทดลองรอบ 1: fine-tune 3 encoder บนข้อมูลสังเคราะห์ไทยปนอังกฤษ\n")
    w(f"ที่มา: `{a.runs}/` ({sum(len(v) for v in R.values())} run). สร้างด้วย `ner/analyze_runs.py`\n")
    w("strict span F1 = ขอบและประเภทต้องตรงทุกตัวอักษร; leak = สัดส่วน entity ที่มีบางส่วนไม่ถูกปิด (ต่ำดี); "
      "trap = สัดส่วนตัวหลอก (ชื่อผลิตภัณฑ์, มาตรฐาน, CVE ฯลฯ) ที่ถูกปิดผิด (ต่ำดี)\n")

    # 1. ตารางหลัก
    w("## 1. ผลหลัก (mean ± sd ข้าม 3 seed)\n")
    for mode in ["ner", "deploy"]:
        w(f"**โหมด `{mode}`**" + (" (model อย่างเดียว ใช้เป็นผลหลัก)" if mode == "ner"
                                  else " (กระจายชื่อ + o_bias เลือกจาก dev)") + "\n")
        w("| Model | ชุด | F1 | P | R | leak ↓ | trap ↓ |")
        w("|---|---|---|---|---|---|---|")
        for s in SETS:
            for n in main_runs:
                rs = [m["results"][s][mode] for m in R[n].values() if s in m["results"]]
                w(f"| {NAMES[n]} | {s} | " + " | ".join(ms([get(r, p) for r in rs]) for p in
                  ["strict.micro.f1", "strict.micro.p", "strict.micro.r",
                   "redaction.entity_leak_rate", "traps.hit_rate"]) + " |")
        w("")
    w("เวลา train ต่อ run (T4, 3 epoch): " + ", ".join(
        f"{NAMES[n]} {st.mean(m['meta']['train_sec'] for m in R[n].values()) / 60:.1f} นาที" for n in main_runs) + "\n")
    w("o_bias ที่เลือกจาก dev ต่อ seed: " + "; ".join(
        f"{NAMES[n]} " + "/".join(str(R[n][k]['meta']['o_bias']) for k in sorted(R[n])) for n in main_runs) + "\n")
    w("dev F1 ต่อ seed (epoch ที่ดีที่สุด): " + "; ".join(
        f"{NAMES[n]} " + "/".join(f"{max(h['dev_f1'] for h in R[n][k]['meta']['history']):.4f}" for k in sorted(R[n]))
        for n in main_runs) + "\n")

    # 2. ภาษา
    w("## 2. แยกตามสัดส่วนอักษรไทยในเอกสาร (test, โหมด ner)\n")
    buckets = list(next(iter(R[main_runs[0]].values()))["results"]["test"]["ner"]["by_thai_share"])
    nd = {b: next(iter(R[main_runs[0]].values()))["results"]["test"]["ner"]["by_thai_share"][b]["n_docs"] for b in buckets}
    w("| Model | " + " | ".join(f"F1 {b} (n={nd[b]})" for b in buckets) + " | " +
      " | ".join(f"leak {b}" for b in buckets) + " |")
    w("|---|" + "---|" * (2 * len(buckets)))
    for n in main_runs:
        rs = [m["results"]["test"]["ner"]["by_thai_share"] for m in R[n].values()]
        w(f"| {NAMES[n]} | " + " | ".join(ms([r[b]["f1"] for r in rs]) for b in buckets) + " | " +
          " | ".join(ms([r[b]["entity_leak_rate"] for r in rs]) for b in buckets) + " |")
    w("\nth<40% = อังกฤษเป็นหลัก, th40-70% = ปนกันมาก, th>=70% = ไทยเป็นหลัก\n")

    # 3. ต่อประเภท
    w("## 3. F1 ต่อประเภท (test, โหมด ner, mean ข้าม seed)\n")
    w("| ประเภท | support | " + " | ".join(NAMES[n] for n in main_runs) + " | XLM-R P | XLM-R R |")
    w("|---|---|" + "---|" * (len(main_runs) + 2))
    for t in TYPES:
        pt = {n: [m["results"]["test"]["ner"]["strict"]["per_type"][t] for m in R[n].values()] for n in main_runs}
        sup = pt[main_runs[0]][0]["support"]
        if not sup:
            continue
        x = pt.get("ft_xlmr", pt[main_runs[0]])
        w(f"| {t} | {sup} | " + " | ".join(f"{st.mean(r['f1'] for r in pt[n]):.3f}" for n in main_runs) +
          f" | {st.mean(r['p'] for r in x):.3f} | {st.mean(r['r'] for r in x):.3f} |")
    w("")

    # 4. ตัวหลอก
    w("## 4. อัตราโดนตัวหลอกต่อชนิด (test, โหมด ner, mean ข้าม seed)\n")
    kinds = sorted(next(iter(R[main_runs[0]].values()))["results"]["test"]["ner"]["traps"]["per_kind"])
    w("| ชนิด | " + " | ".join(NAMES[n] for n in main_runs) + " |")
    w("|---|" + "---|" * len(main_runs))
    for k in kinds:
        w(f"| {k} | " + " | ".join(
            f"{st.mean(m['results']['test']['ner']['traps']['per_kind'].get(k, 0) for m in R[n].values()):.3f}"
            for n in main_runs) + " |")
    w("")

    # 5. ลบคำนำ
    w("## 5. ผลของการลบคำนำ (test → test_nocue, โหมด ner)\n")
    w("| Model | F1 test | F1 nocue | ΔF1 | ΔR | Δleak |")
    w("|---|---|---|---|---|---|")
    for n in main_runs:
        a_, b_ = [m["results"]["test"]["ner"] for m in R[n].values()], [m["results"]["test_nocue"]["ner"] for m in R[n].values()]
        f = lambda rs, p: st.mean(get(r, p) for r in rs)  # noqa: E731
        w(f"| {NAMES[n]} | {f(a_, 'strict.micro.f1'):.4f} | {f(b_, 'strict.micro.f1'):.4f} | "
          f"{f(b_, 'strict.micro.f1') - f(a_, 'strict.micro.f1'):+.4f} | "
          f"{f(b_, 'strict.micro.r') - f(a_, 'strict.micro.r'):+.4f} | "
          f"{f(b_, 'redaction.entity_leak_rate') - f(a_, 'redaction.entity_leak_rate'):+.4f} |")
    if "ft_xlmr" in R:
        w("\nXLM-R: recall ต่อประเภท test → test_nocue (ประเภทที่ลดมากสุด)\n")
        w("| ประเภท | R test | R nocue | Δ |")
        w("|---|---|---|---|")
        rows = []
        for t in TYPES:
            ra = [m["results"]["test"]["ner"]["strict"]["per_type"][t]["r"] for m in R["ft_xlmr"].values()]
            rb = [m["results"]["test_nocue"]["ner"]["strict"]["per_type"][t]["r"] for m in R["ft_xlmr"].values()]
            if next(iter(R["ft_xlmr"].values()))["results"]["test"]["ner"]["strict"]["per_type"][t]["support"]:
                rows.append((st.mean(rb) - st.mean(ra), t, st.mean(ra), st.mean(rb)))
        for d, t, x, y in sorted(rows)[:6]:
            w(f"| {t} | {x:.3f} | {y:.3f} | {d:+.3f} |")
    w("")

    # 6. bootstrap
    w(f"## 6. Paired bootstrap (test, โหมด ner, สุ่มเอกสารซ้ำ {a.boot} รอบ, จับคู่ seed เดียวกัน)\n")
    w("p = สัดส่วนรอบสุ่มที่ A ไม่ดีกว่า B (ทางเดียว); p < 0.05 = ต่างอย่างมีนัยสำคัญ\n")
    docs = {s: load_jsonl(f"{a.data}/{s}.jsonl") for s in ["test", "test_nocue"]}
    arr = {}
    for n in main_runs:
        for sd in R[n]:
            for s in docs:
                pr = {x["id"]: x["ner"] for x in load_jsonl(f"{a.runs}/{n}_s{sd}/preds_{s}.jsonl")}
                arr[n, sd, s] = doc_arrays(docs[s], [pr[d["id"]] for d in docs[s]])
    w("| ชุด | A vs B | seed | ΔF1 | p(F1) | Δleak | p(leak) |")
    w("|---|---|---|---|---|---|---|")
    pairs = [(x, y) for i, x in enumerate(main_runs) for y in main_runs[i + 1:]]
    for s in docs:
        for x, y in pairs:
            for sd in sorted(set(R[x]) & set(R[y])):
                df, pf, dl, pl = paired(arr[x, sd, s], arr[y, sd, s], a.boot, sd)
                w(f"| {s} | {NAMES[x]} vs {NAMES[y]} | {sd} | {df:+.4f} | {pf:.3f} | {dl:+.4f} | {pl:.3f} |")
    w("")

    # 7. freeze
    abl = [n for n in R if n.startswith("ft_xlmr_")]
    if abl:
        w("## 7. Ablation: freeze / unfreeze (XLM-R seed 1)\n")
        w("| แบบ | parameter ที่ train | train (นาที) | F1 test (ner) | leak test (ner) | F1 test_nocue (ner) |")
        w("|---|---|---|---|---|---|")
        for n in ["ft_xlmr_feature", "ft_xlmr_top", "ft_xlmr"]:
            if n in R and 1 in R[n]:
                m = R[n][1]
                w(f"| {m['meta']['cfg']['mode']} | {m['meta']['trainable_params'] / 1e6:.2f}M | "
                  f"{m['meta']['train_sec'] / 60:.1f} | {m['results']['test']['ner']['strict']['micro']['f1']:.4f} | "
                  f"{m['results']['test']['ner']['redaction']['entity_leak_rate']:.4f} | "
                  f"{m['results']['test_nocue']['ner']['strict']['micro']['f1']:.4f} |")
        w("")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print("->", a.out)


if __name__ == "__main__":
    main()
