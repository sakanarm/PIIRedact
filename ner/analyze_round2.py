"""วิเคราะห์ ablation รอบ 2 (colab_round2.ipynb) เป็นรายงาน markdown

คำนวณใหม่จาก preds_<set>.jsonl เทียบกับป้ายใน --data (ไม่ใช้ตัวเลขใน metrics.json) จึง:
  - ใส่กฎหลัง NER (drop_public_ids) ให้ทุก run ได้โดยไม่ต้อง train ใหม่
  - วัด run รอบ 1 (runs_v2) ด้วยป้าย test ที่แก้แล้ว (อัตรา MA% เป็น PRICE) เป็นแถวอ้างอิง

ชื่อ run รอบ 2: ft2_<model>_<config>_s<seed>  config = base / cue / pub / cuepub
ใช้:  .venv/Scripts/python ner/analyze_round2.py --runs runs_v3 --ref runs_v2 --out reports/round2_results.md
ข้อมูลทั้งหมดเป็นชุดสังเคราะห์ พิมพ์เฉพาะตัวเลขสรุป
"""
import argparse
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_runs import doc_arrays, ms, paired  # noqa: E402
from postprocess import drop_public_ids  # noqa: E402
from score import score  # noqa: E402

SETS = ["test", "test_nocue", "cases_it", "dev"]
MODELS = {"xlmr": "XLM-R", "phayathaibert": "PhayaThaiBERT", "wangchanberta": "WangchanBERTa"}
CONFIGS = {"base": "baseline", "cue": "+ cue-drop", "pub": "+ public-ID negs", "cuepub": "+ ทั้งสอง"}
MODES = ["ner", "ner+rule", "deploy", "deploy+rule"]


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def preds_of(run, s, docs):
    """คืน {mode: preds} เรียงตาม docs; None ถ้าไม่มีไฟล์"""
    p = run / f"preds_{s}.jsonl"
    if not p.exists():
        return None
    by_id = {r["id"]: r for r in load_jsonl(p)}
    if any(d["id"] not in by_id for d in docs):
        return None
    out = {}
    for mode in MODES:
        src = mode.replace("+rule", "")
        raw = [[tuple(x[:3]) for x in by_id[d["id"]][src]] for d in docs]
        out[mode] = [drop_public_ids(d["text"], r) for d, r in zip(docs, raw)] if "+rule" in mode else raw
    return out


def collect(runs_dir, pattern, data):
    """{(model, config): {seed: {set: {mode: (score, doc_arrays)}}}} + meta"""
    R, META = defaultdict(dict), defaultdict(dict)
    for mf in sorted(Path(runs_dir).glob("*_s*/metrics.json")):
        m = re.fullmatch(pattern, mf.parent.name)
        if not m:
            continue
        key, seed = (m.group("model"), m.groupdict().get("cfg") or "round1"), int(m.group("seed"))
        res = {}
        for s, docs in data.items():
            P = preds_of(mf.parent, s, docs)
            if P:
                res[s] = {mode: (score(docs, p, by_bucket=False), doc_arrays(docs, p), ma_recall(docs, p))
                          for mode, p in P.items()}
        R[key][seed] = res
        META[key][seed] = json.load(open(mf, encoding="utf-8"))["meta"]
    return R, META


def ma_recall(docs, preds):
    """recall แบบตรงขอบของอัตราค่า MA% (135 จุดใน test ที่แก้ป้ายจาก PCT เป็น PRICE)"""
    gold = [(i, s, e) for i, d in enumerate(docs) for s, e, t, eid in d["spans"] if eid == "ma"]
    if not gold:
        return None
    ps = [{(x[0], x[1]) for x in p if x[2] == "PRICE"} for p in preds]
    return sum((s, e) in ps[i] for i, s, e in gold) / len(gold)


def g(sc, path):
    try:
        for k in path.split("."):
            sc = sc[k]
    except (KeyError, TypeError):
        return None
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_v3")
    ap.add_argument("--ref", default="runs_v2", help="run รอบ 1 (วัดใหม่ด้วยป้ายที่แก้แล้ว)")
    ap.add_argument("--data", default="data/synth_v2")
    ap.add_argument("--out", default="reports/round2_results.md")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    data = {s: load_jsonl(f"{a.data}/{s}.jsonl") for s in SETS if Path(f"{a.data}/{s}.jsonl").exists()}
    R, META = collect(a.runs, r"ft2_(?P<model>[a-z]+)_(?P<cfg>[a-z]+)_s(?P<seed>\d+)", data)
    if a.ref and Path(a.ref).exists():
        R1, M1 = collect(a.ref, r"ft_(?P<model>[a-z]+)_s(?P<seed>\d+)", {k: v for k, v in data.items() if k != "dev"})
        R.update(R1)
        META.update(M1)
    keys = [(m, c) for m in MODELS for c in ["round1", *CONFIGS] if (m, c) in R]
    label = lambda k: f"{MODELS[k[0]]} {CONFIGS.get(k[1], 'รอบ 1 (อ้างอิง)')}"
    L = []
    w = L.append

    w("# ผลการทดลองรอบ 2: ablation เทคนิค (cue-drop, public-ID negatives, กฎรหัสสาธารณะ)\n")
    w(f"ที่มา: `{a.runs}/` + แถวอ้างอิงรอบ 1 จาก `{a.ref}/` ({sum(len(v) for v in R.values())} run) "
      f"วัดใหม่จาก preds กับป้ายใน `{a.data}` สร้างด้วย `ner/analyze_round2.py`\n")
    w("ทุกตัวเลข = mean ± sd ข้าม seed. F1 = strict span F1; leak = สัดส่วน entity ที่รั่ว (ต่ำดี); "
      "CVE = สัดส่วน CVE ที่ถูกปิดผิด (CVE ไม่เคยอยู่ใน train ทุก config); MA% R = recall ของอัตราค่า MA "
      "(PRICE ที่ไม่มีแม่แบบใน train); `+rule` = ตัด span ที่อยู่ภายในรหัสสาธารณะ (ทั้งก้อนหรือบางส่วน)\n")
    w("แถวรอบ 1 ใช้ train/dev ชุดเดิม (dev อิ่มตัว) จึงเทียบได้เฉพาะ test; ป้าย test แก้ 135 จุด (MA% เป็น PRICE) แต่รอบ 1 train ด้วยป้ายเก่า (MA% = ตัวหลอก PCT) ดังนั้น MA% R ของแถวรอบ 1 บอกแค่ว่า model ไม่ทำตามป้ายเก่า ไม่ใช่ความสามารถ\n")

    # 1. ตารางหลัก
    w("## 1. ตารางหลัก (โหมด ner = model ล้วน)\n")
    w("| Model / config | n | F1 test | leak test | F1 test_nocue | leak test_nocue | F1 cases_it | CVE ↓ | MA% R | "
      "CVE +rule | F1 test +rule |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        S = R[k]
        col = lambda s, mode, path: ms([g(S[x][s][mode][0], path) for x in S if s in S[x]])
        w(f"| {label(k)} | {len(S)} | {col('test', 'ner', 'strict.micro.f1')} | "
          f"{col('test', 'ner', 'redaction.entity_leak_rate')} | {col('test_nocue', 'ner', 'strict.micro.f1')} | "
          f"{col('test_nocue', 'ner', 'redaction.entity_leak_rate')} | {col('cases_it', 'ner', 'strict.micro.f1')} | "
          f"{col('test', 'ner', 'traps.per_kind.CVE')} | "
          f"{ms([S[x]['test']['ner'][2] for x in S if 'test' in S[x]], 3)} | "
          f"{col('test', 'ner+rule', 'traps.per_kind.CVE')} | {col('test', 'ner+rule', 'strict.micro.f1')} |")
    w("")

    w("## 2. โหมด deploy (กระจายชื่อ + o_bias ที่เลือกจาก dev) และการเลือกจาก dev\n")
    w("| Model / config | F1 test | leak test | leak test_nocue | F1 dev | best epoch | o_bias |")
    w("|---|---|---|---|---|---|---|")
    for k in keys:
        S, M = R[k], META[k]
        col = lambda s, mode, path: ms([g(S[x][s][mode][0], path) for x in S if s in S[x]])
        dev = col("dev", "ner", "strict.micro.f1") if k[1] != "round1" else "(dev เก่า)"
        w(f"| {label(k)} | {col('test', 'deploy+rule', 'strict.micro.f1')} | "
          f"{col('test', 'deploy+rule', 'redaction.entity_leak_rate')} | "
          f"{col('test_nocue', 'deploy+rule', 'redaction.entity_leak_rate')} | {dev} | "
          f"{sorted(M[x]['best_epoch'] for x in M)} | {sorted(M[x]['o_bias'] for x in M)} |")
    w("")

    # 3. per-type recall บน test_nocue
    focus = ["SECRET", "ACCOUNT", "PERSON", "PHONE", "EMAIL", "DOC_ID", "PERSON_ID", "PRICE"]
    w("## 3. Recall ต่อประเภทบน test_nocue (โหมด ner) — ผลของ cue-drop\n")
    w("| Model / config | " + " | ".join(focus) + " |")
    w("|---|" + "---|" * len(focus))
    for k in keys:
        S = R[k]
        w(f"| {label(k)} | " + " | ".join(
            ms([g(S[x]["test_nocue"]["ner"][0], f"strict.per_type.{t}.r") for x in S if "test_nocue" in S[x]], 3)
            for t in focus) + " |")
    w("")

    w("## 4. Precision ต่อประเภทบน test (โหมด ner)\n")
    prec = ["ADDRESS", "SECRET", "DOC_ID", "PRICE", "CUSTOMER_ORG", "PROJECT"]
    w("| Model / config | " + " | ".join(prec) + " |")
    w("|---|" + "---|" * len(prec))
    for k in keys:
        S = R[k]
        w(f"| {label(k)} | " + " | ".join(
            ms([g(S[x]["test"]["ner"][0], f"strict.per_type.{t}.p") for x in S if "test" in S[x]], 3)
            for t in prec) + " |")
    w("")

    # 5. bootstrap เทียบ baseline รอบ 2 ของ model เดียวกัน
    w(f"## 5. Paired bootstrap เทียบ baseline รอบ 2 (โหมด ner, {a.boot} รอบ, จับคู่ seed)\n")
    w("p = สัดส่วนรอบสุ่มที่ config ไม่ดีกว่า baseline (ต่ำ = ดีขึ้นอย่างมีนัย)\n")
    w("| Model | config | ชุด | ΔF1 | p | Δleak | p |")
    w("|---|---|---|---|---|---|---|")
    for m in MODELS:
        if (m, "base") not in R:
            continue
        for c in [c for c in CONFIGS if c != "base" and (m, c) in R]:
            for s in ["test", "test_nocue"]:
                seeds = [x for x in R[(m, c)] if x in R[(m, "base")] and s in R[(m, c)][x] and s in R[(m, "base")][x]]
                if not seeds:
                    continue
                res = [paired(R[(m, c)][x][s]["ner"][1], R[(m, "base")][x][s]["ner"][1], a.boot, seed=x) for x in seeds]
                w(f"| {MODELS[m]} | {CONFIGS[c]} | {s} | {st.mean(r[0] for r in res):+.4f} | "
                  f"{max(r[1] for r in res):.3f} | {st.mean(r[2] for r in res):+.4f} | {max(r[3] for r in res):.3f} |")
    w("\np ที่แสดงคือค่าสูงสุดข้าม seed (อนุรักษ์นิยม: ทุก seed ต้องผ่าน)\n")

    # 6. ตัวหลอกทุกชนิด
    kinds = sorted({kk for k in keys for x in R[k] if "test" in R[k][x]
                    for kk in R[k][x]["test"]["ner"][0]["traps"]["per_kind"]})
    w("## 6. อัตราโดนตัวหลอกบน test ต่อชนิด (โหมด ner)\n")
    w("| Model / config | " + " | ".join(kinds) + " |")
    w("|---|" + "---|" * len(kinds))
    for k in keys:
        S = R[k]
        w(f"| {label(k)} | " + " | ".join(
            ms([g(S[x]["test"]["ner"][0], f"traps.per_kind.{kk}") for x in S if "test" in S[x]], 3)
            for kk in kinds) + " |")
    w("")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print(f"{len(keys)} กลุ่ม -> {a.out}")


if __name__ == "__main__":
    main()
