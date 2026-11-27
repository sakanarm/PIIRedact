"""ขั้น 6: วัด model NER ที่ train แล้ว (และป้ายร่าง Qwen / กฎ) บนชุดทดสอบเอกสารจริง ทำบน CPU ในเครื่อง

ใช้:
  .venv/Scripts/python annotate/eval_real.py --gold final --models runs_v3/ft_xlmr_cuepub_s1/model,runs_v2/ft_xlmr_s1/model
  --gold A           ใช้ป้ายของผู้ติดป้าย A แทน (ก่อนมีรอบตัดสิน)
  --systems qwen,rules   วัดป้ายร่างด้วย (ระวัง: คนตรวจเริ่มจากป้ายร่างนี้ ผลจึงเอียงเข้าข้างระบบนี้)
  --context doc      (ค่าเริ่มต้น) ให้ model อ่านทั้งเอกสารแล้วตัดผลเฉพาะช่วงท่อน เหมือนใช้งานจริง
                     การกระจายชื่อ (propagate) จึงข้ามท่อนได้ / chunk = อ่านเฉพาะท่อน (เร็วกว่า)

โหมด (เหมือน ner/analyze_round2.py): ner = o_bias 0 ไม่กระจายชื่อ, deploy = กระจายชื่อ + o_bias ที่บันทึกกับ model
  +rule = ตัด span ที่อยู่ภายในรหัสสาธารณะ (CVE / KB / RFC ...)
ตัวหลอกอัตโนมัติ: รหัสสาธารณะทุกจุดในท่อนที่ไม่อยู่ในป้ายเฉลย นับเป็น negs ชนิด public_id
ช่วงความเชื่อมั่น 95%: bootstrap สุ่มเอกสารต้นฉบับซ้ำ (ท่อนจากเอกสารเดียวกันไม่อิสระต่อกัน)

เขียนผลลง <work>/eval_real.md, eval_real.json (ตัวเลขรวมเท่านั้น) และ <work>/preds/<ระบบ>.jsonl (ตำแหน่ง ไม่มีข้อความ)
ทุกอย่างอยู่ใน data/real_work ห้ามนำขึ้น Colab หรือ cloud
"""
import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ner"))
from labels import TYPES  # noqa: E402
from postprocess import _PUBLIC_IN_TEXT, drop_public_ids, propagate  # noqa: E402
from score import BUCKETS, counts, score, summarize  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
MODES = ["ner", "ner+rule", "deploy", "deploy+rule"]


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if Path(p).exists() else []


def eid_of(text, s, e, t):
    return f"{t}:" + re.sub(r"\s+", " ", text[s:e]).strip().lower()


def build_eval(work, gold_name, keep_unsure):
    chunks = {c["id"]: c for c in load_jsonl(work / "sample.jsonl")}
    if gold_name.startswith("pseudo:"):  # ทดสอบท่อเท่านั้น: ใช้ป้ายร่างเป็นเฉลยปลอม
        recs = {r["id"]: {"spans": r["spans"], "status": "done"}
                for r in load_jsonl(work / f"prelabels{'' if gold_name == 'pseudo:qwen' else '_rules'}.jsonl")}
    else:
        p = work / f"gold_{gold_name}.jsonl"
        if not p.exists():
            sys.exit(f"ไม่พบ {p.name}")
        recs = {r["id"]: r for r in load_jsonl(p)}
    st = Counter(r["status"] for r in recs.values())
    docs = []
    for cid, r in recs.items():
        if cid not in chunks or r["status"] == "skip" or (r["status"] == "unsure" and not keep_unsure):
            continue
        c = chunks[cid]
        text = c["text"]
        spans = sorted({(s, e, t) for s, e, t, *_ in r["spans"] if t in TYPES})
        negs = [[m.start(), m.end(), "public_id"] for m in _PUBLIC_IN_TEXT.finditer(text)
                if not any(s < m.end() and m.start() < e for s, e, _ in spans)]
        docs.append({"id": cid, "doc": c["doc"], "start": c["start"], "end": c["end"], "text": text,
                     "spans": [[s, e, t, eid_of(text, s, e, t)] for s, e, t in spans], "negs": negs})
    docs.sort(key=lambda d: d["id"])
    return docs, st


def crop(spans, a, b):
    """span ระดับเอกสาร -> ตำแหน่งในท่อน [a, b)"""
    return sorted({(max(s, a) - a, min(e, b) - a, t) for s, e, t in spans if s < b and e > a})


def run_model(path, docs, work, context, batch_size):
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    from transformers.utils import logging as hf_logging
    from train import decode, predict_logprobs

    hf_logging.disable_progress_bar()
    hf_logging.set_verbosity_error()

    torch.set_num_threads(os.cpu_count() or 4)
    cfg = json.load(open(Path(path) / "piiredact.json", encoding="utf-8"))
    base, max_len, stride, ob = cfg["base_model"], cfg["max_len"], cfg["stride"], cfg.get("o_bias", 0.0)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForTokenClassification.from_pretrained(path).eval()
    if context == "doc":
        need = {d["doc"] for d in docs}
        units = [{"id": x["id"], "text": x["text"]} for x in load_jsonl(work / "docs.jsonl") if x["id"] in need]
    else:
        units = [{"id": d["id"], "text": d["text"]} for d in docs]
    t0 = time.time()
    lp = predict_logprobs(model, tok, units, base, max_len, stride, batch_size=batch_size)
    sec = time.time() - t0
    raw = {"ner": decode(units, lp, 0.0), "deploy": decode(units, lp, ob)}
    raw["deploy"] = [propagate(u["text"], p) for u, p in zip(units, raw["deploy"])]
    by_unit = {m: {u["id"]: [tuple(x[:3]) for x in p] for u, p in zip(units, ps)} for m, ps in raw.items()}
    out = {}
    for m in ("ner", "deploy"):
        if context == "doc":
            out[m] = [crop(by_unit[m][d["doc"]], d["start"], d["end"]) for d in docs]
        else:
            out[m] = [by_unit[m][d["id"]] for d in docs]
        out[m + "+rule"] = [drop_public_ids(d["text"], p) for d, p in zip(docs, out[m])]
    chars = sum(len(u["text"]) for u in units)
    return out, {"o_bias": ob, "base_model": base, "sec": sec, "chars": chars, "chars_per_sec": chars / sec}


def doc_ci(docs, preds, path, n=1000, seed=0):
    """bootstrap แบบกลุ่ม: สุ่มเอกสารต้นฉบับซ้ำ (รวม counts ของทุกท่อนในเอกสารเดียวกัน)"""
    by_doc = defaultdict(Counter)
    for d, p in zip(docs, preds):
        by_doc[d["doc"]] += counts(d, p)
    groups = list(by_doc.values())
    keys = path.split(".")

    def f(c):
        v = summarize(c)
        for k in keys:
            v = v[k]
        return v
    rng = random.Random(seed)
    vals = sorted(x for x in (f(sum((groups[rng.randrange(len(groups))] for _ in groups), Counter()))
                              for _ in range(n)) if x is not None)
    if not vals:
        return None, None
    return vals[int(len(vals) * 0.025)], vals[int(len(vals) * 0.975) - 1]


def overlap_f1(docs, preds):
    """F1 แบบทับกันบางส่วน: ป้ายนับว่าถูกเมื่อประเภทตรงและทับกับอีกฝั่งอย่างน้อยหนึ่งตัวอักษร"""
    tp_p = tp_g = n_p = n_g = 0
    for d, ps in zip(docs, preds):
        g = [(x[0], x[1], x[2]) for x in d["spans"]]
        ps = [tuple(x[:3]) for x in ps]
        hit = lambda a, bs: any(a[2] == b[2] and a[0] < b[1] and b[0] < a[1] for b in bs)  # noqa: E731
        tp_p += sum(hit(x, g) for x in ps)
        tp_g += sum(hit(x, ps) for x in g)
        n_p += len(ps)
        n_g += len(g)
    p, r = tp_p / n_p if n_p else 0.0, tp_g / n_g if n_g else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def fmt(v, d=3):
    return "-" if v is None else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/real_work")
    ap.add_argument("--gold", default="final", help="ชื่อผู้ติดป้าย (final = รอบตัดสิน) หรือ pseudo:rules สำหรับทดสอบท่อ")
    ap.add_argument("--models", default="", help="path ของโฟลเดอร์ model คั่นด้วย ,")
    ap.add_argument("--systems", default="", help="ป้ายร่างที่จะวัดด้วย: qwen,rules")
    ap.add_argument("--context", default="doc", choices=["doc", "chunk"])
    ap.add_argument("--drop-unsure", action="store_true", help="ไม่รวมท่อนที่กด 'ไม่แน่ใจ' (ค่าเริ่มต้น: รวม)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--reuse-preds", action="store_true", help="ใช้ผล model เดิมใน preds/ ถ้ามีครบทุกท่อน")
    a = ap.parse_args()
    work = Path(a.work)
    docs, st = build_eval(work, a.gold, keep_unsure=not a.drop_unsure)
    if not docs:
        sys.exit("ไม่มีท่อนที่ใช้วัดได้")
    n_gold = Counter(x[2] for d in docs for x in d["spans"])
    n_ent = len({(d["id"], x[3]) for d in docs for x in d["spans"]})
    print(f"เฉลย {a.gold}: สถานะ {dict(st)} -> ใช้ {len(docs)} ท่อน จาก {len({d['doc'] for d in docs})} เอกสาร "
          f"{sum(len(d['text']) for d in docs):,} ตัวอักษร  span {sum(n_gold.values())} entity {n_ent} "
          f"ตัวหลอกรหัสสาธารณะ {sum(len(d['negs']) for d in docs)}")
    print("span ตามประเภท:", dict(sorted(n_gold.items(), key=lambda x: -x[1])))

    systems, meta = {}, {}
    for name in [x for x in a.systems.split(",") if x]:
        fn = "prelabels.jsonl" if name == "qwen" else f"prelabels_{name}.jsonl"
        pre = {r["id"]: [tuple(x[:3]) for x in r["spans"]] for r in load_jsonl(work / fn)}
        miss = sum(d["id"] not in pre for d in docs)
        if miss:
            print(f"  ข้าม {name}: ไม่มีป้ายร่าง {miss} ท่อน")
            continue
        systems[f"prelabel:{name}"] = {"as-is": [pre[d["id"]] for d in docs]}
    for path in [x for x in a.models.split(",") if x]:
        p = Path(path)
        name = p.parent.name if p.name == "model" else p.name
        old = {r["id"]: r for r in load_jsonl(work / "preds" / f"{name}.jsonl")} if a.reuse_preds else {}
        if old and all(d["id"] in old for d in docs):
            # ผลของ model ไม่ขึ้นกับเฉลย ใช้ผลเดิมได้เมื่อเปลี่ยนแค่เฉลย (ความเร็วเอาจากรอบที่รันจริง)
            systems[name] = {m: [[tuple(x) for x in old[d["id"]][m]] for d in docs] for m in old[docs[0]["id"]] if m != "id"}
            prev = json.load(open(work / "eval_real.json", encoding="utf-8")).get("meta", {}) if (work / "eval_real.json").exists() else {}
            if name in prev:
                meta[name] = prev[name]
            print(f"  {name}: ใช้ผลเดิมจาก preds/", flush=True)
            continue
        print(f"  รัน {name} บน CPU ({a.context}) ...", flush=True)
        systems[name], meta[name] = run_model(p, docs, work, a.context, a.batch_size)
        m = meta[name]
        print(f"    {m['chars']:,} ตัวอักษร {m['sec']:.0f} วินาที ({m['chars_per_sec']:,.0f} ตัว/วินาที) o_bias {m['o_bias']}")

    rows, per_type, buckets = [], {}, {}
    (work / "preds").mkdir(exist_ok=True)
    for name, modes in systems.items():
        with open(work / "preds" / f"{name.replace(':', '_')}.jsonl", "w", encoding="utf-8") as f:
            for i, d in enumerate(docs):
                f.write(json.dumps({"id": d["id"], **{m: [list(x) for x in ps[i]] for m, ps in modes.items()}},
                                   ensure_ascii=False) + "\n")
        for mode, preds in modes.items():
            sc = score(docs, preds, by_bucket=True)
            r = {"system": name, "mode": mode, "f1": sc["strict"]["micro"]["f1"], "p": sc["strict"]["micro"]["p"],
                 "r": sc["strict"]["micro"]["r"], "f1_ov": overlap_f1(docs, preds), "f1_req": sc["strict"]["micro_required"]["f1"],
                 "mention_recall": sc["redaction"]["mention_recall"], "leak": sc["redaction"]["entity_leak_rate"],
                 "doc_leak_free": sc["redaction"]["doc_leak_free"], "char_p": sc["redaction"]["char_precision"],
                 "trap": sc["traps"]["hit_rate"]}
            if a.boot:
                r["f1_ci"] = doc_ci(docs, preds, "strict.micro.f1", a.boot)
                r["leak_ci"] = doc_ci(docs, preds, "redaction.entity_leak_rate", a.boot)
            rows.append(r)
            key = f"{name} [{mode}]"
            per_type[key] = {t: (v["f1"], v["coverage"]) for t, v in sc["strict"]["per_type"].items() if v["support"]}
            buckets[key] = sc.get("by_thai_share", {})

    L = [f"# ผลบนเอกสารจริง (เฉลย: {a.gold}, context: {a.context})\n",
         f"{len(docs)} ท่อน จาก {len({d['doc'] for d in docs})} เอกสาร, "
         f"{sum(len(d['text']) for d in docs):,} ตัวอักษร, span {sum(n_gold.values())}, entity {n_ent}\n",
         "| ระบบ | โหมด | F1 [95% CI] | P | R | overlap F1 | F1 (ไม่รวม PROVIDER) | mention recall | entity leak [95% CI] | "
         "เอกสารไม่รั่ว | char P | ตัวหลอก |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ci = lambda k: f" [{fmt(r[k][0])}, {fmt(r[k][1])}]" if r.get(k) and r[k][0] is not None else ""  # noqa: E731
        L.append(f"| {r['system']} | {r['mode']} | {fmt(r['f1'])}{ci('f1_ci')} | {fmt(r['p'])} | {fmt(r['r'])} | {fmt(r['f1_ov'])} | "
                 f"{fmt(r['f1_req'])} | {fmt(r['mention_recall'])} | {fmt(r['leak'])}{ci('leak_ci')} | "
                 f"{fmt(r['doc_leak_free'])} | {fmt(r['char_p'])} | {fmt(r['trap'])} |")
    types = [t for t in TYPES if n_gold[t]]
    L += ["\n## F1 รายประเภท (coverage = สัดส่วน span เฉลยที่ถูกปิดครบ)\n",
          "| ระบบ | " + " | ".join(f"{t} ({n_gold[t]})" for t in types) + " |",
          "|---|" + "---|" * len(types)]
    for k, v in per_type.items():
        L.append(f"| {k} | " + " | ".join(f"{fmt(v[t][0], 2)} / {fmt(v[t][1], 2)}" if t in v else "-"
                                          for t in types) + " |")
    L += ["\n## ตามสัดส่วนภาษาไทยของท่อน (F1 / entity leak)\n"]
    names = [b for b, *_ in BUCKETS if any(b in v for v in buckets.values())]
    if names:
        first = next(iter(buckets.values()))
        L += ["| ระบบ | " + " | ".join(f"{b} (n={first.get(b, {}).get('n_docs', 0)})" for b in names) + " |",
              "|---|" + "---|" * len(names)]
        for k, v in buckets.items():
            L.append(f"| {k} | " + " | ".join(f"{fmt(v[b]['f1'])} / {fmt(v[b]['entity_leak_rate'])}" if b in v
                                              else "-" for b in names) + " |")
    if meta:
        L += ["\n## ความเร็วบน CPU\n"] + [f"- {k}: {m['chars_per_sec']:,.0f} ตัวอักษร/วินาที "
                                          f"({m['chars']:,} ตัวอักษร {m['sec']:.0f} วินาที), o_bias {m['o_bias']}"
                                          for k, m in meta.items()]
    if any(k.startswith("prelabel:") for k in systems):
        L.append("\nหมายเหตุ: ป้ายร่างเป็นจุดเริ่มของคนตรวจ ผลของ prelabel จึงสูงเกินจริง "
                 "ใช้เทียบอย่างเป็นธรรมได้เฉพาะเมื่อเฉลยมาจากผู้ติดป้ายที่ใช้ป้ายร่าง 'none'")
    md = "\n".join(L) + "\n"
    (work / "eval_real.md").write_text(md, encoding="utf-8")
    (work / "eval_real.json").write_text(json.dumps({"gold": a.gold, "context": a.context, "n_chunks": len(docs),
                                                     "rows": rows, "per_type": per_type, "meta": meta},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print()
    print(md)
    print(f"-> {work / 'eval_real.md'}")


if __name__ == "__main__":
    main()
