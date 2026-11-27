"""สรุปผลหลาย run เป็นตาราง mean ± sd ข้าม seed

ใช้:  python ner/summarize.py <runs_dir> [--set test] [--mode ner|ner+prop|deploy]
(deploy มีเฉพาะ run จาก colab_finetune.ipynb = ner+prop + o_bias ที่เลือกจาก dev)
ชื่อ run ต้องเป็น <name>_s<seed> (train.py ตั้งให้อัตโนมัติ)
"""
import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

COLS = [("F1", "strict.micro.f1"), ("P", "strict.micro.p"), ("R", "strict.micro.r"),
        ("ment.rec", "redaction.mention_recall"), ("ent.leak", "redaction.entity_leak_rate"),
        ("char.prec", "redaction.char_precision"), ("trap", "traps.hit_rate")]


def get(d, path):
    for k in path.split("."):
        d = d[k]
    return d


def fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    m = st.mean(vals)
    return f"{m:.4f}" if len(vals) == 1 else f"{m:.4f}±{st.stdev(vals):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--set", default="test")
    ap.add_argument("--mode", default="ner", choices=["ner", "ner+prop", "deploy"])
    a = ap.parse_args()
    groups = defaultdict(list)
    for f in sorted(Path(a.runs).glob("*_s*/metrics.json")):
        m = re.match(r"(.+)_s(\d+)$", f.parent.name)
        res = json.loads(f.read_text(encoding="utf-8"))
        if a.set in res["results"] and a.mode in res["results"][a.set]:
            groups[m.group(1)].append(res)
    if not groups:
        print("ไม่พบผล")
        return
    print(f"ชุด {a.set}  โหมด {a.mode}  (mean±sd ข้าม seed)")
    print(f"{'model':28s} {'n':>2s} " + " ".join(f"{c:>15s}" for c, _ in COLS) + f" {'train min':>9s}")
    for name, rs in groups.items():
        row = [fmt([get(r["results"][a.set][a.mode], p) for r in rs]) for _, p in COLS]
        mins = st.mean(r["meta"]["train_sec"] for r in rs) / 60
        print(f"{name:28s} {len(rs):>2d} " + " ".join(f"{v:>15s}" for v in row) + f" {mins:9.1f}")


if __name__ == "__main__":
    main()
