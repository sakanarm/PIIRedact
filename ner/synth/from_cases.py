"""แปลงเอกสารสมมติที่เขียนมือ (eval/cases_it.py) เป็น JSONL รูปแบบเดียวกับชุดสังเคราะห์

gold -> spans (eid = ข้อความตัวพิมพ์เล็ก), optional -> ignore, traps -> negs (KIND = TRAP)
ใช้:  .venv/Scripts/python ner/synth/from_cases.py --out data/synth/cases_it.jsonl
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
from cases_it import CASES  # noqa: E402


def find_all(text, items):
    out = []
    for item in items:
        t, ty = item if isinstance(item, tuple) else (item, None)
        for m in re.finditer(re.escape(t), text):
            out.append((m.start(), m.end(), ty, t))
    out.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    keep, end = [], -1
    for s in out:  # ช่วงซ้อนกัน เก็บช่วงยาวกว่า
        if s[0] >= end:
            keep.append(s)
            end = s[1]
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth/cases_it.jsonl")
    a = ap.parse_args()
    with open(a.out, "w", encoding="utf-8") as f:
        for c in CASES:
            text = c["text"]
            spans = [[s, e, ty, t.lower()] for s, e, ty, t in find_all(text, c["gold"])]
            ignore = [[s, e] for s, e, _, _ in find_all(text, c.get("optional", []))]
            negs = [[s, e, "TRAP"] for s, e, _, _ in find_all(text, c.get("traps", []))]
            f.write(json.dumps({"id": c["id"], "text": text, "spans": spans, "negs": negs, "ignore": ignore,
                                "doc_type": "handwritten", "lang": "mix", "generator": "cases_it",
                                "split": "test"}, ensure_ascii=False) + "\n")
    print(f"{len(CASES)} docs -> {a.out}")


if __name__ == "__main__":
    main()
