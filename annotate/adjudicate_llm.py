"""ตัดสินจุดที่ผู้เชี่ยวชาญ 2 คนเห็นไม่ตรงกัน ด้วยการโหวตของ LLM หลายตัว (ใช้กับ TOR สาธารณะเท่านั้น)

ใช้:  .venv/Scripts/python annotate/adjudicate_llm.py --work data/tor_pub_work --a AnonymousA --b AnonymousB

กติกา (เขียนไว้ใน paper):
- ป้ายที่ทั้งสองคนติดตรงกัน (ขอบและประเภทตรง) เก็บไว้เสมอ LLM ไม่มีสิทธิ์ตัดออก
- ป้ายที่มีแค่คนเดียวติด = จุดที่ต้องตัดสิน เก็บไว้ถ้า LLM ส่วนใหญ่ (>= --need จาก --tags) ติดป้ายนั้นตรงทุกตัวอักษร
- LLM แต่ละตัวรันอิสระหลายรอบ (รอบ 0 = prelabels_<tag>.jsonl, รอบ k = panel/<tag>.r<k>.jsonl)
  นับว่า model นั้นโหวต "เก็บ" เมื่อติดป้ายนั้นในรอบส่วนใหญ่ของรอบที่มีผล
- LLM ไม่เพิ่มป้ายใหม่ ป้ายสุดท้ายทุกป้ายจึงมาจากผู้เชี่ยวชาญอย่างน้อยหนึ่งคน
ท่อนที่บันทึกใน gold_final.jsonl ไว้แล้วจะไม่ถูกแก้ ผลเพิ่มต่อท้ายไฟล์
"""
import argparse
import datetime
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
TAGS = ["claude", "gpt5", "gemini38", "hostedcoding", "gpt6luna"]


def load(p):
    return {r["id"]: r for r in (json.loads(x) for x in open(p, encoding="utf-8") if x.strip())} if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--tags", nargs="+", default=TAGS)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--need", type=int, default=0, help="จำนวนโหวตขั้นต่ำ (ค่าตั้งต้น = เกินครึ่งของ --tags)")
    a = ap.parse_args()
    w = Path(a.work)
    need = a.need or len(a.tags) // 2 + 1
    A, B = load(w / f"gold_{a.a}.jsonl"), load(w / f"gold_{a.b}.jsonl")
    final_path = w / "gold_final.jsonl"
    done = load(final_path)
    runs = {t: [load(w / f"prelabels_{t}.jsonl")] + [load(w / "panel" / f"{t}.r{k}.jsonl") for k in range(1, a.reps)]
            for t in a.tags}

    def vote(tag, cid, span):
        have = [r for r in runs[tag] if cid in r]
        if not have:
            return None
        yes = sum(span in {tuple(x[:3]) for x in r[cid]["spans"]} for r in have)
        return yes * 2 > len(have)

    st, votes, missing = Counter(), Counter(), Counter()
    out = []
    for cid in A:
        if cid in done or cid not in B:
            continue
        sa, sb = {tuple(x[:3]) for x in A[cid]["spans"]}, {tuple(x[:3]) for x in B[cid]["spans"]}
        keep = sa & sb
        st["agreed"] += len(keep)
        for sp in sorted(sa ^ sb):
            v = [vote(t, cid, sp) for t in a.tags]
            for t, x in zip(a.tags, v):
                if x is None:
                    missing[t] += 1
            n_yes = sum(1 for x in v if x)
            votes[n_yes] += 1
            st["disputed"] += 1
            if n_yes >= need:
                keep.add(sp)
                st["kept"] += 1
            else:
                st["dropped"] += 1
        out.append({"id": cid, "ann": "final", "status": "done",
                    "note": f"auto: ป้ายที่ A และ B ตรงกัน + จุดที่ไม่ตรงกันตัดสินด้วย LLM {len(a.tags)} ตัว ({need} เสียงขึ้นไป)",
                    "secs": 0, "pre": "final", "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                    "spans": [[s, e, t, "A=B" if (s, e, t) in sa & sb else "panel"] for s, e, t in sorted(keep)]})
    if any(missing.values()):
        sys.exit(f"ผล LLM ยังไม่ครบ (จุดที่ไม่มีผล ต่อ model): {dict(missing)}  ไม่เขียนไฟล์")
    with open(final_path, "a", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"ตัดสิน {len(out)} ท่อน  ป้ายที่ตรงกัน {st['agreed']}  จุดที่ไม่ตรงกัน {st['disputed']} "
          f"-> เก็บ {st['kept']} ตัด {st['dropped']}  (ต้องได้ {need}/{len(a.tags)} เสียง)")
    print("จำนวนเสียงเก็บต่อจุด:", dict(sorted(votes.items())))
    print(f"gold_final.jsonl ตอนนี้มี {len(done) + len(out)} ท่อน")


if __name__ == "__main__":
    main()
