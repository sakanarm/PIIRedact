"""รอบตรวจเฉลยซ้ำ (adjudicated error pass) หลังได้ gold_final แล้ว ใช้กับ TOR สาธารณะ
เอกสารจริง (data/real_work): ใช้ --llms เฉพาะรอบ Qwen ภายใน (prelabels_q_*.jsonl) และ --gold ของผู้เชี่ยวชาญคนเดียว
  LLM แค่ชี้จุดสงสัย ผู้เชี่ยวชาญเป็นคนตัดสินทุกจุด (Qwen เป็นระบบที่ถูกวัดด้วย จึงห้ามให้ตัดสินเฉลยเอง)

ใช้:
  .venv/Scripts/python annotate/check_pass.py build --work data/tor_pub_work
      -> prelabels_check.jsonl  (หน้าเว็บ: ป้ายร่าง "ตรวจเฉลยซ้ำ")
  .venv/Scripts/python annotate/check_pass.py merge --work data/tor_pub_work --a chkA --b chkB
      -> gold_checked.jsonl

build: รวมป้ายของทุกระบบ (กฎ, XLM-R ทุกตัวโหมด ner, LLM ทุกตัว) ที่ไม่ตรงกับเฉลยทุกตัวอักษร เป็น "จุดสงสัย"
  - ทุกระบบได้สิทธิ์เท่ากัน ไม่เลือกเฉพาะระบบของเรา
  - ตัดป้ายที่ไม่มีตัวอักษรหรือตัวเลขเลย (เช่น "........") ทิ้งก่อน เพราะเป็นข้อมูลลับไม่ได้
  - ส่งตรวจเฉพาะจุดที่เฉลยไม่ครอบเลย และมีอย่างน้อย --min-support ระบบติดป้าย (จุดที่เฉลยมีแล้วแต่ขอบหรือประเภทต่าง ไม่ส่ง)
  - ป้ายสงสัยที่ทับกันเอง เก็บแบบที่มีระบบเห็นด้วยมากที่สุดแบบเดียว
  - ป้ายเฉลยที่ไม่มีระบบใดติดเลย ก็ส่งให้ตรวจซ้ำด้วย
  ป้ายเฉลยอื่นแสดงเป็นป้ายที่ยืนยันแล้ว ผู้ตรวจเห็นไม่ต้องทำอะไร
merge: เฉลยเปลี่ยนเฉพาะเมื่อผู้เชี่ยวชาญทั้งสองคนแก้ตรงกัน
  final = (gold ∩ (A ∪ B)) ∪ (A ∩ B)  คือ ตัดป้ายเฉลยเมื่อทั้งสองคนตัด เพิ่มป้ายใหม่เมื่อทั้งสองคนเพิ่ม
ไฟล์ทั้งหมดเก็บแค่ตำแหน่งและประเภท
"""
import argparse
import datetime
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
LLMS = ["claude", "gpt5", "gemini38", "hostedcoding", "gpt6luna"]
XLMR = ["ft2_xlmr_cuepub_s1", "ft2_xlmr_base_s1", "ft_xlmr_s1"]
ALNUM = re.compile(r"[0-9A-Za-z฀-๿]")


def load(p):
    return {r["id"]: r for r in (json.loads(x) for x in open(p, encoding="utf-8") if x.strip())} if p.exists() else {}


def system_spans(w, llms):
    out = {}
    for t in ["rules"] + llms:
        p = w / f"prelabels_{t}.jsonl"
        if not p.exists():
            sys.exit(f"ไม่มี {p}")
        out[t] = {k: {tuple(x[:3]) for x in r["spans"]} for k, r in load(p).items()}
    for m in XLMR:
        p = w / "preds" / f"{m}.jsonl"
        if not p.exists():
            sys.exit(f"ไม่มี {p} (รัน eval_real.py ก่อน)")
        out[m] = {k: {tuple(x[:3]) for x in r["ner"]} for k, r in load(p).items()}
    return out


def build(a):
    w = Path(a.work)
    gold = load(w / f"gold_{a.gold}.jsonl")
    text = {c["id"]: c["text"] for c in (json.loads(x) for x in open(w / "sample.jsonl", encoding="utf-8"))}
    syst = system_spans(w, a.llms)
    st, recs = Counter(), []
    for cid, g in gold.items():
        G = {tuple(x[:3]) for x in g["spans"]}
        sup = Counter()
        for name, d in syst.items():
            for sp in d.get(cid, ()):
                sup[sp] += 1
        cand = [sp for sp in sup if sp not in G]
        st["raw"] += len(cand)
        keep = []
        for sp in cand:
            if not ALNUM.search(text[cid][sp[0]:sp[1]]):
                st["punct"] += 1
            elif sup[sp] < a.min_support:
                st["low_support"] += 1
            elif any(sp[0] < g[1] and g[0] < sp[1] for g in G):
                st["boundary_or_type"] += 1  # เฉลยครอบจุดนี้แล้ว ต่างแค่ขอบหรือประเภท ผู้เชี่ยวชาญตัดสินไว้แล้ว
            else:
                keep.append(sp)
        # ป้ายสงสัยที่ทับกันเอง เก็บแบบที่มีระบบเห็นด้วยมากที่สุด (เสมอกันเอาช่วงยาวกว่า)
        keep.sort(key=lambda sp: (-sup[sp], -(sp[1] - sp[0]), sp))
        chosen = []
        for sp in keep:
            if all(sp[1] <= c[0] or c[1] <= sp[0] for c in chosen):
                chosen.append(sp)
            else:
                st["overlap_dup"] += 1
        lone = [sp for sp in G if sup[sp] == 0]
        st["cand"] += len(chosen)
        st["gold_unsupported"] += len(lone)
        if not chosen and not lone:
            continue
        spans = [[s, e, t, "gold+ok"] for s, e, t in G if (s, e, t) not in lone]
        spans += [[s, e, t, "gold?"] for s, e, t in lone]
        spans += [[s, e, t, f"cand:{sup[(s, e, t)]}"] for s, e, t in chosen]
        recs.append({"id": cid, "spans": sorted(spans)})
    with open(w / "prelabels_check.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"ท่อนที่ต้องตรวจ {len(recs)}/{len(gold)}  จุดสงสัยใหม่ {st['cand']}  ป้ายเฉลยที่ไม่มีระบบใดติด {st['gold_unsupported']}")
    print(f"(ไม่ส่งตรวจ: ไม่มีตัวอักษร {st['punct']}, มีระบบติดไม่ถึง {a.min_support} ระบบ {st['low_support']}, "
          f"ทับป้ายเฉลย (ต่างแค่ขอบ/ประเภท) {st['boundary_or_type']}, ทับกันเอง {st['overlap_dup']}, จากทั้งหมด {st['raw']})")
    print(f"-> {w / 'prelabels_check.jsonl'}")


def merge(a):
    w = Path(a.work)
    gold = load(w / f"gold_{a.gold}.jsonl")
    chk = load(w / "prelabels_check.jsonl")
    # มีผู้ตรวจคนเดียว (--b ว่าง) ใช้การตัดสินของคนนั้นตรง ๆ (ต้องเขียนใน paper ว่าตรวจคนเดียว)
    # --a chkA,chkS = แบ่งท่อนกันตรวจ: ท่อนไหนมีหลายคนทำ ใช้ของชื่อแรก (ต้องเขียนใน paper ว่าใครตรวจกี่ท่อน)
    # นับเฉพาะท่อนที่บันทึกเป็น "done" เท่านั้น: skip/unsure ยังมีจุดสงสัยค้าง (cand:N, gold?) ที่ยังไม่มีใครตัดสิน
    # ถ้านับรวม ป้ายที่ค้างจะกลายเป็นเฉลยเอง
    def decided(name):
        X = load(w / f"gold_{name}.jsonl")
        st = Counter(v.get("status") for k, v in X.items() if k in chk)
        X = {k: v for k, v in X.items() if k in chk and v.get("status") == "done"}
        for k, v in X.items():
            if any(len(x) > 3 and (str(x[3]).startswith("cand") or x[3] == "gold?") for x in v["spans"]):
                sys.exit(f"{name} ท่อน {k} บันทึก done แต่ยังมีจุดสงสัยค้าง ไม่เขียนไฟล์")
        print(f"{name}: สถานะในท่อนตรวจ {dict(st)}")
        return X

    A = {}
    for name in a.a.split(","):
        X = decided(name.strip())
        print(f"  ใช้ {len([k for k in X if k not in A])} ท่อน")
        A.update({k: v for k, v in X.items() if k not in A})
    B = decided(a.b) if a.b else A
    miss = [k for k in chk if k not in A or k not in B]
    if miss and not a.partial:
        sys.exit(f"ผู้ตรวจยังทำไม่ครบ {len(miss)} ท่อน ไม่เขียนไฟล์ (ใช้ --partial ถ้าจะให้ท่อนที่ไม่ได้ตรวจคงเฉลยรอบแรก)")
    st = Counter()
    with open(w / "gold_checked.jsonl", "w", encoding="utf-8") as f:
        for cid, g in gold.items():
            G = {tuple(x[:3]) for x in g["spans"]}
            note = "not in check pass"
            if cid in chk and cid in A and cid in B:
                sa, sb = ({tuple(x[:3]) for x in X[cid]["spans"]} for X in (A, B))
                new = (G & (sa | sb)) | (sa & sb)
                cand = {tuple(x[:3]) for x in chk[cid]["spans"] if str(x[3]).startswith("cand")}
                st["checked"] += 1
                st["flags"] += len(cand)
                st["flags_accepted"] += len(new & cand)
                st["hand_added"] += len((new - G) - cand)
                st["removed"] += len(G - new)
                st["added"] += len(new - G)
                st["one_only"] += len(((sa - G) | (G - sa)) ^ ((sb - G) | (G - sb)))
                G = new
                note = f"error pass: {a.a}" + (f" + {a.b} (เปลี่ยนเมื่อแก้ตรงกัน)" if a.b else " (ผู้ตรวจคนเดียว)")
            elif cid in chk:
                st["unchecked"] += 1
                st["unchecked_flags"] += sum(1 for x in chk[cid]["spans"] if str(x[3]).startswith("cand"))
                note = "in check pass but not checked: first-pass gold kept"
            f.write(json.dumps({"id": cid, "ann": "checked", "status": "done", "pre": "final", "note": note,
                                "ts": datetime.datetime.now().isoformat(timespec="seconds"),
                                "spans": [list(x) + ["checked"] for x in sorted(G)]}, ensure_ascii=False) + "\n")
            st["spans"] += len(G)
    print(f"ท่อนที่ตรวจจริง {st['checked']}/{len(chk)}  จุดสงสัย {st['flags']} รับ {st['flags_accepted']}  "
          f"เพิ่มเองนอกจุดสงสัย {st['hand_added']}  ตัดป้ายเฉลย {st['removed']}  "
          f"จุดที่แก้คนเดียว (ไม่เปลี่ยน) {st['one_only']}")
    if st["unchecked"]:
        print(f"ท่อนที่ไม่ได้ตรวจ {st['unchecked']} (จุดสงสัยที่ไม่มีใครดู {st['unchecked_flags']}) คงเฉลยรอบแรก")
    print(f"ป้ายรวม {st['spans']}  -> {w / 'gold_checked.jsonl'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--work", required=True)
    b.add_argument("--gold", default="final")
    b.add_argument("--min-support", type=int, default=2, help="ต้องมีอย่างน้อยกี่ระบบ (จาก 9) ที่ติดป้ายนั้น")
    b.add_argument("--llms", nargs="+", default=LLMS,
                   help="ชุด LLM ที่ใช้หาจุดสงสัย (เอกสารจริง: ใช้เฉพาะรอบ Qwen ภายใน เช่น q_single_r1 ...)")
    m = sub.add_parser("merge")
    m.add_argument("--work", required=True)
    m.add_argument("--gold", default="final")
    m.add_argument("--a", required=True, help="ผู้ตรวจ หรือหลายคนที่แบ่งท่อนกัน คั่นด้วย , (ท่อนซ้ำใช้ของชื่อแรก)")
    m.add_argument("--b", default="", help="ผู้ตรวจคนที่สอง (ว่าง = มีคนเดียว)")
    m.add_argument("--partial", action="store_true",
                   help="ยอมให้ตรวจไม่ครบ: ท่อนที่ไม่ได้บันทึก done คงเฉลยรอบแรก (ต้องเขียนใน paper ว่าตรวจกี่ท่อน)")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else merge(a)


if __name__ == "__main__":
    main()
