"""ขั้น 5: วัดความเห็นตรงกันระหว่างผู้ติดป้าย 2 คน (inter-annotator agreement) บนท่อนที่ทั้งคู่บันทึกแล้ว

ใช้:  .venv/Scripts/python annotate/agreement.py --work data/real_work --a A --b B
ตัววัด (รายงานในบทความ):
  - span F1 แบบตรงขอบ + ประเภทตรง (micro และรายประเภท): F1 = 2|A∩B| / (|A|+|B|) ไม่ขึ้นกับว่าใครเป็นเฉลย
  - span F1 แบบทับกันบางส่วน (ประเภทตรง): บอกว่าความต่างส่วนใหญ่เป็นแค่เรื่องขอบหรือไม่
  - Cohen's kappa ระดับตัวอักษร (ไม่นับช่องว่าง): แบบหลายประเภท และแบบ ปิด / ไม่ปิด
  - เวลาที่ใช้ต่อท่อน และตัวอักษรต่อชั่วโมง (ต้นทุนการติดป้าย)
ท่อนที่คนใดคนหนึ่งกด "ข้าม" ไม่นับ พิมพ์เฉพาะตัวเลข
จุดที่ไม่ตรงกันเขียนเป็นตำแหน่ง (ไม่มีข้อความ) ลง disagree_<A>_<B>.jsonl ใช้ตอนตัดสินในหน้าเว็บด้วยชื่อ final
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ner"))
from labels import TYPES  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def load_gold(work, ann):
    p = work / f"gold_{ann}.jsonl"
    if not p.exists():
        sys.exit(f"ไม่พบ {p.name}")
    return {r["id"]: r for r in (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())}


def f1(tp, na, nb):
    return 2 * tp / (na + nb) if na + nb else None


def overlap_tp(a, b):
    """จับคู่แบบ greedy หนึ่งต่อหนึ่ง: ประเภทเดียวกันและทับกันอย่างน้อย 1 ตัวอักษร"""
    used, tp = set(), 0
    for s, e, t in sorted(a):
        for j, (s2, e2, t2) in enumerate(b):
            if j not in used and t == t2 and s < e2 and s2 < e:
                used.add(j)
                tp += 1
                break
    return tp


def char_labels(text, spans):
    lab = ["O"] * len(text)
    for s, e, t in spans:
        for i in range(s, e):
            lab[i] = t
    return [x for x, c in zip(lab, text) if not c.isspace()]


def kappa(x, y):
    n = len(x)
    if not n:
        return None
    po = sum(a == b for a, b in zip(x, y)) / n
    ca, cb = Counter(x), Counter(y)
    pe = sum(ca[k] * cb[k] for k in ca) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def fmt(v, d=3):
    return "-" if v is None else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/real_work")
    ap.add_argument("--a", default=None, help="ผู้ติดป้ายคนที่ 1 (ค่าเริ่มต้น = คนแรกตามชื่อ)")
    ap.add_argument("--b", default=None)
    a = ap.parse_args()
    work = Path(a.work)
    anns = sorted(p.stem[5:] for p in work.glob("gold_*.jsonl") if p.stem[5:] != "final")
    A, B = a.a or (anns[0] if anns else None), a.b or (anns[1] if len(anns) > 1 else None)
    if not A or not B:
        sys.exit(f"ต้องมีผู้ติดป้ายอย่างน้อย 2 คน (พบ {anns})")
    ga, gb = load_gold(work, A), load_gold(work, B)
    text = {}
    for l in open(work / "sample.jsonl", encoding="utf-8"):
        c = json.loads(l)
        text[c["id"]] = c["text"]

    both = [i for i in ga if i in gb and i in text]
    skipped = [i for i in both if "skip" in (ga[i]["status"], gb[i]["status"])]
    ids = [i for i in both if i not in skipped]
    print(f"{A}: {len(ga)} ท่อน (ป้ายร่าง {dict(Counter(r.get('pre', '?') for r in ga.values()))})  "
          f"{B}: {len(gb)} ท่อน (ป้ายร่าง {dict(Counter(r.get('pre', '?') for r in gb.values()))})")
    print(f"ทำทั้งคู่ {len(both)} ท่อน ข้าม {len(skipped)} -> ใช้วัด {len(ids)} ท่อน "
          f"{sum(len(text[i]) for i in ids):,} ตัวอักษร")
    if not ids:
        return

    c = Counter()
    ca_all, cb_all, ba_all, bb_all = [], [], [], []
    dis = []
    for i in ids:
        sa = {tuple(x[:3]) for x in ga[i]["spans"]}
        sb = {tuple(x[:3]) for x in gb[i]["spans"]}
        for t in TYPES:
            xa, xb = {x for x in sa if x[2] == t}, {x for x in sb if x[2] == t}
            c[f"tp:{t}"] += len(xa & xb)
            c[f"a:{t}"] += len(xa)
            c[f"b:{t}"] += len(xb)
        c["otp"] += overlap_tp(sa, sorted(sb))
        la, lb = char_labels(text[i], sa), char_labels(text[i], sb)
        ca_all += la
        cb_all += lb
        ba_all += [x != "O" for x in la]
        bb_all += [x != "O" for x in lb]
        if sa != sb:
            dis.append({"id": i, f"only_{A}": sorted(sa - sb), f"only_{B}": sorted(sb - sa)})
    na, nb = sum(c[f"a:{t}"] for t in TYPES), sum(c[f"b:{t}"] for t in TYPES)
    tp = sum(c[f"tp:{t}"] for t in TYPES)

    print(f"\nspan F1 ตรงขอบ  {fmt(f1(tp, na, nb))}   (ตรงกัน {tp}, {A} {na}, {B} {nb})")
    print(f"span F1 ทับกัน  {fmt(f1(c['otp'], na, nb))}")
    print(f"kappa ตัวอักษร หลายประเภท {fmt(kappa(ca_all, cb_all))}   ปิด/ไม่ปิด {fmt(kappa(ba_all, bb_all))}")
    print(f"ท่อนที่ป้ายตรงกันทั้งหมด {len(ids) - len(dis)}/{len(ids)}")
    print(f"\n{'ประเภท':14s} {A:>6s} {B:>6s} {'ตรง':>6s} {'F1':>6s}")
    for t in TYPES:
        if c[f"a:{t}"] or c[f"b:{t}"]:
            print(f"{t:14s} {c[f'a:{t}']:6d} {c[f'b:{t}']:6d} {c[f'tp:{t}']:6d} "
                  f"{fmt(f1(c[f'tp:{t}'], c[f'a:{t}'], c[f'b:{t}'])):>6s}")

    for who, g in ((A, ga), (B, gb)):
        secs = [g[i].get("secs", 0) for i in ids if g[i].get("secs")]
        if secs:
            chars = sum(len(text[i]) for i in ids if g[i].get("secs"))
            print(f"เวลา {who}: เฉลี่ย {sum(secs) / len(secs) / 60:.1f} นาที/ท่อน  "
                  f"{chars / (sum(secs) / 3600):,.0f} ตัวอักษร/ชั่วโมง")
    unsure = sum(1 for i in ids if "unsure" in (ga[i]["status"], gb[i]["status"]))
    print(f"ท่อนที่มีคนกด 'ไม่แน่ใจ' {unsure}")

    out = work / f"disagree_{A}_{B}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in dis:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nจุดไม่ตรงกัน -> {out}  (ตัดสินในหน้าเว็บโดยใช้ชื่อ final)")


if __name__ == "__main__":
    main()
