"""สร้างชุดทดสอบ "ไม่มีคำนำ" (context ablation): ลบคำบอกใบ้ที่อยู่ติดหน้าค่าที่ต้องปิด เช่น "คุณ", "โทร", "password", "From:"

ใช้ตอบว่า model อ่านค่าเองหรือพึ่งคำนำ ถ้า F1 บน test_nocue ตกมาก แปลว่าพึ่งคำนำ (เสี่ยงกับเอกสารจริงที่เขียนไม่เป็นแบบฟอร์ม)
ลบเฉพาะคำนำที่อยู่บรรทัดเดียวกันและติดหน้า span พอดี ไม่ทับ span หรือตัวหลอกอื่น แล้วเลื่อนตำแหน่งป้ายทั้งหมดให้ตรง

ใช้:  .venv/Scripts/python ner/synth/strip_cues.py --inp data/synth/test.jsonl --out data/synth/test_nocue.jsonl
"""
import argparse
import json
import re
from collections import Counter

CUES = [
    r"คุณ", r"โทร\.?", r"โทรศัพท์", r"มือถือ", r"(?:tel|phone|mobile|mob)\.?", r"อีเมล", r"e-?mail",
    r"from", r"to", r"cc",
    r"รหัสผ่าน", r"password", r"passwd", r"pwd", r"pass", r"key", r"api key", r"token", r"secret",
    r"ส่ง key", r"เข้ารหัสข้อมูลด้วย",
    r"user(?:name)?", r"login", r"admin user", r"ผู้ใช้", r"บัญชี",
    r"ip(?: address)?", r"host(?:name)?", r"server", r"เข้าที่", r"เข้าถึงผ่าน", r"เรียก API ที่", r"url",
    r"doc(?:ument)? (?:no\.?|id)", r"เลขที่เอกสาร", r"สัญญาเลขที่", r"รายละเอียดใน",
    r"เลขประจำตัวผู้เสียภาษี(?:อากร)?", r"ผู้เสียภาษี", r"tax id", r"emp(?:loyee)? no\.?", r"employee id",
    r"บัตรประชาชน(?:เลขที่)?", r"เลขประจำตัวประชาชน",
    r"ผู้ว่าจ้าง", r"ผู้รับจ้าง", r"submitted to", r"prepared by", r"เสนอต่อ", r"จัดทำโดย", r"customer", r"client",
    r"ชื่อโครงการ", r"โครงการ", r"project", r"proposal for",
    r"รวมเป็นเงิน", r"ราคา", r"ราคารวม", r"มูลค่า", r"total", r"price", r"หักส่วนลด",
    r"ตั้งอยู่เลขที่", r"สำนักงานใหญ่", r"ที่อยู่", r"address",
]
# คำนำยาวก่อน (เช่น "admin user" ก่อน "user") และต้องมีขอบคำด้านหน้า (ต้นบรรทัด ช่องว่าง หรือเครื่องหมาย)
CUE_RE = re.compile(r"(?:(?<=^)|(?<=[\s\-|•(\[]))(?:" + "|".join(sorted(CUES, key=len, reverse=True))
                    + r")\s*[:：=]?\s*$", re.IGNORECASE)


def strip_doc(doc, select=None):
    """select(span) -> bool เลือกว่าจะลบคำนำของ span ไหน (None = ทุก span ใช้สร้าง test_nocue)
    ใช้แบบสุ่มเป็น augmentation ตอน train ได้ (ner/augment.py)"""
    text = doc["text"]
    spans = [list(s) for s in doc["spans"]]
    negs = [list(n) for n in doc.get("negs") or []]
    occupied = sorted((s[0], s[1]) for s in spans + negs)
    cuts, removed = [], Counter()
    for s in sorted(spans):
        ls = text.rfind("\n", 0, s[0]) + 1
        m = CUE_RE.search(text[ls:s[0]])
        if not m:
            continue
        a, b = ls + m.start(), s[0]
        if any(x < b and y > a for x, y in occupied):   # ทับ span หรือตัวหลอกอื่น
            continue
        if cuts and a < cuts[-1][1]:
            continue
        if select is not None and not select(s):
            continue
        cuts.append((a, b))
        removed[s[2]] += 1
    if not cuts:
        return dict(doc), removed

    def shift(i):
        return i - sum(min(b, i) - a for a, b in cuts if a < i)

    out, last = [], 0
    for a, b in cuts:
        out.append(text[last:a])
        last = b
    out.append(text[last:])
    new = dict(doc)
    new["text"] = "".join(out)
    new["spans"] = [[shift(s[0]), shift(s[1])] + s[2:] for s in spans]
    new["negs"] = [[shift(n[0]), shift(n[1])] + n[2:] for n in negs]
    return new, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/synth/test.jsonl")
    ap.add_argument("--out", default="data/synth/test_nocue.jsonl")
    a = ap.parse_args()
    docs = [json.loads(l) for l in open(a.inp, encoding="utf-8") if l.strip()]
    total, removed = Counter(), Counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for d in docs:
            nd, r = strip_doc(d)
            # ตรวจว่าค่าที่ต้องปิดยังเป็นข้อความเดิมทุกตัว
            for (s0, e0, *_), (s1, e1, *_) in zip(d["spans"], nd["spans"]):
                assert d["text"][s0:e0] == nd["text"][s1:e1], (d["id"], d["text"][s0:e0], nd["text"][s1:e1])
            for (s0, e0, *_), (s1, e1, *_) in zip(d.get("negs") or [], nd.get("negs") or []):
                assert d["text"][s0:e0] == nd["text"][s1:e1], d["id"]
            for s in d["spans"]:
                total[s[2]] += 1
            removed += r
            nd["generator"] = d["generator"] + "-nocue"
            nd["split"] = "test_nocue"
            f.write(json.dumps(nd, ensure_ascii=False) + "\n")
    print(f"{len(docs)} เอกสาร -> {a.out}")
    print(f"ลบคำนำ {sum(removed.values())} / {sum(total.values())} span "
          f"({sum(removed.values()) / sum(total.values()):.1%})")
    for t, n in total.most_common():
        print(f"  {t:13s} {removed[t]:5d} / {n:5d}  ({removed[t] / n:.0%})")


if __name__ == "__main__":
    main()
