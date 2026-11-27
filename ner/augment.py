"""เทคนิครอบ 2: แปลงเอกสาร train ก่อน featurize (dev / test / cases_it ไม่แตะ)

cue_drop     ลบคำนำหน้าค่าที่ต้องปิด ("รหัสผ่าน:", "Tel.", "คุณ" ...) แบบสุ่มราย span ด้วยความน่าจะเป็น p
             แก้ปัญหา model พึ่งคำนำ (รอบ 1: XLM-R recall SECRET ตกเหลือ 0.685 เมื่อไม่มีคำนำ)
             ใช้ lexicon เดียวกับ strip_cues.py ดังนั้นผลบน test_nocue ต้องอ่านคู่กับ cases_it / เอกสารจริงเสมอ
public_negs  แทรกประโยคที่มีรหัสสาธารณะ (CWE, KB, MS bulletin, RFC, RHSA, USN, DSA, GHSA, CAPEC) เป็นตัวหลอก
             รอบ 1 ทุก model ปิด CVE เป็น DOC_ID เพราะ train ไม่มีรหัสสาธารณะเลย
             ตั้งใจไม่ใส่ CVE เพื่อวัดว่า model เรียนรู้ "รหัสสาธารณะไม่ต้องปิด" แล้วใช้กับรูปแบบที่ไม่เคยเห็นได้ไหม

ทุกฟังก์ชันคืนเอกสารใหม่ (ไม่แก้ของเดิม) และตรวจว่าข้อความของทุก span ยังตรงกับก่อนแปลง
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "synth"))
from pools import PRODUCTS  # noqa: E402
from strip_cues import strip_doc  # noqa: E402

_ALNUM = "23456789cfghjmpqrvwx"


def public_id(r):
    """รหัสสาธารณะแบบสุ่ม (ไม่มี CVE โดยตั้งใจ)"""
    k = r.randrange(9)
    if k == 0:
        return f"CWE-{r.randint(20, 1400)}"
    if k == 1:
        return f"KB{r.randint(4000000, 5059999)}"
    if k == 2:
        return f"MS{r.randint(8, 17):02d}-{r.randint(1, 120):03d}"
    if k == 3:
        return f"RFC {r.randint(791, 9500)}"
    if k == 4:
        return f"USN-{r.randint(4000, 7200)}-{r.randint(1, 3)}"
    if k == 5:
        return f"RHSA-{r.randint(2019, 2025)}:{r.randint(1, 9999):04d}"
    if k == 6:
        return f"DSA-{r.randint(4000, 5800)}-1"
    if k == 7:
        return "GHSA-" + "-".join("".join(r.choice(_ALNUM) for _ in range(4)) for _ in range(3))
    return f"CAPEC-{r.randint(1, 700)}"


PUBLIC_SENTENCES = [
    "ทีมได้ติดตั้ง patch ตาม {id} บน {prod} เรียบร้อยแล้ว",
    "ผลการสแกนพบจุดอ่อนประเภท {id} และ {id2} ในโมดูลเดิม",
    "Remediation for {id} is scheduled in the next maintenance window.",
    "การเชื่อมต่อทั้งหมดต้องเป็นไปตาม {id}",
    "The vendor advisory {id} affects {prod}; apply the fix before go-live.",
    "ตรวจสอบรายการ {id} ของผู้ผลิตก่อนขึ้นระบบจริง",
    "Security bulletin {id} และ {id2} แก้ไขแล้วในรุ่นล่าสุดของ {prod}",
    "ระบบเดิมยังไม่ได้ปิดช่องโหว่ {id} จึงต้องอัปเดต {prod}",
    "Pen-test findings: {id}, {id2} (medium) - fixed in release 2.3",
    "อ้างอิง {id} สำหรับรูปแบบ header ของ API",
]


def _fill(r, tmpl):
    parts, negs, out, i = [], [], "", 0
    vals = {"id": public_id(r), "id2": public_id(r), "prod": r.choice(PRODUCTS)}
    while i < len(tmpl):
        j = tmpl.find("{", i)
        if j < 0:
            out += tmpl[i:]
            break
        k = tmpl.index("}", j)
        out += tmpl[i:j]
        key = tmpl[j + 1:k]
        v = vals[key]
        negs.append([len(out), len(out) + len(v), "PUBLIC_ID" if key != "prod" else "PRODUCT"])
        out += v
        i = k + 1
    return out, negs


def public_negs(doc, r, p=0.5, max_n=2):
    """ด้วยความน่าจะเป็น p แทรก 1..max_n บรรทัดที่มีรหัสสาธารณะ ที่ต้นบรรทัดซึ่งไม่มี span คร่อม"""
    if r.random() >= p:
        return doc
    text = doc["text"]
    spans = [list(s) for s in doc["spans"]]
    negs = [list(n) for n in doc.get("negs") or []]
    occ = [(s[0], s[1]) for s in spans + negs]
    starts = [i for i in range(1, len(text)) if text[i - 1] == "\n" and not any(a < i < b for a, b in occ)]
    if not starts:
        return doc
    for pos in sorted(r.sample(starts, min(len(starts), r.randint(1, max_n))), reverse=True):
        line, new_negs = _fill(r, r.choice(PUBLIC_SENTENCES))
        line += "\n"
        n = len(line)
        text = text[:pos] + line + text[pos:]
        spans = [[s[0] + n, s[1] + n] + s[2:] if s[0] >= pos else s for s in spans]
        negs = [[x[0] + n, x[1] + n] + x[2:] if x[0] >= pos else x for x in negs]
        negs += [[pos + a, pos + b, k] for a, b, k in new_negs]
    out = dict(doc, text=text, spans=spans, negs=sorted(negs))
    _check(doc, out)
    return out


def cue_drop(doc, r, p=0.5):
    out, _ = strip_doc(doc, select=lambda span: r.random() < p)
    _check(doc, out)
    return out


def _check(old, new):
    for (s0, e0, *_), (s1, e1, *_) in zip(old["spans"], new["spans"]):
        assert old["text"][s0:e0] == new["text"][s1:e1], (old["text"][s0:e0], new["text"][s1:e1])


def augment(docs, seed, aug_cue=0.0, aug_pub=0.0):
    """แปลงทั้งชุด train ครั้งเดียว (static) ด้วย RNG ที่ผูกกับ seed ของ run ทำซ้ำได้"""
    if not aug_cue and not aug_pub:
        return docs
    r = random.Random(f"aug-{seed}")
    out = []
    for d in docs:
        if aug_cue:
            d = cue_drop(d, r, aug_cue)
        if aug_pub:
            d = public_negs(d, r, aug_pub)
        out.append(d)
    return out


if __name__ == "__main__":
    import json
    from collections import Counter
    docs = [json.loads(l) for l, _ in zip(open("data/synth_v2/train.jsonl", encoding="utf-8"), range(2000))]
    new = augment(docs, 1, aug_cue=0.5, aug_pub=0.5)
    print("ตัวอักษรเปลี่ยน:", sum(len(a["text"]) for a in new) - sum(len(a["text"]) for a in docs))
    print("ตัวหลอกใหม่:", Counter(n[2] for d in new for n in d["negs"]) - Counter(n[2] for d in docs for n in d["negs"]))
    ex = next(d for d in new if any(n[2] == "PUBLIC_ID" for n in d["negs"]))
    s, e, _ = next(n for n in ex["negs"] if n[2] == "PUBLIC_ID")
    print("ตัวอย่าง:", repr(ex["text"][max(0, s - 60):e + 40]))
