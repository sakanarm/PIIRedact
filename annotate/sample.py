"""ขั้น 2: สุ่มท่อนที่จะติดป้ายเป็นชุดทดสอบเอกสารจริง (ใช้ทดสอบเท่านั้น ไม่ใช้ train)

ใช้:  .venv/Scripts/python annotate/sample.py --work data/real_work --chars 120000
- สุ่มแบบวนทีละเอกสาร (round-robin) ให้กระจายครบทุกไฟล์ จำกัดไม่เกิน --per-doc ท่อนต่อเอกสาร
- ข้ามท่อนที่มีตัวอักษรน้อย และท่อนที่ซ้ำหรือเกือบซ้ำกับท่อนที่เลือกแล้ว (เอกสารหลายเวอร์ชันมักซ้ำกัน)
- สุ่มแบบไม่ดูเนื้อหาว่ามีข้อมูลลับหรือไม่ ตัวเลขการรั่วจึงสะท้อนเอกสารทั่วไป ไม่ถูกดันด้วยการเลือกท่อนที่มีข้อมูลเยอะ
ท่อนที่เลือกแล้วจะคงลำดับเดิมเมื่อรันซ้ำ (seed เดิม) เพิ่ม --chars ภายหลังได้โดยท่อนเดิมยังอยู่หน้าเหมือนเดิม
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


def shingles(text, k=8):
    t = re.sub(r"\s+", " ", text.lower())
    return {hash(t[i:i + k]) for i in range(0, max(1, len(t) - k + 1), 3)}


def thai_share(text):
    th = len(re.findall(r"[฀-๿]", text))
    en = len(re.findall(r"[A-Za-z]", text))
    return th / (th + en) if th + en else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/real_work")
    ap.add_argument("--chars", type=int, default=120000)
    ap.add_argument("--per-doc", type=int, default=8)
    ap.add_argument("--min-letters", type=int, default=200)
    ap.add_argument("--dup", type=float, default=0.6, help="Jaccard ที่ถือว่าเกือบซ้ำ")
    ap.add_argument("--seed", type=int, default=2569)
    a = ap.parse_args()
    work = Path(a.work)
    chunks = [json.loads(l) for l in open(work / "chunks.jsonl", encoding="utf-8")]
    kind = {json.loads(l)["id"]: json.loads(l)["kind"] for l in open(work / "docs.jsonl", encoding="utf-8")}

    # manifest.csv ของ TOR สาธารณะเป็นข้อมูลที่มา ไม่ใช่เอกสาร ไม่สุ่มมาติดป้าย
    meta = set()
    if (work / "files.tsv").exists():
        for line in open(work / "files.tsv", encoding="utf-8"):
            k, _, v = line.rstrip("\n").partition("\t")
            if re.split(r"[\\/]+", v)[-1].lower() == "manifest.csv":
                meta.add(k)

    r = random.Random(a.seed)
    by_doc = defaultdict(list)
    skipped = Counter()
    for c in chunks:
        if c["doc"] in meta:
            continue
        if len(re.findall(r"[A-Za-z฀-๿]", c["text"])) < a.min_letters:
            skipped["ตัวอักษรน้อย"] += 1
            continue
        by_doc[c["doc"]].append(c)
    docs = sorted(by_doc)
    r.shuffle(docs)
    for d in docs:
        r.shuffle(by_doc[d])

    chosen, sh, total, rnd = [], [], 0, 0
    while total < a.chars and rnd < a.per_doc:
        for d in docs:
            if total >= a.chars:
                break
            while len(by_doc[d]) > 0:
                c = by_doc[d].pop()
                s = shingles(c["text"])
                if any(len(s & x) / max(1, len(s | x)) > a.dup for x in sh):
                    skipped["เกือบซ้ำ"] += 1
                    continue
                chosen.append(c)
                sh.append(s)
                total += len(c["text"])
                break
        rnd += 1

    with open(work / "sample.jsonl", "w", encoding="utf-8") as f:
        for i, c in enumerate(chosen):
            f.write(json.dumps(dict(c, order=i), ensure_ascii=False) + "\n")

    th = [thai_share(c["text"]) for c in chosen]
    bins = Counter(min(4, int(x * 5)) for x in th)
    print(f"เลือก {len(chosen)} ท่อน {total:,} ตัวอักษร จาก {len({c['doc'] for c in chosen})}/{len(kind)} เอกสาร")
    print("ตามชนิดไฟล์:", dict(Counter(kind[c["doc"]] for c in chosen)))
    print("สัดส่วนไทย:", {f"{b * 20}-{b * 20 + 20}%": bins[b] for b in range(5)})
    print("ข้าม:", dict(skipped))
    print(f"-> {work / 'sample.jsonl'}")


if __name__ == "__main__":
    main()
