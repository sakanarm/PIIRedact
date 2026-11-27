"""ขั้น 1: ดึงข้อความจากโฟลเดอร์เอกสารจริง แล้วตัดเป็นท่อนสำหรับติดป้าย (ทำในเครื่องเท่านั้น)

ใช้:  .venv/Scripts/python annotate/extract.py --src data/real --out data/real_work
เขียน (ในเครื่อง):
  docs.jsonl    {id, kind, text, blocks}           ทั้งเอกสาร (ใช้ตอนให้ Qwen สรุปบริบท)
  chunks.jsonl  {id, doc, start, end, text, locs}   ท่อนละ ~2,000 ตัวอักษร ตัดที่ขอบ block
  files.tsv     doc id -> path จริง                  ไว้ให้คนตรวจเปิดไฟล์ต้นฉบับ
พิมพ์เฉพาะตัวเลขสรุปตามชนิดไฟล์ ไม่พิมพ์ชื่อไฟล์หรือเนื้อหา (ชื่อไฟล์มักมีรหัสลูกค้า)
id ของเอกสาร = sha1 ของ path ภายในโฟลเดอร์ จึงคงเดิมเมื่อรันซ้ำ
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from readers import READERS, TEXT_EXT, assemble, read_file  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SKIP_DIRS = {".git", "__pycache__", "~$"}


def doc_id(rel):
    return hashlib.sha1(rel.replace("\\", "/").encode("utf-8")).hexdigest()[:10]


def chunk(text, offs, target=2000, hard=4000):
    """ตัดเป็นท่อนต่อเนื่อง: สะสม block จนยาว >= target; block ที่ยาวเกิน hard ตัดที่ขึ้นบรรทัด / ช่องว่าง"""
    pieces = []
    for s, e, loc in offs:
        while e - s > hard:
            cut = text.rfind("\n", s + target // 2, s + hard)
            if cut < 0:
                cut = text.rfind(" ", s + target // 2, s + hard)
            if cut < 0:
                cut = s + hard
            pieces.append((s, cut, loc))
            s = cut
            while s < e and text[s].isspace():
                s += 1
        if e > s:
            pieces.append((s, e, loc))
    out, cur = [], []
    for p in pieces:
        if cur and p[1] - cur[0][0] > hard:
            out.append(cur)
            cur = []
        cur.append(p)
        if cur[-1][1] - cur[0][0] >= target:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [(c[0][0], c[-1][1], [c[0][2], c[-1][2]]) for c in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/real")
    ap.add_argument("--out", default="data/real_work")
    ap.add_argument("--target", type=int, default=2000, help="ความยาวท่อน (ตัวอักษร)")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in src.rglob("*") if p.is_file()
                   and not any(part in SKIP_DIRS or part.startswith("~$") for part in p.parts))
    st = defaultdict(Counter)
    info_tot = Counter()
    n_docs = n_chunks = 0
    with open(out / "docs.jsonl", "w", encoding="utf-8") as fd, \
         open(out / "chunks.jsonl", "w", encoding="utf-8") as fc, \
         open(out / "files.tsv", "w", encoding="utf-8") as ff:
        for p in files:
            ext = p.suffix.lower()
            rel = str(p.relative_to(src))
            st[ext]["files"] += 1
            if ext not in READERS and ext not in TEXT_EXT:
                st[ext]["no_reader"] += 1
                continue
            try:
                blocks, info = read_file(p)
            except Exception as e:  # noqa: BLE001
                st[ext][f"error:{type(e).__name__}"] += 1
                continue
            text, offs = assemble(blocks)
            if len(re.findall(r"[A-Za-z฀-๿]", text)) < 50:
                st[ext]["empty"] += 1
                continue
            did = doc_id(rel)
            for k, v in info.items():
                if isinstance(v, int):
                    info_tot[k] += v
            fd.write(json.dumps({"id": did, "kind": ext.lstrip("."), "text": text, "blocks": offs},
                                ensure_ascii=False) + "\n")
            ff.write(f"{did}\t{p.resolve()}\n")
            n_docs += 1
            st[ext]["ok"] += 1
            st[ext]["chars"] += len(text)
            for k, (s, e, locs) in enumerate(chunk(text, offs, a.target)):
                fc.write(json.dumps({"id": f"{did}-{k:03d}", "doc": did, "start": s, "end": e,
                                     "text": text[s:e], "locs": locs}, ensure_ascii=False) + "\n")
                n_chunks += 1
                st[ext]["chunks"] += 1

    print(f"{'ชนิด':6s} {'ไฟล์':>5s} {'อ่านได้':>7s} {'ตัวอักษร':>10s} {'ท่อน':>5s}  อื่น ๆ")
    for ext, c in sorted(st.items(), key=lambda x: -x[1]["files"]):
        other = {k: v for k, v in c.items() if k not in ("files", "ok", "chars", "chunks")}
        print(f"{ext or '(ไม่มี)':6s} {c['files']:5d} {c['ok']:7d} {c['chars']:10,d} {c['chunks']:5d}  {other or ''}")
    print(f"\nรวม {n_docs} เอกสาร {sum(c['chars'] for c in st.values()):,} ตัวอักษร {n_chunks} ท่อน -> {out}")
    print("ข้อมูลไฟล์:", dict(info_tot))


if __name__ == "__main__":
    main()
