"""ชุดทดสอบ TOR สาธารณะสำหรับเผยแพร่ แบบป้ายอย่างเดียว (standoff) ไม่มีข้อความ TOR อยู่ในไฟล์
เพราะ TOR แจกต่อไม่ได้ ผู้ใช้โหลด PDF จาก URL ต้นทางเอง แล้วรัน rebuild_tor.py สร้างข้อความกลับมา

ใช้เฉพาะ TOR สาธารณะ (data/tor_pub_work) เท่านั้น ห้ามใช้กับ data/real_work
  .venv/Scripts/python annotate/release_tor.py
-> data/tor_pub_release/tor_test_spans.jsonl  (id, doc, start, end, text_sha256, spans)
   data/tor_pub_release/sources.csv           (doc, file, url, pdf_sha256, text_sha256, agency, fiscal_year_be)
   data/tor_pub_release/rebuild_tor.py, README.md
ตรวจท้ายสคริปต์: สร้างข้อความกลับจาก PDF ในเครื่องแล้วต้องตรงกับ sample.jsonl ทุกท่อน
"""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "annotate"))
from simlib import is_real_path  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
WORK = ROOT / "data" / "tor_pub_work"
OUT = ROOT / "data" / "tor_pub_release"
GOLD = "checked"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    if is_real_path(WORK):
        sys.exit("ปฏิเสธ: ใช้กับ TOR สาธารณะเท่านั้น")
    import pymupdf
    man = {r["file"]: r for r in csv.DictReader(open(ROOT / "data" / "tor_pub" / "manifest.csv", encoding="utf-8-sig"))}
    doc_path = {}
    for line in open(WORK / "files.tsv", encoding="utf-8"):
        k, _, v = line.rstrip("\n").partition("\t")
        doc_path[k] = Path(v)
    doc_text = {d["id"]: d["text"] for d in (json.loads(x) for x in open(WORK / "docs.jsonl", encoding="utf-8"))}
    chunks = {c["id"]: c for c in (json.loads(x) for x in open(WORK / "sample.jsonl", encoding="utf-8"))}
    gold = {r["id"]: r for r in (json.loads(x) for x in open(WORK / f"gold_{GOLD}.jsonl", encoding="utf-8"))}
    if set(gold) != set(chunks):
        sys.exit("ท่อนในเฉลยไม่ตรงกับ sample.jsonl ไม่เขียนไฟล์")

    recs, used, n_sp = [], {}, 0
    for cid in sorted(chunks, key=lambda k: (chunks[k]["doc"], chunks[k]["start"])):
        c = chunks[cid]
        if doc_text[c["doc"]][c["start"]:c["end"]] != c["text"]:
            sys.exit(f"ท่อน {cid} ไม่ตรงกับข้อความเอกสาร ไม่เขียนไฟล์")
        m = man.get(doc_path[c["doc"]].name)
        if not m or not m["url"].startswith("http"):
            sys.exit(f"ท่อน {cid} ไม่มี URL ต้นฉบับ ไม่เขียนไฟล์")
        used[c["doc"]] = m
        spans = sorted(x[:3] for x in gold[cid]["spans"])
        if any(not (0 <= s < e <= len(c["text"])) for s, e, _ in spans):
            sys.exit(f"ท่อน {cid} มีป้ายเกินขอบ ไม่เขียนไฟล์")
        recs.append({"id": cid, "doc": c["doc"], "start": c["start"], "end": c["end"],
                     "text_sha256": sha(c["text"].encode("utf-8")), "spans": spans})
        n_sp += len(spans)

    OUT.mkdir(exist_ok=True)
    with open(OUT / "tor_test_spans.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT / "sources.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc", "file", "url", "pdf_sha256", "text_sha256", "agency", "fiscal_year_be"])
        for d, m in sorted(used.items()):
            w.writerow([d, m["file"], m["url"], sha(doc_path[d].read_bytes()),
                        sha(doc_text[d].encode("utf-8")), m["agency"], m["fiscal_year"]])
    shutil.copy(ROOT / "annotate" / "rebuild_tor.py", OUT / "rebuild_tor.py")
    types = sorted({s[2] for r in recs for s in r["spans"]})
    (OUT / "README.md").write_text(f"""# PIIRedact public TOR test set (annotations only)

{len(recs)} chunks ({n_sp} spans) sampled from {len(used)} public Thai government IT terms of reference (TOR).
The TOR documents belong to the agencies that published them and are **not** included here.
This folder holds only the labels, the public URL of each source PDF, and checksums.

Files
- `tor_test_spans.jsonl`: one chunk per line: `id`, `doc`, `start` and `end` (character offsets of the chunk
  in the extracted document text), `text_sha256` (SHA-256 of the chunk text, UTF-8), and
  `spans` = `[start, end, TYPE]` offsets into the chunk text.
- `sources.csv`: for each document, the source `url`, the SHA-256 of the PDF file and of its extracted text,
  the agency and the fiscal year (Buddhist Era).
- `rebuild_tor.py`: downloads or reads the PDFs, extracts the text the same way as in the paper and checks
  every chunk against its hash.

Rebuild the text
```
pip install pymupdf
python rebuild_tor.py --pdf-dir pdfs --download --out tor_test.jsonl
```
The paper used PyMuPDF {pymupdf.pymupdf_version} (MuPDF {pymupdf.mupdf_version}). Another version may extract slightly
different text; the script then reports which chunks do not match and leaves them out.
If an agency has changed or removed a file, its PDF hash will not match and the script reports it.

Labels ({len(types)} types used: {", ".join(types)}): LLM drafts corrected independently by two domain experts,
disagreements settled by a panel of five LLMs, then an error pass by one expert (see the paper, Section 4.3).
The text is the original text, so scores on the rebuilt file are the same as in the paper.

Licence: the annotations, checksums and script are released under Apache-2.0. The TOR documents are not covered.
""", encoding="utf-8")

    # ไฟล์ที่จะเผยแพร่ต้องไม่มีข้อความ TOR
    for r in (json.loads(x) for x in open(OUT / "tor_test_spans.jsonl", encoding="utf-8")):
        if set(r) != {"id", "doc", "start", "end", "text_sha256", "spans"}:
            sys.exit(f"ปฏิเสธ: tor_test_spans.jsonl มีช่องเกิน {set(r)}")
    extra = sorted(p.name for p in OUT.iterdir() if p.name not in {"tor_test_spans.jsonl", "sources.csv", "rebuild_tor.py", "README.md"})
    if extra:
        sys.exit(f"ปฏิเสธ: ใน {OUT} มีไฟล์อื่น {extra} (ย้ายออกก่อน)")

    # ทดสอบ: สร้างข้อความกลับจาก PDF ในเครื่อง ต้องตรงกับ sample.jsonl และป้ายตรงกับเฉลยทุกท่อน
    with tempfile.TemporaryDirectory() as td:
        pdfs = Path(td) / "pdfs"
        pdfs.mkdir()
        for d in used:
            shutil.copy(doc_path[d], pdfs / f"copy_{d}.pdf")
        out = Path(td) / "tor_test.jsonl"
        res = subprocess.run([sys.executable, str(OUT / "rebuild_tor.py"), "--pdf-dir", str(pdfs), "--out", str(out)],
                             capture_output=True, text=True, encoding="utf-8")
        got = {r["id"]: r for r in (json.loads(x) for x in open(out, encoding="utf-8"))} if out.exists() else {}
        bad = [k for k in chunks if k not in got or got[k]["text"] != chunks[k]["text"]
               or got[k]["spans"] != sorted(x[:3] for x in gold[k]["spans"])]
        print(res.stdout.strip().splitlines()[-1] if res.stdout.strip() else res.stderr[-500:])
        if bad:
            sys.exit(f"ทดสอบสร้างกลับไม่ผ่าน {len(bad)} ท่อน")
    print(f"{len(recs)} ท่อน {n_sp} ช่วง จาก {len(used)} เอกสาร (ไม่มีข้อความ TOR) สร้างกลับตรงทุกท่อน -> {OUT}")


if __name__ == "__main__":
    main()
