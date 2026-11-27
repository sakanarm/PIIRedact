"""Rebuild the text of the PIIRedact public TOR test set from the source PDFs.

The release holds span annotations only (tor_test_spans.jsonl), not the TOR text, because the
documents belong to the agencies that published them. To get the text:

  1. pip install pymupdf
  2. Download the PDFs listed in sources.csv (column url) into one folder,
     or let this script do it with --download.
  3. python rebuild_tor.py --pdf-dir PDFS --out tor_test.jsonl

PDFs are matched to sources.csv by SHA-256, so file names do not matter. Text is extracted the
same way as in the paper (PyMuPDF page text, cleaned, pages joined by a newline), and every chunk
is checked against its text_sha256. Chunks that do not match are left out unless --keep-mismatch
is given, because their span offsets would point to the wrong characters.

Output lines: {"id", "doc", "text", "spans": [[start, end, TYPE], ...]}; offsets are into "text".
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Some Thai PDFs draw vowels and tone marks with Private Use Area glyphs; map them back.
THAI_PUA = {0xF700: "ฐ", 0xF701: "ิ", 0xF702: "ี", 0xF703: "ึ", 0xF704: "ื",
            0xF705: "่", 0xF706: "้", 0xF707: "๊", 0xF708: "๋", 0xF709: "์",
            0xF70A: "่", 0xF70B: "้", 0xF70C: "๊", 0xF70D: "๋", 0xF70E: "์",
            0xF70F: "ญ", 0xF710: "ั", 0xF711: "ํ", 0xF712: "็", 0xF713: "่",
            0xF714: "้", 0xF715: "๊", 0xF716: "๋", 0xF717: "์", 0xF718: "ุ",
            0xF719: "ู", 0xF71A: "ฺ"}


def clean(s):
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n").replace("\x0b", "\n").replace("\x07", "")
    s = s.replace("\xa0", " ").replace("​", "")
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def pdf_text(path):
    import pymupdf
    doc = pymupdf.open(str(path))
    pages = [clean(page.get_text()).translate(THAI_PUA) for page in doc]
    doc.close()
    return "\n".join(t for t in pages if t)


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def download(sources, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for r in sources:
        dst = folder / f"{r['doc']}.pdf"
        if dst.exists() and sha256(dst.read_bytes()) == r["pdf_sha256"]:
            continue
        try:
            req = urllib.request.Request(r["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                dst.write_bytes(resp.read())
            print(f"downloaded {r['doc']}")
        except Exception as e:  # noqa: BLE001
            print(f"download failed {r['doc']}: {type(e).__name__} {r['url']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", required=True, help="folder with the source PDFs")
    ap.add_argument("--out", default="tor_test.jsonl")
    ap.add_argument("--spans", default=str(HERE / "tor_test_spans.jsonl"))
    ap.add_argument("--sources", default=str(HERE / "sources.csv"))
    ap.add_argument("--download", action="store_true", help="download missing PDFs from sources.csv first")
    ap.add_argument("--keep-mismatch", action="store_true", help="also write chunks whose text hash does not match")
    a = ap.parse_args()

    sources = list(csv.DictReader(open(a.sources, encoding="utf-8")))
    folder = Path(a.pdf_dir)
    if a.download:
        download(sources, folder)
    by_hash = {sha256(p.read_bytes()): p for p in folder.glob("*") if p.suffix.lower() == ".pdf"}
    text = {}
    for r in sources:
        p = by_hash.get(r["pdf_sha256"])
        if p is None:
            print(f"missing PDF for {r['doc']} ({r['file']}): {r['url']}")
            continue
        text[r["doc"]] = pdf_text(p)
        if sha256(text[r["doc"]].encode("utf-8")) != r["text_sha256"]:
            print(f"text of {r['doc']} differs from the paper (different PyMuPDF version?); checking chunks one by one")

    n = ok = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for line in open(a.spans, encoding="utf-8"):
            c = json.loads(line)
            n += 1
            if c["doc"] not in text:
                continue
            t = text[c["doc"]][c["start"]:c["end"]]
            good = sha256(t.encode("utf-8")) == c["text_sha256"]
            ok += good
            if good or a.keep_mismatch:
                rec = {"id": c["id"], "doc": c["doc"], "text": t, "spans": c["spans"]}
                if not good:
                    rec["text_matches"] = False
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{ok}/{n} chunks rebuilt and verified -> {a.out}")
    sys.exit(0 if ok == n else 1)


if __name__ == "__main__":
    main()
