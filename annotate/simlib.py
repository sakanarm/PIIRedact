"""ของใช้ร่วมของการจำลองข้อมูลจากเอกสารจริง 3 ระดับ (surrogate.py = C, skeleton.py = B, profile.py = A)

work dir มีรูปแบบเดียวกับ data/real_work (ผลของ extract.py + sample.py):
  sample.jsonl            ท่อนที่จะติดป้าย {id, doc, order, start, end, text, ...}
  docs.jsonl              เอกสารเต็ม {id, kind, text, ...}
  files.tsv               id<TAB>path ของไฟล์ต้นฉบับ (ใช้หาหมวดจากโฟลเดอร์หลัง real/)
  gold_<ชื่อ>.jsonl       ป้ายที่คนติด (server.py) {id, spans [[s, e, TYPE, src]], status}
  prelabels.jsonl         ป้ายร่าง Qwen, prelabels_rules.jsonl ป้ายร่างกฎ
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("ner", "ner/synth", "eval", "annotate"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

from labels import TYPES  # noqa: E402
from score import thai_share  # noqa: E402


def load_jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


def write_jsonl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def is_real_path(p):
    """โฟลเดอร์ที่มาจากเอกสารจริง (ชื่อขึ้นต้นด้วย real) ห้ามพิมพ์เนื้อหา ห้ามส่งขึ้น Colab"""
    return any(part.lower().startswith("real") for part in Path(p).resolve().parts)


def load_files(work):
    files = {}
    p = Path(work) / "files.tsv"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            k, _, v = line.rstrip("\n").partition("\t")
            if k:
                files[k] = v
    return files


def category(path, kind="?"):
    """หมวดเอกสาร = ชื่อโฟลเดอร์ถัดจาก real/ หรือ sim/ (email, mom, proposal_contract, ...) ถ้าไม่มีใช้ชนิดไฟล์"""
    parts = re.split(r"[\\/]+", path or "")
    for i, part in enumerate(parts[:-1]):
        if part.lower() in ("real", "sim") and i + 1 < len(parts) - 1:
            return parts[i + 1]
    return kind or "?"


def load_work(work):
    work = Path(work)
    chunks = sorted(load_jsonl(work / "sample.jsonl"), key=lambda c: c.get("order", 0))
    docs = {d["id"]: d for d in load_jsonl(work / "docs.jsonl")}
    files = load_files(work)
    cats = {}
    for did, d in docs.items():
        cats[did] = category(files.get(did, ""), d.get("kind", "?"))
    for c in chunks:
        cats.setdefault(c["doc"], category(files.get(c["doc"], ""), "?"))
    return chunks, docs, cats


def load_labels(work, gold):
    """ป้ายต่อท่อน {chunk_id: [[s, e, TYPE], ...]} จาก gold_<ชื่อ> / final / qwen / rules ข้ามท่อนที่ถูก skip"""
    work = Path(work)
    fn = {"qwen": "prelabels.jsonl", "rules": "prelabels_rules.jsonl"}.get(gold, f"gold_{gold}.jsonl")
    out = {}
    for r in load_jsonl(work / fn):
        if r.get("status") == "skip":
            continue
        out[r["id"]] = [[int(s), int(e), t] for s, e, t, *_ in r["spans"] if t in TYPES]
    return out, fn


def lang_of(share):
    return "th" if share >= 0.7 else "en" if share < 0.3 else "mix"


def synth_record(rid, text, spans, doc_type, generator, split, **extra):
    """แถวรูปแบบเดียวกับ data/synth_v2 ใช้กับ ner/score.py และ eval ได้ทันที"""
    sh = thai_share(text)
    rec = {"id": rid, "text": text, "spans": spans, "negs": [], "doc_type": doc_type, "lang": lang_of(sh),
           "th_share": round(sh, 3), "generator": generator, "split": split}
    rec.update(extra)
    return rec
