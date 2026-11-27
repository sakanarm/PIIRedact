"""แพ็กโค้ด + ข้อมูลสังเคราะห์เป็น zip สำหรับอัปโหลดขึ้น Google Drive แล้วใช้บน Colab

ใส่เฉพาะ: ner/*.py, ner/synth/*.py, ner/*.ipynb, data/synth/*.jsonl (รอบ 1), data/synth_v2/*.jsonl (รอบ 2)
ไม่ยอมแพ็กถ้า: ไฟล์อยู่ใต้ data/real หรือมีระเบียนที่ไม่ได้มาจากตัวสร้างสังเคราะห์ที่รู้จัก

ใช้:  .venv/Scripts/python ner/pack_colab.py   ->  dist/piiredact_colab.zip
"""
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_GENERATORS = ("template-", "llm-", "cases_it")
FORBIDDEN_PARTS = {"real"}


def check_data(path):
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            g = json.loads(line).get("generator", "")
            if not g.startswith(ALLOWED_GENERATORS):
                sys.exit(f"หยุด: {path.name} บรรทัด {n} มี generator='{g}' ซึ่งไม่ใช่ข้อมูลสังเคราะห์ที่รู้จัก")
    return n


def main():
    files = sorted((ROOT / "ner").glob("*.py")) + sorted((ROOT / "ner" / "synth").glob("*.py"))
    files += sorted((ROOT / "ner").glob("*.ipynb"))
    data = sorted((ROOT / "data" / "synth").glob("*.jsonl")) + sorted((ROOT / "data" / "synth_v2").glob("*.jsonl"))
    if not data:
        sys.exit("ไม่พบ data/synth*/*.jsonl  รัน ner/synth/generate.py และ ner/synth/from_cases.py ก่อน")
    for p in files + data:
        rel = p.relative_to(ROOT)
        if any(part.lower().startswith(tuple(FORBIDDEN_PARTS)) for part in rel.parts[:-1]):  # real, real_work, ...
            sys.exit(f"หยุด: {rel} อยู่ในโฟลเดอร์ต้องห้าม")
    out = ROOT / "dist" / "piiredact_colab.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT).as_posix())
        for p in data:
            n = check_data(p)
            z.write(p, p.relative_to(ROOT).as_posix())
            print(f"  {p.relative_to(ROOT).as_posix()}: {n} เอกสาร")
    print(f"{len(files)} ไฟล์โค้ด + {len(data)} ไฟล์ข้อมูล -> {out}  ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
