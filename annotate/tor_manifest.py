"""ตรวจโฟลเดอร์ TOR สาธารณะก่อนติดป้าย: ไฟล์ครบตาม manifest, ข้อมูลที่มาครบ, PDF ดึงข้อความไทยได้

ใช้:
  .venv/Scripts/python annotate/tor_manifest.py --init     สร้าง data/tor/manifest.csv (หัวคอลัมน์) ถ้ายังไม่มี
  .venv/Scripts/python annotate/tor_manifest.py            ตรวจ

คอลัมน์ของ manifest.csv (UTF-8, แถวละ 1 ไฟล์):
  file            ชื่อไฟล์ใน data/tor/
  url             ลิงก์ที่ดาวน์โหลด (หน้าประกาศใน e-GP หรือเว็บหน่วยงาน)
  agency          ชื่อหน่วยงานผู้ว่าจ้าง
  agency_type     กระทรวง/กรม | รัฐวิสาหกิจ | องค์การมหาชน | มหาวิทยาลัย | ท้องถิ่น | อื่น ๆ
  fiscal_year     ปีงบประมาณ พ.ศ. (2566-2569)
  egp_project_no  เลขที่โครงการใน e-GP (ถ้ามี)
  downloaded      วันที่ดาวน์โหลด YYYY-MM-DD
  notes           หมายเหตุ

TOR เป็นเอกสารเปิดเผย สคริปต์นี้จึงพิมพ์ชื่อไฟล์ได้ (ไม่ใช้กับ data/real)
"""
import argparse
import csv
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readers import READERS, assemble, read_file  # noqa: E402
from simlib import is_real_path  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

COLS = ["file", "url", "agency", "agency_type", "fiscal_year", "egp_project_no", "downloaded", "notes"]
REQUIRED = ["file", "url", "agency", "agency_type", "fiscal_year", "downloaded"]
AGENCY_TYPES = {"กระทรวง/กรม", "รัฐวิสาหกิจ", "องค์การมหาชน", "มหาวิทยาลัย", "ท้องถิ่น", "อื่น ๆ"}
YEARS = range(2566, 2570)
THAI = re.compile(r"[฀-๿]")
PUA = re.compile(r"[-]")  # ฟอนต์ไทยรุ่นเก่าเก็บวรรณยุกต์ที่เลื่อนตำแหน่งไว้ช่วงนี้ ดึงออกมาแล้วอ่านไม่ได้
# สระหน้า (เ แ โ ใ ไ) ตามด้วยสระบนหรือวรรณยุกต์ทันที = ลำดับอักษรเพี้ยนจากการดึง PDF
BAD_ORDER = re.compile(r"[เ-ไ][ัิ-ฺ็-๎]")


def text_quality(path):
    blocks, info = read_file(path)
    text, _ = assemble(blocks)
    n = len(text)
    th = len(THAI.findall(text))
    return {"chars": n, "thai": th / n if n else 0.0, "pua": len(PUA.findall(text)) / max(th, 1),
            "bad_order": len(BAD_ORDER.findall(text)) / max(th, 1),
            "pages": info.get("pages"), "pages_no_text": info.get("pages_no_text", 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/tor")
    ap.add_argument("--init", action="store_true")
    a = ap.parse_args()
    d = Path(a.dir)
    if is_real_path(d):
        sys.exit("ใช้กับเอกสารจริงไม่ได้ (สคริปต์นี้พิมพ์ชื่อไฟล์)")
    man = d / "manifest.csv"
    if a.init:
        d.mkdir(parents=True, exist_ok=True)
        if man.exists():
            sys.exit(f"มี {man} แล้ว ไม่เขียนทับ")
        with open(man, "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerow(COLS)
        print(f"สร้าง {man} แล้ว (เปิดด้วย Excel ได้ บันทึกเป็น CSV UTF-8)")
        return
    if not man.exists():
        sys.exit(f"ไม่พบ {man} รันด้วย --init ก่อน")

    with open(man, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    files = sorted(p.name for p in d.iterdir()
                   if p.is_file() and p.suffix.lower() in READERS and p.name != man.name)
    listed = [r.get("file", "").strip() for r in rows]
    problems = []
    for x in sorted(set(files) - set(listed)):
        problems.append(f"ไฟล์ไม่อยู่ใน manifest: {x}")
    for x in sorted(set(listed) - set(files)):
        problems.append(f"manifest มีแต่ไม่พบไฟล์: {x}")
    for x, c in Counter(listed).items():
        if c > 1:
            problems.append(f"manifest ซ้ำ {c} แถว: {x}")

    for i, r in enumerate(rows, 2):
        tag = f"แถว {i} ({r.get('file', '')})"
        miss = [c for c in REQUIRED if not (r.get(c) or "").strip()]
        if miss:
            problems.append(f"{tag} ขาด {', '.join(miss)}")
        if r.get("url") and not r["url"].strip().lower().startswith(("http://", "https://")):
            problems.append(f"{tag} url ไม่ขึ้นต้นด้วย http")
        if r.get("agency_type") and r["agency_type"].strip() not in AGENCY_TYPES:
            problems.append(f"{tag} agency_type ต้องเป็นหนึ่งใน {sorted(AGENCY_TYPES)}")
        y = (r.get("fiscal_year") or "").strip()
        if y and (not y.isdigit() or int(y) not in YEARS):
            problems.append(f"{tag} fiscal_year ควรอยู่ระหว่าง 2566-2569")
        if r.get("downloaded") and not re.fullmatch(r"20\d\d-\d\d-\d\d", r["downloaded"].strip()):
            problems.append(f"{tag} downloaded ต้องเป็น YYYY-MM-DD")

    hashes, total = {}, 0
    print(f"{'ไฟล์':40s} {'หน้า':>4s} {'ไม่มีข้อความ':>11s} {'ตัวอักษร':>9s} {'ไทย':>5s} {'PUA':>6s} {'ลำดับเพี้ยน':>10s}")
    for x in files:
        p = d / x
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h in hashes:
            problems.append(f"ไฟล์ซ้ำกัน (เนื้อหาเดียวกัน): {x} = {hashes[h]}")
        hashes[h] = x
        try:
            q = text_quality(p)
        except Exception as e:  # noqa: BLE001
            problems.append(f"อ่านไม่ได้: {x} ({type(e).__name__})")
            continue
        total += q["chars"]
        print(f"{x[:40]:40s} {q['pages'] or '-':>4} {q['pages_no_text']:>11d} {q['chars']:>9,d} "
              f"{q['thai']:>5.0%} {q['pua']:>6.1%} {q['bad_order']:>10.2%}")
        if q["pages"] and q["pages_no_text"] > q["pages"] / 2:
            problems.append(f"{x}: น่าจะเป็น PDF สแกน ({q['pages_no_text']}/{q['pages']} หน้าไม่มีข้อความ) ใช้ไม่ได้")
        elif q["chars"] < 1000:
            problems.append(f"{x}: ข้อความน้อยเกินไป ({q['chars']} ตัวอักษร)")
        if q["pua"] > 0.005:
            problems.append(f"{x}: ฟอนต์ไทยรุ่นเก่า ดึงวรรณยุกต์ไม่ได้ {q['pua']:.1%} ใช้ไม่ได้ หาไฟล์ docx หรือ PDF รุ่นอื่น")
        if q["bad_order"] > 0.01:
            problems.append(f"{x}: ลำดับสระเพี้ยน {q['bad_order']:.1%} ตรวจด้วยตาก่อนใช้")

    ok = [r for r in rows if r.get("file", "").strip() in files]
    print(f"\nไฟล์ {len(files)} (เป้า 30-50) ตัวอักษรรวม {total:,} (ราว {total // 2000} ท่อน)")
    print("หน่วยงานไม่ซ้ำ:", len({r['agency'].strip() for r in ok if r.get('agency')}))
    print("ประเภทหน่วยงาน:", dict(Counter(r.get("agency_type", "").strip() or "?" for r in ok)))
    print("ปีงบประมาณ:", dict(sorted(Counter(r.get("fiscal_year", "").strip() or "?" for r in ok).items())))
    agency_max = max(Counter(r.get("agency", "").strip() for r in ok).values(), default=0)
    if agency_max > 3:
        problems.append(f"มีหน่วยงานเดียวกันถึง {agency_max} ไฟล์ ควรไม่เกิน 3 เพื่อไม่ให้ชุดเอียง")
    print(f"\nปัญหา {len(problems)} ข้อ")
    for x in problems:
        print(" -", x)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
