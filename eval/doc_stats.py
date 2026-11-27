"""สรุปลักษณะของไฟล์ทดสอบ โดยไม่พิมพ์เนื้อหา (ทุกอย่างทำในเครื่อง)

ใช้:  python eval/doc_stats.py data/real
พิมพ์ต่อไฟล์: ชนิด, จำนวนตัวอักษร, สัดส่วนไทย/อังกฤษ, จำนวนหน้า/ชีต/สไลด์, จำนวนรูป, PDF มีชั้นข้อความหรือไม่
"""
import re
import sys
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


def read_docx(p):
    import docx
    d = docx.Document(str(p))
    parts = [x.text for x in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            parts += [c.text for c in row.cells]
    for s in d.sections:
        parts += [x.text for x in s.header.paragraphs] + [x.text for x in s.footer.paragraphs]
    return "\n".join(parts), f"{len(d.tables)} ตาราง"


def read_xlsx(p):
    import openpyxl
    wb = openpyxl.load_workbook(str(p), read_only=True, data_only=True)
    parts, hidden = [], 0
    for ws in wb.worksheets:
        if ws.sheet_state != "visible":
            hidden += 1
        for row in ws.iter_rows(values_only=True):
            parts += [str(v) for v in row if v is not None]
    return "\n".join(parts), f"{len(wb.worksheets)} ชีต (ซ่อน {hidden})"


def read_pptx(p):
    from pptx import Presentation
    pr = Presentation(str(p))
    parts, notes = [], 0
    for s in pr.slides:
        for sh in s.shapes:
            if sh.has_text_frame:
                parts.append(sh.text_frame.text)
            if getattr(sh, "has_table", False) and sh.has_table:
                for row in sh.table.rows:
                    parts += [c.text for c in row.cells]
        if s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip():
            notes += 1
            parts.append(s.notes_slide.notes_text_frame.text)
    return "\n".join(parts), f"{len(pr.slides)} สไลด์ (มี notes {notes})"


def read_pdf(p):
    import fitz
    doc = fitz.open(str(p))
    parts, no_text = [], 0
    for page in doc:
        t = page.get_text()
        if len(t.strip()) < 30:
            no_text += 1
        parts.append(t)
    return "\n".join(parts), f"{len(doc)} หน้า (ไม่มีชั้นข้อความ {no_text})"


def count_images(p):
    if p.suffix.lower() in (".docx", ".xlsx", ".pptx", ".xlsm"):
        try:
            with zipfile.ZipFile(p) as z:
                return sum(1 for n in z.namelist() if "/media/" in n)
        except zipfile.BadZipFile:
            return 0
    if p.suffix.lower() == ".pdf":
        import fitz
        return sum(len(pg.get_images()) for pg in fitz.open(str(p)))
    return 0


READERS = {".docx": read_docx, ".xlsx": read_xlsx, ".xlsm": read_xlsx, ".pptx": read_pptx, ".pdf": read_pdf}


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/real")
    tot = {"files": 0, "chars": 0, "images": 0, "unreadable": 0}
    for i, p in enumerate(sorted(x for x in root.rglob("*") if x.is_file()), 1):
        ext = p.suffix.lower()
        tot["files"] += 1
        try:
            if ext in READERS:
                text, extra = READERS[ext](p)
            elif ext == ".txt":
                text, extra = p.read_text(encoding="utf-8", errors="replace"), ""
            else:
                tot["unreadable"] += 1
                print(f"{i:2d} {p.parent.name:18s} {ext:5s} ยังไม่มีตัวอ่านไฟล์ชนิดนี้")
                continue
        except Exception as e:
            tot["unreadable"] += 1
            print(f"{i:2d} {p.parent.name:18s} {ext:5s} อ่านไม่ได้: {type(e).__name__}")
            continue
        th = len(re.findall(r"[฀-๿]", text))
        en = len(re.findall(r"[A-Za-z]", text))
        imgs = count_images(p)
        tot["chars"] += len(text)
        tot["images"] += imgs
        ratio = f"ไทย {th / (th + en):.0%}" if th + en else "ไม่มีตัวอักษร"
        print(f"{i:2d} {p.parent.name:18s} {ext:5s} {len(text):8,d} ตัวอักษร  {ratio:9s} รูป {imgs:3d}  {extra}")
    print(f"\nรวม {tot['files']} ไฟล์  {tot['chars']:,} ตัวอักษร  รูป {tot['images']}  อ่านไม่ได้ {tot['unreadable']}")


if __name__ == "__main__":
    main()
