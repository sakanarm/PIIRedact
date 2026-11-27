"""อ่านไฟล์เอกสารเป็นข้อความพร้อมตำแหน่งต้นทาง (ทำในเครื่องเท่านั้น ไม่พิมพ์เนื้อหา)

read_file(path) -> (blocks, info)
  blocks = [(loc, text)]  loc บอกที่มา เช่น "p12" ย่อหน้า, "t3r5" ตาราง 3 แถว 5, "Sheet1!r40", "s7" สไลด์, "pg2" หน้า PDF
  info   = ตัวเลขสรุปของไฟล์ (จำนวนหน้า ตาราง ชีตที่ซ่อน หน้าที่ไม่มีชั้นข้อความ ...)
assemble(blocks) -> (text, offsets)  ต่อ block ด้วยขึ้นบรรทัดใหม่ และเก็บช่วงตัวอักษรของแต่ละ block

แถวตารางต่อเซลล์ด้วย " | " (เซลล์ที่ merge กันนับครั้งเดียว) ส่วนที่มักมีชื่อลูกค้าซ่อนอยู่ก็อ่านด้วย:
หัว/ท้ายกระดาษ, text box บนหน้าปก, ชีตที่ซ่อน, speaker notes
"""
import datetime as dt
import re
from pathlib import Path

TEXT_EXT = {".txt", ".csv", ".md", ".log", ".json", ".xml", ".yaml", ".yml", ".ini", ".conf", ".cfg",
            ".sql", ".ps1", ".sh", ".bat", ".properties", ".env", ".html", ".htm"}
MAX_ROWS_PER_SHEET = 5000


def clean(s):
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n").replace("\x0b", "\n").replace("\x07", "")
    s = s.replace("\xa0", " ").replace("​", "")
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, (dt.datetime, dt.date)):
        return v.strftime("%Y-%m-%d")
    return clean(str(v)).replace("\n", " ")


def _row(cells):
    return " | ".join(c for c in cells if c)


# ---------------------------------------------------------------- docx

def read_docx(p):
    import docx
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    d = docx.Document(str(p))
    blocks, n_tab = [], 0

    def table_rows(t, tag):
        for ri, row in enumerate(t.rows, 1):
            seen, cells = [], []
            for c in row.cells:
                if any(x is c._tc for x in seen):  # merge แนวนอนคืนเซลล์เดิมซ้ำ
                    continue
                seen.append(c._tc)
                cells.append(clean(c.text).replace("\n", " "))
            yield f"{tag}r{ri}", _row(cells)

    for el in d.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            blocks.append((f"p{len(blocks) + 1}", clean(Paragraph(el, d).text)))
        elif tag == "tbl":
            n_tab += 1
            blocks += list(table_rows(Table(el, d), f"t{n_tab}"))
    # text box (หน้าปกมักใส่ชื่อลูกค้า / โครงการไว้ในนี้) มีซ้ำใน mc:Fallback จึงตัดตัวซ้ำ
    boxes = []
    for i, el in enumerate(d.element.body.iter(qn("w:txbxContent")), 1):
        t = clean("\n".join("".join(x.text or "" for x in para.iter(qn("w:t"))) for para in el.iter(qn("w:p"))))
        if t and t not in boxes:
            boxes.append(t)
            blocks.append((f"tb{i}", t))
    hf = []
    for si, s in enumerate(d.sections, 1):
        for kind, part in (("hd", s.header), ("ft", s.footer)):
            try:
                t = clean("\n".join(x.text for x in part.paragraphs))
                for tb in part.tables:
                    t += "\n" + "\n".join(r for _, r in table_rows(tb, ""))
            except Exception:  # noqa: BLE001  หัวกระดาษเสียไม่ควรทำให้ทั้งไฟล์อ่านไม่ได้
                continue
            t = clean(t)
            if t and t not in hf:
                hf.append(t)
                blocks.append((f"{kind}{si}", t))
    return blocks, {"tables": n_tab, "textboxes": len(boxes)}


# ---------------------------------------------------------------- xlsx

def read_xlsx(p):
    import openpyxl
    wb = openpyxl.load_workbook(str(p), read_only=True, data_only=True)
    blocks, hidden, cut = [], 0, 0
    for ws in wb.worksheets:
        if ws.sheet_state != "visible":
            hidden += 1
        blocks.append((f"{ws.title}!name", ws.title))
        n = 0
        for ri, row in enumerate(ws.iter_rows(values_only=True), 1):
            line = _row(_cell(v) for v in row)
            if not line:
                continue
            n += 1
            if n > MAX_ROWS_PER_SHEET:
                cut += 1
                break
            blocks.append((f"{ws.title}!r{ri}", line))
    wb.close()
    return blocks, {"sheets": len(wb.worksheets), "hidden_sheets": hidden, "sheets_cut": cut}


# ---------------------------------------------------------------- pptx

def read_pptx(p):
    from pptx import Presentation
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    pr = Presentation(str(p))
    blocks, notes = [], 0

    def shapes(items):
        for sh in items:
            if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
                yield from shapes(sh.shapes)
            else:
                yield sh

    for si, s in enumerate(pr.slides, 1):
        for sh in shapes(s.shapes):
            if sh.has_text_frame:
                blocks.append((f"s{si}", clean(sh.text_frame.text)))
            if getattr(sh, "has_table", False) and sh.has_table:
                for ri, row in enumerate(sh.table.rows, 1):
                    blocks.append((f"s{si}t{ri}", _row(clean(c.text).replace("\n", " ") for c in row.cells)))
        if s.has_notes_slide:
            t = clean(s.notes_slide.notes_text_frame.text)
            if t:
                notes += 1
                blocks.append((f"s{si}notes", t))
    return blocks, {"slides": len(pr.slides), "notes": notes}


# ---------------------------------------------------------------- pdf

# ฟอนต์ไทยรุ่นเก่าเก็บวรรณยุกต์/สระที่เลื่อนตำแหน่งไว้ที่ U+F700-F71A แปลงกลับเป็นอักษรปกติแบบตัวต่อตัว
# (ความยาวเท่าเดิม ตำแหน่งตัวอักษรไม่เลื่อน) ตรวจกับคำจริงใน TOR สาธารณะแล้ว เช่น พรอม -> พร้อม
THAI_PUA = dict(zip(range(0xF700, 0xF71B), "ฐิีึื่้๊๋์่้๊๋์ญัํ็่้๊๋์ฺุู"))


def read_pdf(p):
    import pymupdf
    doc = pymupdf.open(str(p))
    blocks, no_text = [], 0
    for i, page in enumerate(doc, 1):
        t = clean(page.get_text()).translate(THAI_PUA)
        if len(t) < 30:
            no_text += 1
        blocks.append((f"pg{i}", t))
    n = len(doc)
    doc.close()
    return blocks, {"pages": n, "pages_no_text": no_text}


# ---------------------------------------------------------------- email

def read_msg(p):
    import extract_msg
    m = extract_msg.Message(str(p))
    try:
        head = [("subject", m.subject), ("from", m.sender), ("to", m.to), ("cc", m.cc), ("date", str(m.date or ""))]
        blocks = [(k, clean(v)) for k, v in head] + [("body", clean(m.body))]
        n_att = len(m.attachments)
    finally:
        m.close()
    return blocks, {"attachments": n_att}


def read_eml(p):
    import email
    from email import policy
    m = email.message_from_bytes(Path(p).read_bytes(), policy=policy.default)
    blocks = [(k, clean(str(m.get(k, "")))) for k in ("subject", "from", "to", "cc", "date")]
    body = m.get_body(preferencelist=("plain", "html"))
    text = body.get_content() if body else ""
    if body is not None and body.get_content_type() == "text/html":
        text = re.sub(r"<[^>]+>", " ", text)
    blocks.append(("body", clean(text)))
    return blocks, {"attachments": sum(1 for _ in m.iter_attachments())}


def read_text(p):
    raw = Path(p).read_bytes()
    for enc in ("utf-8-sig", "cp874", "latin-1"):
        try:
            t = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return [(f"l{i}", line) for i, line in enumerate(clean(t).split("\n"), 1)], {"encoding": enc}


READERS = {".docx": read_docx, ".docm": read_docx, ".xlsx": read_xlsx, ".xlsm": read_xlsx,
           ".pptx": read_pptx, ".pdf": read_pdf, ".msg": read_msg, ".eml": read_eml}


def read_file(p):
    ext = Path(p).suffix.lower()
    if ext in READERS:
        return READERS[ext](p)
    if ext in TEXT_EXT:
        return read_text(p)
    raise NotImplementedError(ext)


def assemble(blocks):
    """ต่อ block ที่ไม่ว่างด้วย \\n คืน (ข้อความ, [[start, end, loc]])"""
    parts, offs, pos = [], [], 0
    for loc, t in blocks:
        if not t:
            continue
        if parts:
            pos += 1
        parts.append(t)
        offs.append([pos, pos + len(t), loc])
        pos += len(t)
    return "\n".join(parts), offs
