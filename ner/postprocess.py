"""ขั้นหลัง NER ระดับเอกสาร (ใช้ทั้งตอนวัดผลและในเว็บแอป)

propagate: ข้อความที่ถูกทำนายว่าเป็นข้อมูลอ่อนไหวครั้งหนึ่ง ให้ปิดทุกที่ที่ข้อความเดียวกันปรากฏในเอกสาร
  เหตุผล: model อาจจับชื่อได้ในประโยคหนึ่งแต่พลาดในตารางหรือหัวกระดาษ การรั่วครั้งเดียวก็ถือว่ารั่ว
  ภาษาไทยไม่มีช่องว่างระหว่างคำ คำสั้นจึงต้องตรวจขอบเพิ่ม (ดู _boundary_ok)
"""
import re

MIN_LEN = {"PERSON": 2, "CUSTOMER_ORG": 2, "PROVIDER_ORG": 2}  # ชื่อเล่นไทย 2 ตัวอักษรมีจริง
DEFAULT_MIN = 4
THAI = re.compile(r"[฀-๿]")


TITLES = ("คุณ", "นาย", "นาง", "น.ส.", "ดร.", "พี่", "น้อง")


def _boundary_ok(text, s, e):
    """กันจับคำย่อยกลางคำ เช่น 'SAP' ใน 'SAPPHIRE' หรือชื่อเล่น 'เอ' ใน 'เอกสาร'"""
    left = text[s - 1] if s > 0 else " "
    right = text[e] if e < len(text) else " "
    if THAI.search(text[s:e]):
        if e - s >= 5:
            return True
        # คำไทยสั้น: ต้องไม่ติดอักษรไทยด้านขวา และด้านซ้ายต้องไม่ใช่อักษรไทย หรือเป็นคำนำหน้าชื่อ
        left_ok = not THAI.match(left) or text[:s].endswith(TITLES)
        return left_ok and not THAI.match(right)
    return not (left.isalnum() and left.isascii()) and not (right.isalnum() and right.isascii())


def propagate(text, spans):
    spans = [tuple(x[:3]) for x in spans]
    covered = bytearray(len(text))
    for s, e, _ in spans:
        covered[s:e] = b"\x01" * (e - s)
    seen = {}
    for s, e, t in sorted(spans, key=lambda x: -(x[1] - x[0])):
        surf = text[s:e]
        if len(surf) >= MIN_LEN.get(t, DEFAULT_MIN) and surf.lower() not in seen:
            seen[surf.lower()] = t
    added = []
    low = text.lower()
    for surf, t in seen.items():
        start = 0
        while True:
            i = low.find(surf, start)
            if i < 0:
                break
            j = i + len(surf)
            start = i + 1
            if not any(covered[i:j]) and _boundary_ok(text, i, j):
                added.append((i, j, t))
                covered[i:j] = b"\x01" * (j - i)
    return sorted(spans + added)


# รหัสสาธารณะ (ช่องโหว่ / แพตช์ / มาตรฐาน) ไม่ใช่ข้อมูลลับ ถ้า model ปิดทั้งก้อนให้คืนกลับ
# ใช้เป็นกฎหลัง NER ("ner+rule") ทั้งตอนวัดผลและในเว็บแอป ตัดเฉพาะ span ที่อยู่ภายในรหัสทั้งหมด
PUBLIC_ID_RE = re.compile(
    r"(?:CVE-\d{4}-\d{4,7}|CWE-\d{1,4}|CAPEC-\d{1,4}|KB\d{6,7}|MS\d{2}-\d{3}|RFC ?\d{3,4}"
    r"|USN-\d{4}-\d{1,2}|RHSA-\d{4}:\d{4,5}|DSA-\d{4}-\d|GHSA(?:-[2-9cfghjmpqrvwx]{4}){3})",
    re.IGNORECASE)


_PUBLIC_IN_TEXT = re.compile(r"(?<![A-Za-z0-9])" + PUBLIC_ID_RE.pattern + r"(?![A-Za-z0-9])", re.IGNORECASE)


def drop_public_ids(text, spans):
    """ตัด span ที่อยู่ภายในรหัสสาธารณะในข้อความ (ทั้งก้อน หรือบางส่วน เช่น model ปิดแค่ "CVE-2021-")
    span ที่คร่อมเลยออกไปนอกรหัสยังคงไว้ เพราะอาจมีข้อมูลลับติดอยู่"""
    ms = [m.span() for m in _PUBLIC_IN_TEXT.finditer(text)]
    if not ms:
        return list(spans)
    out = []
    for x in spans:
        s, e = x[0], x[1]
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if not any(a <= s and e <= b for a, b in ms):
            out.append(x)
    return out
