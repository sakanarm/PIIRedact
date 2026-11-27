"""แปลงระหว่างช่วงตัวอักษร (ป้ายระดับเอกสาร) กับป้ายระดับ token

ใช้ offset_mapping ของ tokenizer แบบเดียวกันทุก model เพื่อให้เทียบกันได้ยุติธรรม
- encode_spans: ข้อความ + [(start, end, type)] -> หน้าต่าง token ยาวไม่เกิน max_len (เลื่อนทีละ stride) พร้อม label id
- decode_tokens: ผลทำนายต่อ token -> [(start, end, type)] ระดับตัวอักษร
- boundary_report: นับจุดที่ขอบ entity ตกกลาง token (จำกัดความแม่นสูงสุดของ tokenizer นั้น)

ตระกูล WangchanBERTa (รวม PhayaThaiBERT และ DuckerPII) เป็น model ตัวพิมพ์เล็กล้วน และฝึกมาโดยแทนช่องว่างด้วย "<_>"
ถ้าป้อนตัวพิมพ์ใหญ่ตรง ๆ จะกลายเป็น <unk> ทุกตัว (วัดได้ 7–10% ของ token ในเอกสาร IT สมมติ)
prep_text จึงแปลงข้อความตาม model และคืนตารางเทียบตำแหน่งกลับไปที่ข้อความเดิม
"""
from labels import LABEL2ID, ID2LABEL

WANGCHAN_FAMILY = ("wangchanberta", "phayathaibert", "duckerpii")


def is_wangchan_family(model_name):
    return any(k in model_name.lower() for k in WANGCHAN_FAMILY)


def prep_text(text, model_name):
    """คืน (ข้อความที่ป้อน tokenizer, ตาราง index ในข้อความใหม่ -> index ในข้อความเดิม)"""
    if not is_wangchan_family(model_name):
        return text, list(range(len(text) + 1))
    out, back = [], []
    for i, ch in enumerate(text):
        if ch == " ":
            out.append("<_>")
            back += [i, i, i]
        else:
            low = ch.lower()
            out.append(low if len(low) == 1 else ch)
            back.append(i)
    back.append(len(text))
    return "".join(out), back


def char_tags(text, spans):
    """ป้ายต่อตัวอักษร: (type, is_begin) หรือ None"""
    tags = [None] * len(text)
    for s, e, t in sorted(spans):
        for i in range(s, e):
            tags[i] = (t, i == s)
    return tags


def token_offsets(tok, text, model_name):
    ptext, back = prep_text(text, model_name)
    enc = tok(ptext, add_special_tokens=False, return_offsets_mapping=True)
    offs = []
    for a, b in enc["offset_mapping"]:
        offs.append((back[a], back[b - 1] + 1) if b > a else (back[a], back[a]))
    # SentencePiece บางครั้งแยก "▁" เป็น token เดี่ยวที่ offset ทับตัวอักษรแรกของ token ถัดไป
    # ถ้าไม่ตัดออก token ทั้งสองจะได้ป้าย B ทั้งคู่ แล้ว entity แตกเป็นเศษ 1 ตัวอักษร + ช่วงจริง
    # (วัดแบบป้อนเฉลยกลับไปกลับมา: precision ของ WangchanBERTa เหลือ 0.54) จึงให้ token ที่ทับตัวถัดไปเป็นช่วงว่าง
    for i in range(len(offs) - 1):
        a, b = offs[i]
        if b > a and offs[i + 1][1] > offs[i + 1][0] and offs[i + 1][0] < b:
            offs[i] = (a, a)
    return enc["input_ids"], offs


def token_labels(text, spans, offs):
    """token ได้ป้ายของตัวอักษรแรกในตัวมันที่อยู่ใน entity (token คร่อมขอบจึงนับเป็น entity: ปิดเกินดีกว่าหลุด)
    token ที่เป็นช่องว่างล้วนกลาง entity ได้ป้าย I เพื่อไม่ให้ชื่อหลายคำขาดเป็นท่อน
    B ถ้า token มีจุดเริ่ม entity อยู่ในตัว หรือ token ก่อนหน้าเป็นคนละประเภท"""
    tags = char_tags(text, spans)
    starts = {s for s, _, _ in spans}
    labels, prev = [], None
    for a, b in offs:
        if b <= a:
            labels.append(-100)   # token ว่าง (เช่น "▁" ที่ทับตัวถัดไป): ไม่นับใน loss และไม่ตัดความต่อเนื่องของ entity
            continue
        inside = [i for i in range(a, b) if tags[i] is not None]
        tag = None
        if inside:
            i0 = inside[0]
            if not text[i0].isspace() or (prev == tags[i0][0] and i0 not in starts):
                tag = tags[i0]
        if tag is None:
            labels.append(LABEL2ID["O"])
            prev = None
            continue
        t = tag[0]
        begin = any(i in starts for i in range(a, b)) or prev != t
        labels.append(LABEL2ID[f"{'B' if begin else 'I'}-{t}"])
        prev = t
    return labels


def windows(n, size, stride):
    if n <= size:
        return [(0, n)]
    out, s = [], 0
    while True:
        e = min(s + size, n)
        out.append((s, e))
        if e == n:
            return out
        s += stride


def encode_spans(tok, text, spans, model_name, max_len=512, stride=384):
    ids, offs = token_offsets(tok, text, model_name)
    labs = token_labels(text, spans, offs)
    body = max_len - 2
    feats = []
    for s, e in windows(len(ids), body, stride):
        feats.append({
            "input_ids": [tok.cls_token_id] + ids[s:e] + [tok.sep_token_id],
            "labels": [-100] + labs[s:e] + [-100],
            "offsets": [(0, 0)] + offs[s:e] + [(0, 0)],
        })
    return feats


def decode_tokens(text, offs, label_ids):
    """ป้ายต่อ token -> ช่วงตัวอักษร ตัดช่องว่างหัวท้าย"""
    spans, cur = [], None
    for (a, b), lid in zip(offs, label_ids):
        if b <= a:
            continue
        lab = ID2LABEL[lid] if isinstance(lid, int) else lid
        if lab == "O":
            cur = None
            continue
        p, t = lab.split("-", 1)
        if cur and cur[2] == t and p == "I":
            cur[1] = b
        else:
            cur = [a, b, t]
            spans.append(cur)
    out = []
    for a, b, t in spans:
        while a < b and text[a].isspace():
            a += 1
        # ตัดช่องว่าง และวงเล็บ/จุลภาคที่ติดมากับ token คร่อมขอบ เช่น "0105548392416)" "161/2569,"
        while True:
            if b > a and (text[b - 1].isspace() or text[b - 1] == "," or
                          (text[b - 1] == ")" and "(" not in text[a:b - 1])):
                b -= 1
            elif a < b and text[a] == "(" and ")" not in text[a + 1:b]:
                a += 1
                while a < b and text[a].isspace():
                    a += 1
            else:
                break
        if b > a:
            out.append((a, b, t))
    return out


def boundary_report(text, spans, offs):
    """จุดที่ขอบ entity ตกกลาง token: ถ้ามี model นั้นตัดได้ไม่ตรงขอบแน่นอน"""
    cuts = set()
    for a, b in offs:
        cuts.add(a)
        cuts.add(b)
    bad = 0
    for s, e, _ in spans:
        if s not in cuts and not any(a < s < b and text[a:s].isspace() for a, b in offs):
            bad += 1
        if e not in cuts and not any(a < e < b and text[e:b].isspace() for a, b in offs):
            bad += 1
    return bad, 2 * len(spans)
