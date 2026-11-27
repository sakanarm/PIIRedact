"""ชุดป้ายของ NER สำหรับเอกสาร IT ไทยปนอังกฤษ

ป้ายชุดเดียวกับ eval/cases_it.py บวก PROVIDER_ORG
องค์กรแยกตามบทบาทในเอกสาร: ลูกค้า (ปิด) / ผู้จัดทำ (นโยบายเลือกได้) / อื่น ๆ เช่น ผู้ผลิตซอฟต์แวร์ หน่วยงานกำกับ (ไม่ใช่ป้าย)
"""

GROUPS = {
    "A_person": ["PERSON", "PHONE", "EMAIL", "ADDRESS", "PERSON_ID"],
    "B_business": ["CUSTOMER_ORG", "PROVIDER_ORG", "PROJECT", "PRICE", "DOC_ID", "TAX_ID"],
    "C_technical": ["IP", "HOST", "SECRET", "ACCOUNT"],
}

TYPES = [t for g in GROUPS.values() for t in g]

# ป้ายที่นโยบายค่าตั้งต้นไม่บังคับปิด (ไม่นับเป็นจุดหลุด แต่ก็ไม่นับเป็นจับผิด)
OPTIONAL_TYPES = {"PROVIDER_ORG"}

BIO = ["O"] + [f"{p}-{t}" for t in TYPES for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(BIO)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

# ใช้ตอนเทียบกับงานอื่น: ป้ายของเขา -> ป้ายของเรา (None = ไม่มีคู่ ไม่นับทั้งถูกและผิด)
BASELINE_MAP = {
    # DuckerMaster/DuckerPII-Thai-Base (WangchanBERTa, 7 ประเภท)
    "duckerpii": {
        "NAME": "PERSON", "ID_CARD": "PERSON_ID", "PHONE": "PHONE", "EMAIL": "EMAIL",
        "ADDRESS": "ADDRESS", "BANK_ACC": None, "BANK": None,
    },
    # pythainlp/thainer-corpus-v2-base-model (ข่าว) ORGANIZATION ไม่รู้บทบาท จึงนับเป็นลูกค้า
    "thainer": {
        "PERSON": "PERSON", "ORGANIZATION": "CUSTOMER_ORG", "PHONE": "PHONE", "EMAIL": "EMAIL",
        "URL": "HOST", "LOCATION": None, "DATE": None, "TIME": None, "MONEY": "PRICE",
        "PERCENT": None, "LAW": None, "LEN": None, "ZIP": None,
    },
}
