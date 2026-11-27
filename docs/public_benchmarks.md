# ชุดทดสอบสาธารณะสำหรับเทียบกับงานอื่น (พร้อมอ้างอิง)

ปรับล่าสุด 25 พ.ย. 2569 สคริปต์ `ner/public_bench.py` ผลตัวเลขอยู่ที่ `reports/public_bench.md`

หลักการคือเทียบบน **ชุด test เดียวกับที่ผู้พัฒนาใช้รายงานผล** และวัดเฉพาะประเภทที่ทั้งสองฝ่ายมีป้ายตรงกัน
ประเภทที่อีกฝ่ายไม่มี (เช่น SECRET, HOST, องค์กรแยกบทบาท) ไม่นับทั้งถูกและผิด
และต้องรันซ้ำตัวเลขของผู้พัฒนาให้ได้ก่อน เพื่อยืนยันว่าวิธีรันของเราไม่ทำให้ baseline เสียเปรียบ

## 1. ชุดข้อมูลที่ใช้

| ชื่อในสคริปต์ | ชุดข้อมูล | ขนาด test | ประเภทที่เทียบได้ | สัญญาอนุญาต | ไฟล์ในเครื่อง |
|---|---|---|---|---|---|
| `ducker_test` | Thai-PII-Synthetic v6.0.0, split test | 2,000 ข้อความ, 5,150 จุดที่มีคู่ | PERSON, PHONE, EMAIL, ADDRESS, PERSON_ID (BANK, BANK_ACC ตัดออก) | CC-BY-4.0 | `data/public/thai_pii_synthetic/` |
| `thainer_test` | Thai NER 2.0, split test | 1,313 ข้อความข่าว | PERSON (645), PHONE (35), EMAIL (1), ORGANIZATION (1,285) | CC-BY-3.0 | `data/public/thainer_v2/` |
| `synth_test` | ชุดทดสอบสังเคราะห์ของเรา | 1,000 เอกสาร | ทั้ง 15 ประเภท | ของเรา | `data/synth_v2/test.jsonl` |

**ทำไมใช้ Thai NER 2.0 ไม่ใช่ 2.2:** model `pythainlp/thainer-corpus-v2-base-model` ฝึกบน train ของ v2.0
ส่วน v2.2 (DOI 10.5281/zenodo.10795907) แบ่ง split ใหม่ ข้อความใน test ของ v2.2 อาจเคยอยู่ใน train ของ v2.0 (ข้อมูลรั่ว)

**ORGANIZATION ของ thainer ไม่มีบทบาท:** จึงวัดแยกเป็นตาราง "ORG (ไม่แยกบทบาท)" โดยรวม CUSTOMER_ORG และ PROVIDER_ORG ของเราเป็นประเภทเดียว

## 2. ระบบที่เทียบ

| ระบบ | ที่มา | วิธีป้อนข้อความ | รันซ้ำได้ตามที่ผู้พัฒนารายงานไหม |
|---|---|---|---|
| DuckerPII-Thai-Base | HF `DuckerMaster/DuckerPII-Thai-Base` (Apache-2.0) ฝึกบน train ของ Thai-PII-Synthetic v6.0.0 | ข้อความดิบตาม README (`tokenizer(text)`) | ได้ ดูตัวเลขใน report (รายงานไว้ macro F1 0.9989) |
| thainer-corpus-v2-base-model | HF `pythainlp/thainer-corpus-v2-base-model` (CC-BY-4.0) ฝึกบน train ของ Thai NER 2.0 | แบ่งคำ newmm (บน thainer_test ใช้คำเฉลยของชุดข้อมูล) ป้อนคำดิบแบบ `is_split_into_words` ตาม `train_model.ipynb` บน Zenodo | ได้ รันซ้ำได้ F1 0.852 (รายงานไว้ test F1 0.8480) |
| ของเรา: XLM-R cue+pub | `runs_v3/ft2_xlmr_cuepub_s1/model` | ข้อความดิบ | — |
| ของเรา: XLM-R base | `runs_v3/ft2_xlmr_base_s1/model` | ข้อความดิบ | — |

ข้อสังเกต: ถ้าป้อน DuckerPII แบบตัวพิมพ์เล็ก + `<_>` (แบบ WangchanBERTa) model จะตัดเบอร์โทรและที่อยู่ขาดตรงช่องว่าง
F1 บน 50 ข้อความแรกลดจาก 1.000 เหลือ 0.963 จึงต้องป้อนแบบดิบ

ข้อสังเกต thainer: README แนะนำให้แทนช่องว่างด้วย `<_>` แต่ notebook ที่ผู้พัฒนาใช้ฝึกและวัดผลป้อนคำดิบ
(ช่องว่างไม่มี token จึงไม่ถูกนับ) และวัดด้วย seqeval ที่ subword แรกของคำ
วัดบน thainer_test ทุกประเภทได้ F1 0.852 แบบคำดิบ และ 0.823 แบบ `<_>` จึงใช้แบบคำดิบซึ่งตรงกับตัวเลขที่รายงาน

## 3. ความยุติธรรมของการเทียบ (ต้องเขียนใน paper)

- `ducker_test` อยู่ในการกระจายเดียวกับ train ของ DuckerPII ส่วน `thainer_test` ก็อยู่ในการกระจายเดียวกับ train ของ thainer
  ขณะที่ model ของเราไม่เคยเห็นข้อมูลทั้งสองชุด ผลของเราบนสองชุดนี้จึงเป็นผลข้ามโดเมน (zero-shot transfer)
  ในทางกลับกัน `synth_test` เป็นข้อมูลในโดเมนของเรา และเป็นข้ามโดเมนสำหรับ baseline
- ขอบของแต่ละงานต่างกัน เช่น DuckerPII รวมคำนำหน้า ("นางสาว", "คุณ", "พี่") เป็นส่วนของชื่อ แต่ของเราไม่รวม
  จึงรายงานทั้งแบบตรงขอบ (strict) และแบบขอบทับกัน (overlap) รวมถึงอัตราหลุดระดับ entity
  และรายงานคอลัมน์ "ตัดคำนำหน้า" ซึ่งตัดคำนำหน้าชื่อ ยศ และคำเรียกออกจาก PERSON ทั้งเฉลยและคำทำนายก่อนวัด
- เราไม่ได้ train baseline ใหม่ ใช้ model ที่ผู้พัฒนาปล่อยตรง ๆ

## 4. อ้างอิง (BibTeX)

คัดจาก README ของผู้พัฒนาโดยตรง:

```bibtex
@dataset{wannaphong_phatthiyaphaibun_2022_7761354,
  author       = {Wannaphong Phatthiyaphaibun},
  title        = {Thai NER 2.0},
  month        = sep,
  year         = 2022,
  publisher    = {Zenodo},
  version      = {2.0},
  doi          = {10.5281/zenodo.7761354},
  url          = {https://doi.org/10.5281/zenodo.7761354}
}

@misc{duckermaster2026thaipii,
  author       = {DuckerMaster},
  title        = {Thai PII Synthetic NER Dataset},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/datasets/DuckerMaster/Thai-PII-Synthetic}},
  note         = {Version 6.0.0}
}

@misc{duckermaster2026duckerpii,
  author       = {DuckerMaster},
  title        = {DuckerPII-Thai-Base: High-Precision Thai PII De-Identification Foundation Model},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/DuckerMaster/DuckerPII-Thai-Base}},
  note         = {Version 1.0.0 (Trained on Thai-PII-Synthetic v6.0.0)}
}
```

model thainer ไม่มี BibTeX ของตัวเอง ให้อ้าง dataset ข้างบน และใส่ URL `https://huggingface.co/pythainlp/thainer-corpus-v2-base-model` ในเชิงอรรถ

งานที่ควรอ้างแต่ยังไม่ได้ใช้ test ของเขา (BibTeX ให้คัดจาก arXiv หรือ ACL Anthology ก่อนใส่ ห้ามพิมพ์เอง):

| งาน | ที่อยู่ | ใช้ทำอะไร |
|---|---|---|
| LST20 (ชุด NER ไทย) | arXiv 2008.05055 | ยังไม่ได้ตรวจสัญญาอนุญาต ถ้าใช้ได้จะเป็นชุดข่าวอีกชุดสำหรับ PERSON และ ORG |
| SecretBench (Basak et al., MSR 2023) | arXiv 2303.06729 | ชุดความลับในโค้ด 15,084 จุดจริง ใช้วัด SECRET ได้ แต่ต้องขอสิทธิ์เข้าถึง |
| PIIBench | arXiv 2604.15776 | benchmark PII หลายภาษา (อ้างใน README ของ Thai-PII-Synthetic) |
| SPY | NAACL 2025 SRW, aclanthology.org/2025.naacl-srw.23 | การสร้างข้อมูล PII สังเคราะห์ |
| XLM-R (Conneau et al., ACL 2020) | arXiv 1911.02116 | encoder ที่ใช้ |
| WangchanBERTa (Lowphansirikul et al., 2021) | arXiv 2101.09635 | encoder ที่ใช้ |
| PhayaThaiBERT (Sriwirote et al., 2023) | arXiv 2311.12475 | encoder ที่ใช้ |
| TAB: Text Anonymization Benchmark (Pilán et al., Computational Linguistics 48(4), 2022) | arXiv 2202.00443 | ต้นแบบการวัดอัตราหลุดระดับ entity และการวัดที่ยึดการปกปิดเป็นหลัก (ภาษาอังกฤษ คำพิพากษา ECHR) |
| CredData (Samsung) | github.com/Samsung/CredData | ชุดความลับในโค้ดจากที่เก็บโค้ดสาธารณะ ใช้เทียบ SECRET ได้ ยังไม่ได้ตรวจสัญญาอนุญาต |
| ai4privacy pii-masking-300k | huggingface.co/datasets/ai4privacy/pii-masking-300k | PII หลายภาษา (ยุโรป 6 ภาษา ไม่มีไทย) สัญญาห้ามแจกจ่ายต่อ จึงอ้างเป็นงานที่เกี่ยวข้องเท่านั้น |
| REDACT | arXiv 2606.19881 | benchmark การปกปิดหลายภาษา ต้องขอสิทธิ์ ยังไม่ทราบว่ามีภาษาไทยไหม |

## 5. ชุดสาธารณะที่ยังขาด

ยังไม่มีชุดข้อมูลสาธารณะภาษาไทยที่ติดป้ายองค์กรแยกบทบาท โครงการ หรือความลับทางเทคนิค (HOST, IP, ACCOUNT, SECRET) ในเอกสารธุรกิจ
แผนคือติดป้าย TOR จัดซื้อจัดจ้างภาครัฐ (เปิดเผยตามกฎหมาย) แล้วปล่อยเป็นชุดข้อมูลของเรา เพื่อให้งานต่อไปเทียบกับเราได้
