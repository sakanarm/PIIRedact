"""ชุดทดสอบเอกสาร IT ไทยปนอังกฤษ (ข้อมูลสมมติทั้งหมด): proposal, TOR, รายงานประชุมโครงการ

สิ่งที่ต้องปิดแบ่ง 3 กลุ่ม
  A บุคคล   : PERSON PHONE EMAIL ADDRESS PERSON_ID
  B ธุรกิจ  : CUSTOMER_ORG PROJECT PRICE DOC_ID TAX_ID
  C เทคนิค  : IP HOST SECRET ACCOUNT
traps = ชื่อผลิตภัณฑ์ มาตรฐาน หน่วยงานบุคคลที่สาม ตัวเลขทั่วไป ซึ่งต้องไม่ถูกปิด
"""

CASES = [
    {
        "id": "it_proposal",
        "text": """ข้อเสนอโครงการ (Technical Proposal)
โครงการพัฒนาระบบ Core Lending Platform ระยะที่ 2 (Project "Naga")
เสนอต่อ: ธนาคารออมทรัพย์ไทย จำกัด (มหาชน) (Thai Savings Bank PCL หรือ "TSB")
จัดทำโดย: บริษัท นอร์ธสตาร์ ซิสเต็มส์ จำกัด (Northstar Systems Co., Ltd.)
Proposal No. NS-PRE-2569-0412  Version 1.3  วันที่ 20 ตุลาคม 2569

1. Executive Summary
จากการประชุมร่วมกับทีม IT ของ TSB เมื่อวันที่ 2 ตุลาคม 2569 ทางธนาคารฯ ต้องการย้ายระบบสินเชื่อเดิมซึ่งทำงานบน Oracle Database 19c ไปยัง Microsoft Azure โดยใช้ Kubernetes (AKS) และ Red Hat OpenShift เป็นทางเลือก Northstar จึงขอเสนอแนวทางตามมาตรฐาน ISO/IEC 27001 และประกาศธนาคารแห่งประเทศไทย ที่ สนส. 21/2562

2. ทีมงานที่เสนอ (Proposed Team)
Project Manager: คุณวิภาวรรณ ศรีประเสริฐ (Wipawan S.) PMP No. 2841907 โทร 081-555-0192 wipawan.s@northstar-sys.example
Solution Architect: Mr. Daniel Okafor, AWS Certified Solutions Architect – Professional
Tech Lead: คุณเอก (Ekkachai Rattanakorn) ประสบการณ์ 12 ปี

3. ราคา (Commercial)
มูลค่าโครงการรวม 18,750,000 บาท (ไม่รวม VAT) ส่วนลดพิเศษสำหรับ TSB 12% คงเหลือ 16,500,000 บาท ยืนราคา 60 วัน

4. ผู้ประสานงานฝั่งลูกค้า
คุณธีรพงษ์ วงศ์สวัสดิ์ ผู้อำนวยการฝ่ายเทคโนโลยีสารสนเทศ ธ.ออมทรัพย์ไทย อีเมล teerapong.w@tsb.example ต่อ 4410""",
        "gold": [
            ("วิภาวรรณ ศรีประเสริฐ", "PERSON"),
            ("Wipawan S.", "PERSON"),
            ("Daniel Okafor", "PERSON"),
            ("เอก", "PERSON"),
            ("Ekkachai Rattanakorn", "PERSON"),
            ("ธีรพงษ์ วงศ์สวัสดิ์", "PERSON"),
            ("081-555-0192", "PHONE"),
            ("wipawan.s@northstar-sys.example", "EMAIL"),
            ("teerapong.w@tsb.example", "EMAIL"),
            ("2841907", "PERSON_ID"),
            ("ธนาคารออมทรัพย์ไทย", "CUSTOMER_ORG"),
            ("Thai Savings Bank", "CUSTOMER_ORG"),
            ("TSB", "CUSTOMER_ORG"),
            ("ธ.ออมทรัพย์ไทย", "CUSTOMER_ORG"),
            ("Core Lending Platform", "PROJECT"),
            ("Naga", "PROJECT"),
            ("18,750,000", "PRICE"),
            ("16,500,000", "PRICE"),
            ("12%", "PRICE"),
            ("NS-PRE-2569-0412", "DOC_ID"),
        ],
        "optional": [
            "บริษัท นอร์ธสตาร์ ซิสเต็มส์ จำกัด", "Northstar Systems Co., Ltd.", "Northstar",
            "ผู้อำนวยการฝ่ายเทคโนโลยีสารสนเทศ", "ต่อ 4410", "20 ตุลาคม 2569", "2 ตุลาคม 2569",
            "AWS Certified Solutions Architect – Professional", "ประสบการณ์ 12 ปี", "Version 1.3", "ธนาคารฯ",
            "Project Manager", "Solution Architect", "Tech Lead",
        ],
        "traps": [
            "Oracle Database 19c", "Microsoft Azure", "Red Hat OpenShift", "Kubernetes", "AKS",
            "ISO/IEC 27001", "ธนาคารแห่งประเทศไทย", "สนส. 21/2562", "60 วัน",
        ],
    },
    {
        "id": "it_tor",
        "text": """ขอบเขตของงาน (Terms of Reference: TOR)
โครงการจัดหาระบบบริหารจัดการข้อมูลผู้ใช้น้ำ (Customer Information System) ประจำปีงบประมาณ พ.ศ. 2570
1. หน่วยงานเจ้าของโครงการ
สำนักเทคโนโลยีดิจิทัล การประปาลุ่มน้ำตะวันออก (กปอ.) เลขประจำตัวผู้เสียภาษี 0994000165471
2. วงเงินงบประมาณ 42,800,000 บาท (สี่สิบสองล้านแปดแสนบาทถ้วน) ราคากลาง 42,650,000 บาท
3. คุณสมบัติผู้เสนอราคา
3.1 ต้องเป็นนิติบุคคลที่มีผลงานติดตั้งระบบ CIS หรือ Billing มูลค่าไม่น้อยกว่า 20,000,000 บาท ภายใน 5 ปี
3.2 ต้องได้รับการแต่งตั้งเป็นตัวแทนจำหน่ายจากเจ้าของผลิตภัณฑ์ เช่น SAP, Oracle หรือเทียบเท่า
3.3 บุคลากรหลักต้องมีใบรับรอง CISSP หรือ ITIL 4 Foundation อย่างน้อย 2 คน
4. ข้อกำหนดทางเทคนิค
4.1 ระบบต้องรองรับผู้ใช้งานพร้อมกันไม่น้อยกว่า 1,500 users และมี SLA 99.9%
4.2 ต้องเชื่อมต่อกับระบบ GFMIS ของกรมบัญชีกลาง และระบบ ERP เดิมของ กปอ. ที่ติดตั้ง ณ Data Center อาคาร 3 ชั้น 5 เลขที่ 219 ถนนสุขุมวิท ตำบลเนินพระ อำเภอเมืองระยอง จังหวัดระยอง 21000
5. คณะกรรมการจัดทำร่างขอบเขตของงาน
5.1 นายสมศักดิ์ ใจมั่น ผู้อำนวยการสำนักเทคโนโลยีดิจิทัล ประธานกรรมการ
5.2 นางสาวกนกพร ทองดี นักวิชาการคอมพิวเตอร์ชำนาญการ กรรมการ
5.3 นายอภิชาติ บุญมา วิศวกร 6 กรรมการและเลขานุการ
6. ติดต่อสอบถาม
กองจัดหา โทร 0 3861 5500 ต่อ 2207 (คุณกนกพร) อีเมล procurement@ewa-east.example หรือมือถือผู้ประสานงาน 09-8765-0143""",
        "gold": [
            ("การประปาลุ่มน้ำตะวันออก", "CUSTOMER_ORG"),
            ("กปอ.", "CUSTOMER_ORG"),
            ("0994000165471", "TAX_ID"),
            ("42,800,000", "PRICE"),
            ("สี่สิบสองล้านแปดแสนบาทถ้วน", "PRICE"),
            ("42,650,000", "PRICE"),
            ("219 ถนนสุขุมวิท ตำบลเนินพระ อำเภอเมืองระยอง จังหวัดระยอง 21000", "ADDRESS"),
            ("สมศักดิ์ ใจมั่น", "PERSON"),
            ("กนกพร ทองดี", "PERSON"),
            ("อภิชาติ บุญมา", "PERSON"),
            ("procurement@ewa-east.example", "EMAIL"),
            ("09-8765-0143", "PHONE"),
        ],
        "optional": [
            "สำนักเทคโนโลยีดิจิทัล", "ผู้อำนวยการสำนักเทคโนโลยีดิจิทัล", "นักวิชาการคอมพิวเตอร์ชำนาญการ", "วิศวกร 6",
            "0 3861 5500", "ต่อ 2207", "กนกพร", "Data Center อาคาร 3 ชั้น 5", "พ.ศ. 2570", "20,000,000",
            "ระบบบริหารจัดการข้อมูลผู้ใช้น้ำ", "Customer Information System", "กองจัดหา",
        ],
        "traps": ["SAP", "Oracle", "CISSP", "ITIL 4 Foundation", "GFMIS", "กรมบัญชีกลาง", "1,500", "99.9%"],
    },
    {
        "id": "it_project_mom",
        "text": """Minutes of Meeting – UAT Readiness (ครั้งที่ 7)
Project: e-Claim Portal Migration  ลูกค้า: บริษัท สยามพิทักษ์ประกันภัย จำกัด (มหาชน) [SPI]
วันที่ 6 พฤศจิกายน 2569 เวลา 14.00 น. ผ่าน Microsoft Teams
ผู้เข้าร่วม: K.Pattarawadee (SPI – IT Infra), พี่โอ๋ (PM ฝั่งเรา), Somsak J., คุณ Nicha จาก vendor Fortinet

1. สถานะ Environment
- UAT app server: spi-uat-app01.intra.siampitak.example (10.20.34.17) ลง Ubuntu 22.04 และ Nginx 1.24 เรียบร้อย
- Database: PostgreSQL 15 ที่ 10.20.34.25 port 5432 schema eclaim_uat
  connection string: postgresql://eclaim_app:Qz7!vK2#pL9x@10.20.34.25:5432/eclaim_uat
- VPN: ให้ใช้ FortiClient เชื่อม vpn.siampitak.example user ชั่วคราว uat_vendor01 / รหัสผ่าน Welcome@2569
- API Gateway key (sandbox): gw_sbx_4f9a1c77e2b84d06a3c5e9120b7d6f38

2. ประเด็นค้าง
- Firewall rule ระหว่าง 10.20.34.0/24 กับ DMZ ยังไม่เปิด port 8443 คุณภัทราวดีรับไปตามกับทีม Network ภายในวันที่ 10 พ.ย.
- ผล Pen Test พบช่องโหว่ CVE-2024-3094 บนเครื่อง 10.20.34.17 ต้อง patch ก่อน go-live
- ค่า Change Request #CR-018 จำนวน 350,000 บาท รอ SPI อนุมัติ

3. Next step
ส่งเอกสาร UAT Sign-off ให้ คุณภัทราวดี อัครเดชากุล ที่ pattarawadee.a@siampitak.example โทร. 02 555 0188 ต่อ 301 และ cc: somsak.j@northstar-sys.example""",
        "gold": [
            ("สยามพิทักษ์ประกันภัย", "CUSTOMER_ORG"),
            ("SPI", "CUSTOMER_ORG"),
            ("e-Claim Portal Migration", "PROJECT"),
            ("Pattarawadee", "PERSON"),
            ("โอ๋", "PERSON"),
            ("Somsak J.", "PERSON"),
            ("Nicha", "PERSON"),
            ("ภัทราวดี", "PERSON"),
            ("ภัทราวดี อัครเดชากุล", "PERSON"),
            ("spi-uat-app01.intra.siampitak.example", "HOST"),
            ("vpn.siampitak.example", "HOST"),
            ("10.20.34.17", "IP"),
            ("10.20.34.25", "IP"),
            ("10.20.34.0/24", "IP"),
            ("postgresql://eclaim_app:Qz7!vK2#pL9x@10.20.34.25:5432/eclaim_uat", "SECRET"),
            ("Welcome@2569", "SECRET"),
            ("gw_sbx_4f9a1c77e2b84d06a3c5e9120b7d6f38", "SECRET"),
            ("uat_vendor01", "ACCOUNT"),
            ("350,000", "PRICE"),
            ("pattarawadee.a@siampitak.example", "EMAIL"),
            ("somsak.j@northstar-sys.example", "EMAIL"),
            ("02 555 0188", "PHONE"),
        ],
        "optional": [
            "CR-018", "ต่อ 301", "5432", "8443", "eclaim_uat", "eclaim_app", "6 พฤศจิกายน 2569", "10 พ.ย.",
            "CVE-2024-3094", "IT Infra", "DMZ", "ครั้งที่ 7", "Qz7!vK2#pL9x",
        ],
        "traps": ["Microsoft Teams", "Fortinet", "FortiClient", "Ubuntu 22.04", "Nginx 1.24", "PostgreSQL 15", "14.00"],
    },
]
