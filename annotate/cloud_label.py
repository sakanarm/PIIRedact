"""ป้ายร่างระดับผู้เชี่ยวชาญด้วย LLM cloud สองตัว ให้ผู้เชี่ยวชาญตรวจต่อเป็นเฉลย (ไม่ใช่ส่วนของระบบที่วัด)

ใช้ได้เฉพาะข้อมูลสังเคราะห์และ TOR สาธารณะ ห้ามใช้กับเอกสารจริง (ปฏิเสธในโค้ด ไม่มีตัวเลือกให้ข้าม)
ระบบที่วัดใน paper ใช้ Qwen3.6 ภายในเท่านั้น ส่วน cloud ใช้สร้างป้ายร่างของเฉลย ซึ่งเป็นอิสระจาก Qwen

ตั้งค่า (ตัวแปรสภาพแวดล้อมเท่านั้น ห้ามเขียน key ลงไฟล์):
  $env:PIIREDACT_CLOUD_API_KEY = "..."
  $env:PIIREDACT_CLOUD_BASE_URL = "https://<your-litellm-gateway>/v1"

เทคนิค prompt (สะสมกัน แต่ละขั้นเพิ่มจากขั้นก่อน):
  zero     นิยามประเภทและกติกาขอบจากคู่มือ (docs/annotation_guide.md)
  fewshot  + ตัวอย่างขอบป้ายจากคู่มือ
  role     + ถามบทบาทองค์กรของทั้งเอกสารก่อน (ลูกค้า ผู้จัดทำ โครงการ บุคคลที่สาม) แล้วใส่เป็นบริบท
  review   + ให้ model เดิมตรวจผลของตัวเองอีกรอบ เพิ่มจุดที่ขาด ตัดจุดที่ผิดนิยาม
รวมสอง model: union (ปิดครบกว่า ให้ผู้เชี่ยวชาญตัดออก) และ agree (เฉพาะจุดที่สอง model ตรงกัน)

ใช้:
  # 1) เลือกเทคนิค: วัดทุกเทคนิคกับเฉลยของชุดสังเคราะห์
  .venv/Scripts/python annotate/cloud_label.py eval --n 40
  # 2) ติดป้ายร่าง TOR ด้วยเทคนิคที่ดีที่สุด เขียน prelabels_cloud.jsonl ให้หน้าเว็บติดป้าย (เลือกป้ายร่าง "cloud")
  .venv/Scripts/python annotate/cloud_label.py label --work data/tor_work --tech review
  # 3) หลังผู้เชี่ยวชาญตรวจในหน้าเว็บ: ป้ายร่างถูกแก้ไปเท่าไร (ตัวเลขนี้ใส่ใน paper)
  .venv/Scripts/python annotate/cloud_label.py review --work data/tor_work --ann final
"""
import argparse
import csv
import json
import http.client
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "annotate"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "ner"))
from labels import TYPES  # noqa: E402
from prelabel import locate, resolve  # noqa: E402
from run_eval import parse_json  # noqa: E402
from simlib import is_real_path, load_files  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

MODELS = ["claude-sonnet-5", "gpt-5"]
TECHS = ["zero", "fewshot", "role", "review"]
DOC_HEAD = 12000
# v1 = รอบทดลอง 6 และ 36 ฉบับ, v2 = แก้หลังดูข้อผิดพลาดรอบ v1: กติกา DOC_ID ที่ไม่มีคำนำหน้า, Phase ของ PROJECT,
#      ขั้นถามบทบาทห้ามใส่ชื่อคนและเลขที่เอกสาร (v1 ทำให้ชื่อคนกลายเป็น ORG และเลขที่เอกสารกลายเป็น PROJECT)
PROMPT_VER = "v2"
THAI_ABBR = re.compile(r"(?:[ก-ฮ][ก-ฮะ-ฺ]{0,4}\.)+")

DEFS = """คุณเป็นผู้เชี่ยวชาญด้านการคุ้มครองข้อมูลและการติดป้ายข้อมูลอ่อนไหวในเอกสารงาน IT ไทยปนอังกฤษ (TOR, proposal, สัญญา, บันทึกประชุม, spec, อีเมล)
งานคือติดป้ายเฉลยให้ตรงนิยามที่สุด ทุกจุดที่เข้านิยาม และไม่ติดจุดที่ไม่เข้านิยาม

ประเภท
กลุ่มบุคคล
- PERSON: ชื่อ นามสกุล ชื่อเล่น ชื่อย่อของบุคคล ไทยและอังกฤษ ชื่อในลายเซ็น กรรมการ ผู้ประสานงาน
- PHONE: เบอร์โทรและแฟกซ์ของบุคคล ลูกค้า หรือหน่วยงานผู้ว่าจ้าง รวม "ต่อ 1234" ที่ติดกับเบอร์ (ไม่ติดสายด่วนของหน่วยงานอื่น)
- EMAIL: อีเมลของบุคคลและของลูกค้าทุกรายการ รวมอีเมลกลางของลูกค้า (ไม่ติดอีเมลกลางของหน่วยงานอื่น)
- ADDRESS: ที่อยู่ทั้งก้อน ตั้งแต่เลขที่ อาคาร ถนน ถึงรหัสไปรษณีย์
- PERSON_ID: เลขบัตรประชาชน รหัสพนักงาน เลขใบอนุญาตหรือใบรับรองส่วนบุคคล
กลุ่มธุรกิจ
- CUSTOMER_ORG: ลูกค้าหรือหน่วยงานเจ้าของโครงการ ผู้ว่าจ้าง หน่วยงานที่ออก TOR ทุกรูปเขียน (ชื่อเต็มไทย อังกฤษ ตัวย่อ ชื่อสั้น หน่วยย่อย) รวมคำบอกประเภทองค์กร เช่น "บริษัท ... จำกัด (มหาชน)" "Co., Ltd." "กรม"
- PROVIDER_ORG: บริษัทผู้จัดทำเอกสาร ผู้รับจ้าง ผู้ขาย ผู้ยื่นข้อเสนอ
- PROJECT: ชื่อเฉพาะของโครงการหรือชื่อรหัสโครงการ ไม่รวมคำว่า "โครงการ" ที่นำหน้า และไม่รวม "Phase 2" "ระยะที่ 2" ที่ต่อท้าย (ไม่ติดคำบรรยายทั่วไป เช่น "จัดซื้อเครื่องคอมพิวเตอร์")
- PRICE: มูลค่า งบประมาณ ราคากลาง ราคาต่อรายการ ส่วนลด อัตรา MA% หลักประกันที่เป็นจำนวนเงิน ของโครงการนี้ และจำนวนเงินที่เขียนเป็นตัวหนังสือ (ไม่ติดอัตราตามระเบียบที่ใช้กับทุกโครงการ เช่น ค่าปรับร้อยละ 0.1 ต่อวัน)
- DOC_ID: เลขที่ TOR ประกาศ สัญญา ใบสั่งซื้อ ใบเสนอราคา เลขที่โครงการ e-GP เลขที่หนังสือราชการ รวมเลขอ้างอิงที่เขียนลอย ๆ ไม่มีคำว่าเลขที่นำหน้า เช่น "PO-88414262" "ABC/IT/367/2568" (เป็น DOC_ID ไม่ใช่ PROJECT) (ไม่ติดเลขรุ่นเอกสาร เลขหน้า เลขข้อ)
- TAX_ID: เลขประจำตัวผู้เสียภาษี เลขทะเบียนนิติบุคคล
กลุ่มเทคนิค
- IP: IPv4 IPv6 subnet
- HOST: hostname FQDN URL โดเมนของลูกค้าหรือระบบภายใน (URL ทั้งสาย) ไม่ติด URL สาธารณะของหน่วยงานอื่น
- SECRET: รหัสผ่าน API key token private key connection string (ทั้งสาย)
- ACCOUNT: ชื่อบัญชีผู้ใช้ระบบ username service account (ไม่ติดชื่อบทบาท เช่น Maker Checker Administrator)

ไม่ติดป้ายเสมอ: ชื่อผลิตภัณฑ์ เทคโนโลยี รุ่น, ผู้ผลิตผลิตภัณฑ์, มาตรฐาน, กฎหมายและระเบียบ, หน่วยงานกำกับ,
รหัสช่องโหว่ CVE, วันที่ เวลา, ตำแหน่งงาน, ชื่อบทบาท ("ผู้ว่าจ้าง"), ตัวเลขทั่วไป (SLA จำนวนคน จำนวนวัน port),
ลูกค้ารายอื่นในหัวข้อผลงานที่ผ่านมา

กติกาขอบ
1. ติดทุกจุดและทุกรูปเขียน ชื่อเดียวกันที่ปรากฏหลายครั้งให้รายงานครั้งเดียวพอ ระบบจะหาทุกตำแหน่งเอง
2. ขอบแคบที่สุดที่ยังครบค่า ไม่รวมคำนำหน้า ยศ คำเรียก (นาย นาง นางสาว น.ส. คุณ พี่ น้อง ดร. ผศ. พ.ต.ท. Mr. Ms. Khun K.)
   ไม่รวมคำบอกประเภทของค่า ("โทร" "Email:" "เลขที่" "user" "password") ไม่รวมหน่วยเงิน ("บาท" "THB") ไม่รวมวรรคตอนท้าย
3. ช่องว่างและขีดภายในค่าให้รวมไว้
4. ไม่ซ้อน: ค่าที่อยู่ในค่าอื่นให้รายงานเฉพาะช่วงนอก (อีเมลที่มีชื่อคน -> EMAIL, URL -> HOST, connection string -> SECRET)
5. ชื่อองค์กรกับตัวย่อในวงเล็บ รายงานแยกสองรายการ
6. ช่อง text ต้องคัดลอกจากเอกสารตรงทุกตัวอักษร ห้ามแก้ ห้ามแปล"""

EXAMPLES = """ตัวอย่าง (ข้อความ -> รายการที่ต้องรายงาน)
- "ผู้ประสานงาน คุณสมชาย ใจดี โทร 02 123 4567 ต่อ 89" -> PERSON "สมชาย ใจดี", PHONE "02 123 4567 ต่อ 89"
- "Khun Thanaporn (ชื่อเล่น บี) Emp No. EMP218883" -> PERSON "Thanaporn", PERSON "บี", PERSON_ID "EMP218883"
- "พ.ต.ท.วิชัย รักชาติ ประธานกรรมการ" -> PERSON "วิชัย รักชาติ"
- "หน่วยงานผู้ว่าจ้าง: บริษัท ไทยชัย รีเทล จำกัด (TCR)" -> CUSTOMER_ORG "บริษัท ไทยชัย รีเทล จำกัด", CUSTOMER_ORG "TCR"
- "ชื่อโครงการ: Customer Portal Migration" -> PROJECT "Customer Portal Migration"
- "รวมเป็นเงิน 7,670,000 บาท (เจ็ดล้านหกแสนเจ็ดหมื่นบาทถ้วน)" -> PRICE "7,670,000", PRICE "เจ็ดล้านหกแสนเจ็ดหมื่นบาทถ้วน"
- "ค่าบำรุงรักษาปีถัดไปคิด 15% ของราคาซอฟต์แวร์" -> PRICE "15%"
- "สัญญาเลขที่ 100/2568" -> DOC_ID "100/2568"
- "login uat_vendor03 / Welcome@2549" -> ACCOUNT "uat_vendor03", SECRET "Welcome@2549"
- "Server=web-dev-01;User Id=app01;Password=Pa55;" -> SECRET ทั้งสาย
- "เรียก API ที่ https://portal.tcr.co.th/login" -> HOST "https://portal.tcr.co.th/login"
- "esb01-dev.tcr.co.th  10.191.89.75  Ubuntu 22.04" -> HOST "esb01-dev.tcr.co.th", IP "10.191.89.75"
- "ปฏิบัติตาม ISO/IEC 27001 และแนวปฏิบัติของ ธปท. ติดตั้งบน Oracle Database 19c" -> ไม่มี"""

OUT_FMT = 'ตอบเป็น JSON เท่านั้น รูปแบบ {"findings":[{"text":"...","type":"..."}]} ถ้าไม่พบให้คืน {"findings":[]}'

ROLE_PROMPT = """อ่านต้นเอกสารงาน IT ต่อไปนี้ แล้วระบุบทบาทขององค์กรและชื่อในเอกสาร คัดลอกชื่อตรงทุกตัวอักษร ทุกรูปเขียน
- customer_names: ลูกค้า ผู้ว่าจ้าง หน่วยงานเจ้าของโครงการ หรือหน่วยงานที่ออก TOR (ชื่อเต็ม อังกฤษ ตัวย่อ หน่วยย่อย)
- provider_names: ผู้จัดทำเอกสาร ผู้รับจ้าง ผู้ขาย
- project_names: ชื่อเฉพาะของโครงการและชื่อรหัส (ไม่รวมคำว่า "โครงการ")
- third_parties: องค์กรอื่นที่ไม่ใช่ลูกค้าหรือผู้จัดทำ เช่น หน่วยงานกำกับ ผู้ผลิตผลิตภัณฑ์ ลูกค้ารายอื่นในผลงานที่ผ่านมา
ใส่เฉพาะชื่อองค์กรและชื่อโครงการ ห้ามใส่ชื่อบุคคล (ผู้ติดต่อ ผู้ลงนาม) และห้ามใส่เลขที่เอกสาร เลขอ้างอิง หรือรหัสที่มีตัวเลข เช่น "RE-PRE-2570-0453" "ABC/IT/12/2568"
ตอบเป็น JSON เท่านั้น รูปแบบ {"customer_names":[],"provider_names":[],"project_names":[],"third_parties":[]}"""

REVIEW_PROMPT = """ด้านล่างคือข้อความ และรายการป้ายที่ผู้ติดป้ายคนแรกทำไว้
ตรวจทีละรายการตามนิยามและกติกาขอบ:
1. ตัดรายการที่ไม่เข้านิยาม (ผลิตภัณฑ์ มาตรฐาน หน่วยงานกำกับ ตัวเลขทั่วไป ฯลฯ)
2. แก้ขอบที่ผิด (มีคำนำหน้า หน่วยเงิน คำบอกประเภท) และแก้ประเภทที่ผิด
3. อ่านข้อความทั้งหมดอีกรอบ เพิ่มจุดที่ตกหล่น โดยเฉพาะชื่อเล่น ตัวย่อองค์กร ชื่อในอีเมลหรือตาราง และค่าทางเทคนิค
คืนรายการสุดท้ายที่ถูกต้องทั้งหมด (ไม่ใช่เฉพาะส่วนที่แก้)"""


def guard(path):
    """ห้ามส่งเอกสารจริงขึ้น cloud: ตรวจทั้งชื่อโฟลเดอร์และที่มาของไฟล์ที่ extract บันทึกไว้"""
    if is_real_path(path):
        sys.exit("ปฏิเสธ: โฟลเดอร์นี้มาจากเอกสารจริง ห้ามส่งขึ้น cloud (ใช้ annotate/prelabel.py กับ Qwen ภายในแทน)")
    files = load_files(path)
    if not files:
        sys.exit("ปฏิเสธ: ไม่พบ files.tsv จึงตรวจที่มาของข้อความไม่ได้")
    manifests = {}
    bad = 0
    for src in files.values():
        parts = [p for p in re.split(r"[\\/]+", src) if p]
        if any(p.lower().startswith("real") for p in parts):
            sys.exit("ปฏิเสธ: work dir นี้ดึงข้อความมาจากโฟลเดอร์เอกสารจริง ห้ามส่งขึ้น cloud")
        if parts[-1].lower() == "manifest.csv":  # extract ดึง manifest มาด้วย cmd_label ข้ามให้ ไม่ส่งขึ้น cloud
            continue
        # ยอมเฉพาะ TOR ที่มีลิงก์สาธารณะใน manifest.csv ของโฟลเดอร์นั้น
        folder = ROOT / Path(*parts[:-1]) if not Path(src).is_absolute() else Path(src).parent
        if folder not in manifests:
            man = folder / "manifest.csv"
            rows = list(csv.DictReader(open(man, encoding="utf-8-sig", newline=""))) if man.exists() else []
            manifests[folder] = {r.get("file", "").strip(): (r.get("url") or "").strip() for r in rows}
        url = manifests[folder].get(parts[-1], "")
        bad += not url.lower().startswith(("http://", "https://"))
    if bad:
        sys.exit(f"ปฏิเสธ: {bad} ไฟล์ไม่มีลิงก์สาธารณะใน manifest.csv ส่งขึ้น cloud ได้เฉพาะ TOR ที่เผยแพร่สาธารณะ "
                 "(กรอก manifest แล้วรัน annotate/tor_manifest.py ให้ผ่านก่อน)")


class Cloud:
    def __init__(self, model):
        self.url = os.environ.get("PIIREDACT_CLOUD_BASE_URL", "").rstrip("/")
        self.key = os.environ.get("PIIREDACT_CLOUD_API_KEY")
        if not self.key:
            sys.exit("ตั้ง PIIREDACT_CLOUD_API_KEY ก่อน")
        if not self.url or any(h and h in self.url for h in os.environ.get("PIIREDACT_INTERNAL_HOSTS", "").split(",")):
            sys.exit("base url นี้คือ gateway ภายในของ Qwen ไม่ใช่ cloud")
        self.model = model
        self.lock = Lock()
        self.st = Counter()

    def ask(self, system, user):
        body = {"model": self.model, "max_tokens": 32000,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.url + "/chat/completions",
                                             data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                             headers={"Authorization": "Bearer " + self.key,
                                                      "Content-Type": "application/json; charset=utf-8"})
                with urllib.request.urlopen(req, timeout=900) as r:
                    data = json.loads(r.read().decode("utf-8"))
                ch = data["choices"][0]
                u = data.get("usage") or {}
                with self.lock:
                    self.st["calls"] += 1
                    self.st["tok_in"] += u.get("prompt_tokens") or 0
                    self.st["tok_out"] += u.get("completion_tokens") or 0
                    self.st["truncated"] += ch.get("finish_reason") == "length"
                obj = parse_json(ch["message"].get("content") or "")
                if obj is None:
                    with self.lock:
                        self.st["parse_fail"] += 1
                    continue
                return obj
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, KeyError) as e:
                with self.lock:
                    self.st[f"retry:{type(e).__name__}"] += 1
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("เรียก model ไม่สำเร็จ 4 ครั้ง")


def findings(obj):
    out = []
    for f in (obj or {}).get("findings") or []:
        if isinstance(f, dict) and isinstance(f.get("text"), str) and str(f.get("type", "")).upper() in TYPES:
            out.append({"text": f["text"], "type": f["type"].upper()})
    return out


def role_context(p):
    if not p:
        return ""
    part = lambda k: ", ".join(f'"{x}"' for x in p.get(k) or [] if isinstance(x, str)) or "-"  # noqa: E731
    return ("\n\nบทบาทในเอกสารนี้ (จากการอ่านต้นเอกสาร)\n"
            f"- ลูกค้า (CUSTOMER_ORG): {part('customer_names')}\n- ผู้จัดทำ (PROVIDER_ORG): {part('provider_names')}\n"
            f"- โครงการ (PROJECT): {part('project_names')}\n- บุคคลที่สาม (ไม่ติด): {part('third_parties')}")


def run_item(cl, text, head, techs, profile_cache, doc_id):
    """คืน {tech: findings} ทำเฉพาะเทคนิคที่ขอ (review ต้องใช้ผลของ role)"""
    res = {}
    if "zero" in techs:
        res["zero"] = findings(cl.ask(DEFS + "\n\n" + OUT_FMT, text))
    if "fewshot" in techs:
        res["fewshot"] = findings(cl.ask(DEFS + "\n\n" + EXAMPLES + "\n\n" + OUT_FMT, text))
    if "role" in techs or "review" in techs:
        with cl.lock:
            p = profile_cache.get(doc_id)
        if p is None:
            p = cl.ask(ROLE_PROMPT, head) or {}
            with cl.lock:
                profile_cache[doc_id] = p
        sys_r = DEFS + "\n\n" + EXAMPLES + role_context(p) + "\n\n" + OUT_FMT
        res["role"] = findings(cl.ask(sys_r, text))
        if "review" in techs:
            user = f"ข้อความ:\n{text}\n\nรายการของผู้ติดป้ายคนแรก:\n" + json.dumps({"findings": res["role"]}, ensure_ascii=False)
            res["review"] = findings(cl.ask(sys_r + "\n\n" + REVIEW_PROMPT, user))
    return res


def run_all(items, models, techs, cache_dir, workers, rep=0):
    """items = [(id, text, doc_id, head)] ผลเก็บใน cache_dir/<model>.jsonl รันซ้ำทำต่อจากที่ค้าง
    rep > 0 = รอบซ้ำอิสระของ model เดิม เก็บแยกที่ <model>.r<rep>.jsonl (ใช้ดูความคงที่ของ model)"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for m in models:
        tag = m if not rep else f"{m}.r{rep}"
        path = cache_dir / f"{tag}.jsonl"
        done = {}
        if path.exists():
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                done[r["id"]] = r["res"]
        prof_path = cache_dir / f"{tag}.profiles.json"
        profiles = json.loads(prof_path.read_text(encoding="utf-8")) if prof_path.exists() else {}
        todo = [x for x in items if x[0] not in done or not set(techs) <= set(done[x[0]])]
        cl = Cloud(m)
        t0, n = time.time(), 0
        with open(path, "a", encoding="utf-8") as fo, ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(run_item, cl, text, head, techs, profiles, did): iid for iid, text, did, head in todo}
            for f in as_completed(futs):
                iid = futs[f]
                try:
                    res = {**done.get(iid, {}), **f.result()}
                except Exception as e:  # noqa: BLE001
                    print(f"  [{m}] {iid}: {type(e).__name__}")
                    continue
                done[iid] = res
                fo.write(json.dumps({"id": iid, "res": res}, ensure_ascii=False) + "\n")
                fo.flush()
                n += 1
                if n % 10 == 0 or n == len(todo):
                    print(f"  [{m}] {n}/{len(todo)}  {time.time() - t0:.0f} วินาที")
        prof_path.write_text(json.dumps(profiles, ensure_ascii=False), encoding="utf-8")
        print(f"[{m}] เรียก {cl.st['calls']} ครั้ง token เข้า {cl.st['tok_in']:,} ออก {cl.st['tok_out']:,} "
              f"JSON เสีย {cl.st['parse_fail']} ถูกตัด {cl.st['truncated']} อื่น ๆ "
              f"{ {k: v for k, v in cl.st.items() if k.startswith('retry')} }")
        out[m] = done
    return out


def locate_abbr(text, needle):
    """เหมือน prelabel.locate แต่ยอมรับตัวย่อไทยที่ลงท้ายด้วยจุด (กมช. ธ.ก.ส.) แม้ติดกับคำไทยด้านซ้าย
    ภาษาไทยไม่เว้นวรรค ตัวย่อจึงมักติดคำหน้า ("ปัจจุบันกมช.") และตัวย่อที่มีจุดแทบไม่บังเอิญอยู่กลางคำ"""
    hits = locate(text, needle)
    n = needle.strip()
    if not hits and len(n) >= 3 and THAI_ABBR.fullmatch(n):
        hits = [(m.start(), m.end()) for m in re.finditer(re.escape(n), text)]
    return hits


def spans_of(text, fs, src):
    out, miss = [], 0
    for f in fs:
        hits = locate_abbr(text, f["text"])
        miss += not hits
        out += [(s, e, f["type"], src) for s, e in hits]
    return resolve(out), miss


def combine(text, per_model, how):
    """union: ทุกช่วงจากทุก model (ทับกันเก็บช่วงยาว) / agree: ช่วงที่ทุก model ให้ตรงกันทั้งขอบและประเภท"""
    sets = [{(s, e, t) for s, e, t, _ in spans_of(text, fs, m)[0]} for m, fs in per_model.items()]
    if how == "agree":
        return sorted(set.intersection(*sets))
    allsp = []
    for m, fs in per_model.items():
        allsp += [(s, e, t, m) for s, e, t, _ in spans_of(text, fs, m)[0]]
    both = set.intersection(*sets)
    return [(s, e, t, "both" if (s, e, t) in both else src) for s, e, t, src in resolve(allsp)]


# ---------------------------------------------------------------- eval บนชุดสังเคราะห์ (มีเฉลย)

def cmd_eval(a):
    from score import score
    from public_bench import overlap_prf
    src = ROOT / "data/synth_v2/test.jsonl"
    docs = [json.loads(line) for line in open(src, encoding="utf-8")]
    by_type = defaultdict(list)
    for d in docs:
        by_type[d["doc_type"]].append(d)
    rng = random.Random(a.seed)
    per = max(1, a.n // len(by_type))
    pick = [d for t in sorted(by_type) for d in rng.sample(by_type[t], min(per, len(by_type[t])))]
    items = [(d["id"], d["text"], d["id"], d["text"][:DOC_HEAD]) for d in pick]
    cache = Path(a.cache or ROOT / "runs_cloud" / f"synth_eval_{PROMPT_VER}")
    res = run_all(items, a.models, TECHS, cache, a.workers)
    ok = [d for d in pick if all(d["id"] in res[m] and set(TECHS) <= set(res[m][d["id"]]) for m in a.models)]
    rows = []

    def add(name, preds):
        sc = score(ok, preds, by_bucket=False)
        st, ov = sc["strict"]["micro"], overlap_prf(ok, preds)
        rows.append((name, st["p"], st["r"], st["f1"], ov["f1"], sc["redaction"]["entity_leak_rate"],
                     sc["traps"]["hit_rate"]))
    for m in a.models:
        for t in TECHS:
            add(f"{m} / {t}", [[(s, e, ty) for s, e, ty, _ in spans_of(d["text"], res[m][d["id"]][t], m)[0]] for d in ok])
    for t in ("role", "review"):
        for how in ("union", "agree"):
            add(f"รวมสอง model ({how}) / {t}",
                [[(s, e, ty) for s, e, ty, *_ in combine(d["text"], {m: res[m][d["id"]][t] for m in a.models}, how)]
                 for d in ok])
    lines = ["# เทียบเทคนิค prompt ของ LLM cloud สำหรับทำป้ายร่างเฉลย", "",
             f"ชุดสังเคราะห์ `data/synth_v2/test.jsonl` สุ่มตามชนิดเอกสาร {len(ok)} ฉบับ (seed {a.seed}) ผลจาก `{cache}` "
             "วัดกับเฉลยของชุดสังเคราะห์ ทั้ง 15 ประเภท", "",
             "| model / เทคนิค | strict P | strict R | strict F1 | overlap F1 | leak | trap hit |",
             "|---|---|---|---|---|---|---|"]
    f3 = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    for r in rows:
        lines.append(f"| {r[0]} | " + " | ".join(f3(x) for x in r[1:]) + " |")
    out = ROOT / "reports" / "cloud_label_eval.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[4:]))
    print(f"-> {out}")


# ---------------------------------------------------------------- ติดป้ายร่างใน work dir (TOR)

def cmd_label(a):
    work = Path(a.work)
    guard(work)
    skip = {k for k, v in load_files(work).items() if re.split(r"[\\/]+", v)[-1].lower() == "manifest.csv"}
    sample = [c for c in (json.loads(line) for line in open(work / "sample.jsonl", encoding="utf-8"))
              if c["doc"] not in skip]
    if a.only:
        keep = {x.strip() for x in open(a.only, encoding="utf-8") if x.strip()}
        sample = [c for c in sample if c["id"] in keep]
    sample = sample[:a.limit or None]
    heads = {}
    need = {c["doc"] for c in sample}
    for line in open(work / "docs.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d["id"] in need:
            heads[d["id"]] = d["text"][:DOC_HEAD]
    items = [(c["id"], c["text"], c["doc"], heads.get(c["doc"], c["text"])) for c in sample]
    techs = TECHS[:TECHS.index(a.tech) + 1] if a.tech in ("role", "review") else [a.tech]
    res = run_all(items, a.models, techs, work / f"cloud_{PROMPT_VER}", a.workers, a.rep)
    st = Counter()
    with open(work / a.out, "w", encoding="utf-8") as fo:
        for c in sample:
            if not all(c["id"] in res[m] for m in a.models):
                st["missing"] += 1
                continue
            sp = combine(c["text"], {m: res[m][c["id"]][a.tech] for m in a.models}, "union")
            for x in sp:
                st[f"src:{x[3]}"] += 1
            fo.write(json.dumps({"id": c["id"], "spans": [list(x) for x in sp],
                                 "model": "+".join(a.models) + f"/{a.tech}/{PROMPT_VER}"}, ensure_ascii=False) + "\n")
    print(f"ป้ายร่าง {len(sample) - st['missing']} ท่อน", dict(st))
    print(f"-> {work / a.out}  (หน้าเว็บ: เลือกป้ายร่าง cloud, src both = สอง model ตรงกัน)")


# ---------------------------------------------------------------- ผู้เชี่ยวชาญแก้ป้ายร่างไปเท่าไร (รายงานใน paper)

def cmd_review(a):
    """เทียบป้ายร่าง cloud กับป้ายที่ผู้เชี่ยวชาญบันทึก: เก็บไว้ ตัดทิ้ง แก้ขอบ แก้ประเภท เพิ่มเอง แยกตามที่มาและประเภท"""
    work = Path(a.work)
    guard(work)
    load = lambda fn: {r["id"]: r for r in (json.loads(x) for x in open(work / fn, encoding="utf-8") if x.strip())}  # noqa: E731
    draft, gold = load("prelabels_cloud.jsonl"), load(f"gold_{a.ann}.jsonl")
    ids = [i for i in gold if gold[i].get("status") != "skip" and i in draft]
    st, by_src, by_type = Counter(), defaultdict(Counter), defaultdict(Counter)
    for i in ids:
        d = [tuple(x[:4]) for x in draft[i]["spans"]]
        g = {tuple(x[:3]) for x in gold[i]["spans"]}
        hit = set()
        for s, e, t, src in d:
            if (s, e, t) in g:
                k = "kept"
                hit.add((s, e, t))
            else:
                ov = [x for x in g if x[0] < e and s < x[1]]
                k = ("boundary" if any(x[2] == t for x in ov) else "retyped") if ov else "removed"
                hit.update(ov)
            st[k] += 1
            by_src["both" if src == "both" else "one model"][k] += 1
            by_type[t][k] += 1
        for x in g - hit:
            st["added"] += 1
            by_type[x[2]]["added"] += 1
        st["gold"] += len(g)
    n_d = sum(st[k] for k in ("kept", "boundary", "retyped", "removed"))
    print(f"ท่อนที่ตรวจแล้ว {len(ids)} ป้ายร่าง {n_d} ป้ายสุดท้าย {st['gold']}")
    if not n_d:
        return
    pr, rc = st["kept"] / n_d, st["kept"] / max(st["gold"], 1)
    print(f"เก็บไว้ตรงทุกตัวอักษร {st['kept']} ({pr:.1%} ของป้ายร่าง)  แก้ขอบ {st['boundary']}  แก้ประเภท {st['retyped']}  "
          f"ตัดทิ้ง {st['removed']}  เพิ่มเอง {st['added']}")
    print(f"ป้ายร่างเทียบป้ายสุดท้าย: P {pr:.3f} R {rc:.3f} F1 {2 * pr * rc / (pr + rc) if pr + rc else 0:.3f}")
    print("\nแยกตามที่มา (both = สอง model ตรงกัน)")
    for k, c in sorted(by_src.items()):
        n = sum(c.values())
        print(f"  {k:10s} {n:5d} เก็บไว้ {c['kept'] / n:.1%}  ตัดทิ้ง {c['removed'] / n:.1%}")
    print("\nแยกตามประเภท: เก็บไว้ / แก้ขอบ / แก้ประเภท / ตัดทิ้ง / เพิ่มเอง")
    for t in TYPES:
        c = by_type.get(t)
        if c:
            print(f"  {t:13s} " + " / ".join(str(c[k]) for k in ("kept", "boundary", "retyped", "removed", "added")))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--n", type=int, default=36)
    e.add_argument("--seed", type=int, default=2569)
    e.add_argument("--cache", help="โฟลเดอร์ผลที่เก็บไว้ (ค่าตั้งต้น runs_cloud/synth_eval_<PROMPT_VER>) ใช้วัดผลรอบเก่าซ้ำโดยไม่เรียก model")
    l = sub.add_parser("label")  # noqa: E741
    l.add_argument("--work", required=True)
    l.add_argument("--tech", default="review", choices=TECHS)
    l.add_argument("--limit", type=int, default=0)
    l.add_argument("--only", help="ไฟล์รายชื่อ id ท่อน (บรรทัดละ id) ทำเฉพาะท่อนเหล่านี้")
    l.add_argument("--rep", type=int, default=0, help="รอบซ้ำที่ (0 = รอบแรก) แต่ละรอบเรียก model ใหม่ทั้งหมด")
    l.add_argument("--out", default="prelabels_cloud.jsonl",
                   help="ไฟล์ผลใน --work (ใช้ชื่ออื่นเมื่อรัน model เทียบ เพื่อไม่ทับป้ายร่างที่ผู้เชี่ยวชาญใช้)")
    r = sub.add_parser("review")
    r.add_argument("--work", required=True)
    r.add_argument("--ann", default="final", help="ชื่อผู้ตรวจในหน้าเว็บ (gold_<ann>.jsonl) ค่าตั้งต้น final")
    for p in (e, l):
        p.add_argument("--models", nargs="+", default=MODELS)
        p.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"eval": cmd_eval, "label": cmd_label, "review": cmd_review}[a.cmd](a)


if __name__ == "__main__":
    main()
