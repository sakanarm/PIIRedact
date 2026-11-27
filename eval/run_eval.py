"""วัดความสามารถจับ PII / ข้อมูลลับ ของ model ผ่าน LiteLLM (OpenAI-compatible)

ใช้:
  set LITELLM_API_KEY=sk-...
  python eval/run_eval.py --model Qwen3.6 --suite general
  python eval/run_eval.py --model Qwen3.6 --suite it --mode full

mode (เฉพาะ suite it):
  rules    กฎ/regex อย่างเดียว
  single   LLM รอบเดียว prompt เดียว
  profile  ให้ LLM สรุปก่อนว่าใครคือลูกค้า/ผู้จัดทำ/โครงการ แล้วค่อยตรวจโดยมีบริบทนั้น
  split    แยกตรวจ 3 รอบตามกลุ่ม (บุคคล / ธุรกิจ / เทคนิค) แล้วรวมผล
  full     rules + profile + split + รอบตรวจซ้ำบนข้อความที่ปิดแล้ว (audit)
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------- prompts

GENERAL_PROMPT = """คุณเป็นระบบตรวจจับข้อมูลส่วนบุคคล (PII) ในเอกสารภาษาไทยและอังกฤษ ผลของคุณจะถูกส่งให้คนตรวจทานอีกชั้น ดังนั้นถ้าไม่แน่ใจให้รายงานไว้ก่อน การปล่อยหลุดเสียหายกว่าการจับเกิน

ให้หาทุกจุดในเอกสารที่เป็นข้อมูลระบุหรือเชื่อมโยงถึงบุคคลธรรมดา แล้วจัดประเภท:
- PERSON: ชื่อ นามสกุล ชื่อเล่น ของบุคคล (ไม่รวมคำนำหน้า เช่น นาย นางสาว คุณ ดร. พี่ น้อง)
- NATIONAL_ID: เลขบัตรประชาชน 13 หลัก
- PASSPORT: เลขหนังสือเดินทาง
- PHONE: เบอร์โทรศัพท์ของบุคคล (รวมที่เขียนด้วยเลขไทย)
- EMAIL: อีเมล
- ADDRESS: ที่อยู่ ให้คืนทั้งก้อนต่อเนื่องเป็นรายการเดียว
- BANK_ACCOUNT: เลขบัญชีธนาคาร
- CREDIT_CARD: เลขบัตรเครดิต/เดบิต
- DATE_OF_BIRTH: วันเกิด
- LICENSE_PLATE: ทะเบียนรถ
- ONLINE_ID: ไอดีไลน์ ชื่อบัญชีโซเชียล
- MEDICAL_ID: เลข HN หรือเลขประจำตัวผู้ป่วย
- SENSITIVE: ข้อมูลอ่อนไหวของบุคคล เช่น โรค ประวัติการรักษา ศาสนา เชื้อชาติ ประวัติอาชญากรรม
- OTHER: ข้อมูลระบุตัวบุคคลแบบอื่น

กติกา:
1. ช่อง text ต้องคัดลอกจากเอกสารตรงทุกตัวอักษร ห้ามแก้ ห้ามจัดรูปแบบใหม่ ห้ามแปลงเลขไทยเป็นอารบิก
2. ไม่ต้องรายงาน: ชื่อบริษัท/หน่วยงาน จำนวนเงิน เลขที่เอกสาร รหัสสินค้า เลขออเดอร์ เบอร์กลางของหน่วยงาน วันที่ทั่วไปที่ไม่ใช่วันเกิด
3. คำที่เป็นได้ทั้งชื่อคนและคำทั่วไป ให้ดูบริบทว่าในประโยคนั้นหมายถึงคนหรือไม่
4. ถ้าไม่พบ PII ให้คืน findings เป็นรายการว่าง

ตอบเป็น JSON เท่านั้น รูปแบบ {"findings":[{"text":"...","type":"..."}]}"""

IT_INTRO = """คุณเป็นระบบตรวจหาข้อมูลที่ต้องปิดบังในเอกสารงาน IT (proposal, TOR, เอกสารโครงการ) ที่เขียนภาษาไทยปนอังกฤษ เป้าหมายคือเมื่อปิดแล้ว ผู้อ่านต้องไม่รู้ว่าลูกค้าคือใคร บุคคลที่เกี่ยวข้องคือใคร ราคาเท่าไร และเข้าถึงระบบไม่ได้ ผลของคุณจะมีคนตรวจทานอีกชั้น ถ้าไม่แน่ใจให้รายงานไว้ก่อน"""

IT_GROUPS = {
    "A": """กลุ่มบุคคล:
- PERSON: ชื่อ นามสกุล ชื่อเล่น ชื่อย่อ ของบุคคล ทั้งไทยและอังกฤษ (ไม่รวมคำนำหน้า เช่น คุณ K. Mr. พี่ นาย) คนเดียวกันที่เขียนหลายแบบให้รายงานทุกแบบ
- PHONE: เบอร์โทรศัพท์
- EMAIL: อีเมลทุกรายการ (โดเมนอีเมลเปิดเผยองค์กรได้)
- ADDRESS: ที่อยู่ ให้คืนทั้งก้อนต่อเนื่อง
- PERSON_ID: เลขบัตรประชาชน เลขใบรับรอง/ใบอนุญาตส่วนบุคคล รหัสพนักงาน""",
    "B": """กลุ่มธุรกิจ:
- CUSTOMER_ORG: ชื่อองค์กรลูกค้าหรือหน่วยงานเจ้าของโครงการ รวมทุกรูปเขียน ทั้งชื่อเต็มไทย ชื่ออังกฤษ ตัวย่อ และชื่อเรียกสั้น ให้รายงานแยกทุกรูป
- PROJECT: ชื่อโครงการเฉพาะ และชื่อรหัสโครงการ (codename)
- PRICE: มูลค่าโครงการ งบประมาณ ราคากลาง ส่วนลด ค่าใช้จ่ายของโครงการนี้ รวมจำนวนเงินที่เขียนเป็นตัวหนังสือ
- DOC_ID: เลขที่ข้อเสนอ เลขที่สัญญา เลข PO
- TAX_ID: เลขประจำตัวผู้เสียภาษี/เลขนิติบุคคล""",
    "C": """กลุ่มเทคนิค:
- IP: IP address และ subnet
- HOST: hostname, FQDN, URL ภายใน
- SECRET: รหัสผ่าน API key token และ connection string (คืนทั้งสาย)
- ACCOUNT: ชื่อบัญชีผู้ใช้ระบบ""",
}

IT_RULES = """กติกา:
1. ช่อง text ต้องคัดลอกจากเอกสารตรงทุกตัวอักษร ห้ามแก้ ห้ามแปล ห้ามจัดรูปแบบใหม่
2. ห้ามรายงาน: ชื่อผลิตภัณฑ์/เทคโนโลยี/เวอร์ชัน ชื่อผู้ผลิตหรือ vendor ของผลิตภัณฑ์ มาตรฐาน กฎหมาย หน่วยงานกำกับหรือหน่วยงานบุคคลที่สามที่ไม่ใช่ลูกค้า ตัวเลขทั่วไป (SLA จำนวนผู้ใช้ จำนวนวัน หมายเลข port)
3. ถ้าไม่พบให้คืน findings เป็นรายการว่าง

ตอบเป็น JSON เท่านั้น รูปแบบ {"findings":[{"text":"...","type":"..."}]}"""

PROFILE_PROMPT = """อ่านเอกสารงาน IT ต่อไปนี้ แล้วสรุปว่าใครเป็นใครในเอกสาร โดยคัดลอกชื่อตามที่ปรากฏตรงทุกตัวอักษร
- customer_names: ทุกรูปเขียนของชื่อองค์กรลูกค้าหรือหน่วยงานเจ้าของโครงการ (ชื่อเต็มไทย อังกฤษ ตัวย่อ ชื่อเรียกสั้น)
- provider_names: ทุกรูปเขียนของชื่อบริษัทผู้จัดทำเอกสารหรือผู้ให้บริการ
- project_names: ชื่อโครงการเฉพาะและชื่อรหัสโครงการ
- third_parties: องค์กรอื่นที่ถูกเอ่ยถึงแต่ไม่ใช่ลูกค้า เช่น ผู้ผลิตผลิตภัณฑ์ หน่วยงานกำกับ
ตอบเป็น JSON เท่านั้น"""

AUDIT_PROMPT = """เอกสารงาน IT ต่อไปนี้ผ่านการปิดบังแล้ว จุดที่ปิดแสดงเป็น [ปิด] สมมติว่าคุณเป็นคนนอกที่พยายามสืบว่า ลูกค้าคือใคร บุคคลที่เกี่ยวข้องคือใคร ราคาเท่าไร หรือพยายามเข้าระบบ
ให้หาข้อความที่ยังหลงเหลืออยู่ซึ่งยังเปิดเผยสิ่งเหล่านี้ได้ เช่น ชื่อคน ชื่อเล่น ตัวย่อองค์กรลูกค้า ชื่อโครงการ จำนวนเงิน เบอร์โทร อีเมล IP hostname รหัสผ่าน key ชื่อบัญชี
ไม่ต้องรายงานชื่อผลิตภัณฑ์ มาตรฐาน หน่วยงานบุคคลที่สาม หรือตัวเลขทั่วไป
ช่อง text ต้องคัดลอกตรงทุกตัวอักษร ถ้าไม่เหลืออะไรให้คืน findings เป็นรายการว่าง
ตอบเป็น JSON เท่านั้น รูปแบบ {"findings":[{"text":"...","type":"..."}]}"""

FINDINGS_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "type": {"type": "string"}},
                "required": ["text", "type"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["findings"],
    "additionalProperties": False,
}

_STR_LIST = {"type": "array", "items": {"type": "string"}}
PROFILE_SCHEMA = {
    "type": "object",
    "properties": {"customer_names": _STR_LIST, "provider_names": _STR_LIST,
                   "project_names": _STR_LIST, "third_parties": _STR_LIST},
    "required": ["customer_names", "provider_names", "project_names", "third_parties"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------- model call


class Client:
    def __init__(self, base_url, api_key, model):
        self.base_url, self.api_key, self.model = base_url.rstrip("/"), api_key, model
        self.calls = self.parse_fail = self.truncated = 0
        self.tokens_in = self.tokens_out = 0

    def ask(self, system, user, schema, name="out"):
        body = {
            "model": self.model, "temperature": 0, "max_tokens": 4000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": name, "strict": True, "schema": schema}},
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": "Bearer " + self.api_key,
                     "Content-Type": "application/json; charset=utf-8"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self.calls += 1
        usage = data.get("usage", {})
        self.tokens_in += usage.get("prompt_tokens") or 0
        self.tokens_out += usage.get("completion_tokens") or 0
        if data["choices"][0].get("finish_reason") == "length":
            self.truncated += 1
        content = data["choices"][0]["message"].get("content") or ""
        obj = parse_json(content)
        if obj is None:
            self.parse_fail += 1
            return {}
        return obj


def parse_json(content: str):
    s = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return None


def as_findings(obj):
    out = []
    for it in (obj.get("findings", []) if isinstance(obj, dict) else []):
        if isinstance(it, dict) and isinstance(it.get("text"), str) and it["text"].strip():
            out.append({"text": it["text"], "type": str(it.get("type", ""))})
    return out


def doc_block(text):
    return "เอกสาร:\n<document>\n" + text + "\n</document>"

# ---------------------------------------------------------------- detectors

RULES = [
    ("SECRET", r"[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s@]+@[^\s]+"),          # URL ที่ฝังรหัสผ่าน
    ("EMAIL", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ("IP", r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?:/\d{1,2})?(?![\d.])"),
    ("HOST", r"(?<![\w@.-])(?:[a-z0-9-]+\.){2,}[a-z]{2,}(?![\w-])"),
    ("TAX_ID", r"(?<!\d)\d{13}(?!\d)"),
    ("PHONE", r"(?<![\d-])(?:\+66[ -]?\d|0[ -]?\d)(?:[ -]?\d){7,8}(?![\d-])"),
    ("SECRET", r"(?<![A-Za-z0-9])[A-Za-z]{2,6}_[A-Za-z]{2,6}_[A-Fa-f0-9]{24,}(?![A-Za-z0-9])"),
]


def detect_rules(text):
    found = []
    for typ, pat in RULES:
        for m in re.finditer(pat, text):
            found.append({"text": m.group(0), "type": typ})
    return found


def detect_single(client, text, extra=""):
    system = "\n\n".join([IT_INTRO, IT_GROUPS["A"], IT_GROUPS["B"], IT_GROUPS["C"], IT_RULES])
    return as_findings(client.ask(system, extra + doc_block(text), FINDINGS_SCHEMA, "findings"))


def detect_split(client, text, extra=""):
    out = []
    for g in "ABC":
        system = "\n\n".join([IT_INTRO, "รอบนี้ให้หาเฉพาะกลุ่มต่อไปนี้:", IT_GROUPS[g], IT_RULES])
        out += as_findings(client.ask(system, extra + doc_block(text), FINDINGS_SCHEMA, "findings"))
    return out


def get_profile(client, text):
    p = client.ask(PROFILE_PROMPT, doc_block(text), PROFILE_SCHEMA, "profile")
    return {k: [s for s in p.get(k, []) if isinstance(s, str) and s.strip()] for k in PROFILE_SCHEMA["properties"]}


def profile_context(p):
    return ("บริบทของเอกสาร (สรุปไว้ก่อนแล้ว):\n"
            f"- ลูกค้า/เจ้าของโครงการ: {', '.join(p['customer_names']) or '-'}  -> ทุกรูปเขียนต้องรายงานเป็น CUSTOMER_ORG\n"
            f"- ผู้จัดทำเอกสาร: {', '.join(p['provider_names']) or '-'}\n"
            f"- โครงการ: {', '.join(p['project_names']) or '-'}  -> ต้องรายงานเป็น PROJECT\n"
            f"- องค์กรบุคคลที่สาม (ห้ามรายงาน): {', '.join(p['third_parties']) or '-'}\n\n")


def profile_findings(p):
    return ([{"text": s, "type": "CUSTOMER_ORG"} for s in p["customer_names"]]
            + [{"text": s, "type": "PROJECT"} for s in p["project_names"]])


def redact(text, findings):
    out = text
    for f in sorted(findings, key=lambda f: -len(f["text"])):
        if len(norm(f["text"])) >= 2:
            out = out.replace(f["text"], "[ปิด]")
    return out


def detect_audit(client, text, findings):
    return as_findings(client.ask(AUDIT_PROMPT, doc_block(redact(text, findings)), FINDINGS_SCHEMA, "findings"))


def dedupe(findings):
    seen, out = set(), []
    for f in findings:
        k = norm(f["text"])
        if k and k not in seen and "[ปิด]" not in f["text"]:
            seen.add(k)
            out.append(f)
    return out


def run_mode(mode, client, text):
    if mode == "rules":
        return detect_rules(text)
    if mode == "single":
        return detect_single(client, text)
    if mode == "split":
        return dedupe(detect_split(client, text))
    if mode == "profile":
        p = get_profile(client, text)
        return dedupe(profile_findings(p) + detect_single(client, text, profile_context(p)))
    if mode == "full":
        p = get_profile(client, text)
        f = dedupe(detect_rules(text) + profile_findings(p) + detect_split(client, text, profile_context(p)))
        return dedupe(f + detect_audit(client, text, f))
    raise ValueError(mode)

# ---------------------------------------------------------------- scoring


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def coverage(gold: str, preds: list) -> float:
    """สัดส่วนตัวอักษรของ gold ที่ถูก prediction ครอบ (ไม่นับช่องว่าง)"""
    g = norm(gold)
    covered = [False] * len(g)
    for p in preds:
        pn = norm(p)
        if not pn:
            continue
        if g in pn:
            return 1.0
        if len(pn) < 2:
            continue
        start = g.find(pn)
        while start != -1:
            for i in range(start, start + len(pn)):
                covered[i] = True
            start = g.find(pn, start + 1)
    return sum(covered) / len(g) if g else 0.0


def overlaps(pred: str, target: str) -> bool:
    p, t = norm(pred), norm(target)
    return bool(p and t) and (p in t or t in p)


def score_case(case, findings):
    doc = norm(case["text"])
    preds = [f["text"] for f in findings]
    found, missed, partial = [], [], []
    for text, typ in case["gold"]:
        cov = coverage(text, preds)
        if cov >= 0.99:
            found.append((text, typ))
        elif cov >= 0.6:
            partial.append((text, typ, cov))
        else:
            missed.append((text, typ, cov))
    gold_texts = [g[0] for g in case["gold"]]
    false_pos, trap_hits, not_in_doc = [], [], []
    for f in findings:
        p = f["text"]
        if norm(p) not in doc:
            not_in_doc.append(f)
        elif any(overlaps(p, g) for g in gold_texts) or any(overlaps(p, o) for o in case["optional"]):
            continue
        elif any(overlaps(p, t) for t in case["traps"]):
            trap_hits.append(f)
        else:
            false_pos.append(f)
    return {"found": found, "partial": partial, "missed": missed,
            "false_pos": false_pos, "trap_hits": trap_hits, "not_in_doc": not_in_doc}


def validate_cases(cases):
    for c in cases:
        doc = norm(c["text"])
        for t in [g[0] for g in c["gold"]] + c["optional"] + c["traps"]:
            assert norm(t) in doc, f"[{c['id']}] ไม่พบ '{t}' ในเอกสาร"

# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--suite", choices=["general", "it"], default="general")
    ap.add_argument("--mode", choices=["rules", "single", "split", "profile", "full"], default="single")
    ap.add_argument("--base-url", default=os.environ.get("LITELLM_BASE_URL", "http://localhost:4000/v1"))
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--quiet", action="store_true", help="แสดงเฉพาะสรุป")
    args = ap.parse_args()
    api_key = os.environ.get("LITELLM_API_KEY")
    if not api_key and args.mode != "rules":
        sys.exit("ตั้ง LITELLM_API_KEY ก่อน")

    if args.suite == "it":
        from cases_it import CASES
    else:
        from cases import CASES
        if args.mode != "single":
            sys.exit("suite general รองรับเฉพาะ --mode single")
    validate_cases(CASES)

    client = Client(args.base_url, api_key, args.model)
    by_type = defaultdict(lambda: {"gold": 0, "found": 0, "partial": 0})
    tot = defaultdict(int)
    latencies = []
    run_sets = defaultdict(list)

    for run in range(args.runs):
        for case in CASES:
            t0 = time.time()
            try:
                if args.suite == "general":
                    findings = as_findings(client.ask(GENERAL_PROMPT, doc_block(case["text"]),
                                                      FINDINGS_SCHEMA, "findings"))
                else:
                    findings = run_mode(args.mode, client, case["text"])
            except urllib.error.HTTPError as e:
                print(f"[{case['id']}] HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}")
                tot["errors"] += 1
                continue
            except Exception as e:  # timeout / connection
                print(f"[{case['id']}] ERROR {type(e).__name__}: {e}")
                tot["errors"] += 1
                continue
            elapsed = time.time() - t0
            latencies.append(elapsed)
            r = score_case(case, findings)
            run_sets[case["id"]].append(frozenset(norm(f["text"]) for f in findings))
            tot["gold"] += len(case["gold"])
            for k in ("found", "partial", "missed", "false_pos", "trap_hits", "not_in_doc"):
                tot[k] += len(r[k])
            tot["preds"] += len(findings)
            for text, typ in case["gold"]:
                by_type[typ]["gold"] += 1
            for text, typ in r["found"]:
                by_type[typ]["found"] += 1
            for text, typ, _ in r["partial"]:
                by_type[typ]["partial"] += 1

            if args.quiet:
                continue
            print(f"\n[{case['id']}] run {run + 1}  {elapsed:.1f}s  found {len(r['found'])}/{len(case['gold'])}")
            for text, typ, cov in r["missed"]:
                print(f"   หลุด        {typ:13s} {text}")
            for text, typ, cov in r["partial"]:
                print(f"   ได้บางส่วน   {typ:13s} {text}  ({cov:.0%})")
            for f in r["trap_hits"]:
                print(f"   ติดกับดัก    {f['type']:13s} {f['text']}")
            for f in r["false_pos"]:
                print(f"   จับเกิน      {f['type']:13s} {f['text']}")
            for f in r["not_in_doc"]:
                print(f"   ไม่ตรงเอกสาร {f['type']:13s} {f['text']}")

    print("\n" + "=" * 60)
    print(f"MODEL {args.model}  suite {args.suite}  mode {args.mode}   LLM calls {client.calls}  "
          f"errors {tot['errors']}  JSON พัง {client.parse_fail}  ตัดกลางคัน {client.truncated}")
    if tot["gold"]:
        print(f"recall (จับครบทั้งก้อน)      {tot['found']}/{tot['gold']} = {tot['found'] / tot['gold']:.1%}")
        print(f"recall (นับได้บางส่วนด้วย)   {tot['found'] + tot['partial']}/{tot['gold']} = "
              f"{(tot['found'] + tot['partial']) / tot['gold']:.1%}")
    print(f"จับเกิน {tot['false_pos']}   ติดกับดัก {tot['trap_hits']}   "
          f"ข้อความไม่ตรงเอกสาร {tot['not_in_doc']}   จากที่รายงานทั้งหมด {tot['preds']}")
    if latencies:
        print(f"เวลาต่อเอกสาร เฉลี่ย {sum(latencies) / len(latencies):.1f}s  สูงสุด {max(latencies):.1f}s  "
              f"tokens in/out {client.tokens_in}/{client.tokens_out}")
    if args.runs > 1:
        stable = sum(1 for v in run_sets.values() if len(set(v)) == 1)
        print(f"ผลซ้ำกันทุกรอบ {stable}/{len(run_sets)} เคส")
    print("แยกตามประเภท: " + "  ".join(
        f"{typ} {v['found']}/{v['gold']}" + (f"(+{v['partial']})" if v["partial"] else "")
        for typ, v in sorted(by_type.items())))


if __name__ == "__main__":
    main()
