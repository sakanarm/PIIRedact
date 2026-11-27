"""ตัวสร้างเอกสาร IT สังเคราะห์ รุ่น v0 (แม่แบบเขียนมือ ไม่ใช้ LLM)

แต่ละเอกสาร = หลายส่วนสุ่มต่อกัน (หน้าปก, ทีมงาน, ราคา, ตาราง server, รหัสผ่าน, MoM, อีเมล ...)
ทุกส่วนมีอย่างน้อย 4 แบบ แบบสุดท้ายใช้เฉพาะ test แบบรองสุดท้ายใช้เฉพาะ dev (template-disjoint 3 ทาง)
ชื่อคน/องค์กรของ train / dev / test มาจากกลุ่มชื่อที่ไม่ซ้ำกัน (ดู pools._split)
รอบ 1 (data/synth) dev ใช้แม่แบบและชื่อชุดเดียวกับ train ทำให้ dev F1 = 1.0 เลือก epoch / o_bias ไม่ได้
รอบ 2 (data/synth_v2) แก้แล้ว ข้อความ test เหมือนรอบ 1 ทุกฉบับ (ตรวจด้วย --check-test)
ป้ายที่แก้ในรอบ 2: อัตราค่า MA (เช่น 18%) จาก PCT (ตัวหลอก) เป็น PRICE ให้ตรงกับส่วนลด %

ผลลัพธ์ JSONL หนึ่งบรรทัดต่อเอกสาร:
  {id, text, spans: [[s, e, TYPE, eid]], negs: [[s, e, KIND]], doc_type, lang, generator, split}
  spans = สิ่งที่ต้องปิด, negs = ตัวหลอกที่ห้ามปิด (ใช้วัด trap hit) รวม OTHER_ORG (องค์กรอื่นที่ไม่ใช่ลูกค้า)

ใช้:  .venv/Scripts/python ner/synth/generate.py --out data/synth_v2 --train 10000 --dev 500 --test 1000 \
          --check-test data/synth/test.jsonl
"""
import argparse
from collections import Counter
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pools import (CERTS, CVES, PRODUCTS, REGULATORS, ROLES, STANDARDS, SUBJECTS, Pools)  # noqa: E402

GENERATOR = "template-v0"


# ---------------------------------------------------------------- ตัวเก็บข้อความ + ช่วงป้าย
class E:
    """ค่าที่ต้องปิด"""
    __slots__ = ("text", "type", "eid")

    def __init__(self, text, type_, eid):
        self.text, self.type, self.eid = text, type_, eid


class N:
    """ตัวหลอกที่ห้ามปิด"""
    __slots__ = ("text", "kind")

    def __init__(self, text, kind):
        self.text, self.kind = text, kind


class Doc:
    def __init__(self):
        self.buf, self.spans, self.negs, self.n = [], [], [], 0

    def _put(self, s):
        self.buf.append(s)
        self.n += len(s)

    def add(self, template, ctx):
        """แทน {key} ด้วยค่าใน ctx  ค่าอาจเป็น str, E, N หรือ list ของสิ่งเหล่านี้"""
        for i, part in enumerate(re.split(r"\{(\w+)\}", template)):
            if i % 2 == 0:
                self._put(part)
            else:
                self.put(ctx[part])

    def put(self, v):
        if isinstance(v, (list, tuple)):
            for x in v:
                self.put(x)
        elif isinstance(v, E):
            self.spans.append([self.n, self.n + len(v.text), v.type, v.eid])
            self._put(v.text)
        elif isinstance(v, N):
            self.negs.append([self.n, self.n + len(v.text), v.kind])
            self._put(v.text)
        else:
            self._put(str(v))

    def line(self, template="", ctx=None):
        self.add(template, ctx or {})
        self._put("\n")

    def text(self):
        return "".join(self.buf)


# ---------------------------------------------------------------- สร้างตัวละครของเอกสาร
def money(v):
    return f"{v:,}"


class World:
    """ค่าทั้งหมดของเอกสารหนึ่งฉบับ + ตัวช่วยเลือกแม่แบบแบบแยก split"""

    def __init__(self, pools, rng, split, other_orgs):
        self.p, self.r, self.split = pools, rng, split
        r = rng
        self.cust = pools.org()
        self.prov = pools.provider()
        self.others = other_orgs  # องค์กรจากเอกสารอื่น ปรากฏที่นี่ในบทบาทอื่น (role swap)
        self.cp = [pools.person(self.cust["domain"]) for _ in range(r.randint(2, 4))]
        self.pp = [pools.person(self.prov["domain"]) for _ in range(r.randint(1, 3))]
        self.proj = pools.project()
        self.lang = r.choices(["th", "mix", "en"], weights=[3, 5, 2])[0]
        self.net = f"10.{r.randint(0, 254)}.{r.randint(0, 254)}"
        self.hosts, self.accts = [], []

    # เลือกแบบ (template-disjoint 3 ทาง): แบบสุดท้ายใช้เฉพาะ test, แบบรองสุดท้ายใช้เฉพาะ dev, ที่เหลือ train
    # แบบ dev ถูกแทรกเพิ่มภายหลัง (ก่อนแบบสุดท้าย) จึงทำให้ train และ test ได้แม่แบบชุดเดิมของรอบ 1
    def pick(self, options):
        assert len(options) >= 4, options
        if self.split == "test":
            options = options[-1:]
        elif self.split == "dev":
            options = options[-2:-1]
        else:
            options = options[:-2]
        return self.r.choice(options)

    # ----- รูปต่าง ๆ ของชื่อ (ทุกรูปมี eid เดียวกัน)
    def cust_name(self, form=None):
        c = self.cust
        forms = {"th": c["th"], "en": c["en"], "abbr": c["abbr"]}
        if c["th_abbr"]:
            forms["th_abbr"] = c["th_abbr"]
        if form is None:
            form = self.r.choice(list(forms))
        return E(forms.get(form, c["th"]), "CUSTOMER_ORG", "cust")

    def prov_name(self, form=None):
        c = self.prov
        forms = {"th": c["th"], "en": c["en"], "abbr": c["abbr"]}
        if form is None:
            form = self.r.choice(list(forms))
        return E(forms[form], "PROVIDER_ORG", "prov")

    def person(self, who, idx, form=None):
        p = (self.cp if who == "c" else self.pp)[idx]
        eid = f"{who}p{idx}"
        r = self.r
        if form is None:
            form = r.choice(["th", "th", "en", "ens", "first", "nick"])
        if form == "th":
            title = p["title"] if r.random() < 0.6 else r.choice(["คุณ", ""])
        elif form in ("first", "nick"):
            title = r.choice(["คุณ", "คุณ", ""])
        elif form == "en":
            title = r.choice(["", "Khun ", "Ms. " if p["female"] else "Mr. "])
        else:
            title = ""
        return [title, E(p[form], "PERSON", eid)]

    def email(self, who, idx):
        p = (self.cp if who == "c" else self.pp)[idx]
        return E(p["email"], "EMAIL", f"{who}p{idx}")

    def phone(self, who, idx):
        p = (self.cp if who == "c" else self.pp)[idx]
        return E(p["phone"], "PHONE", f"{who}p{idx}")

    def project(self, form=None):
        form = form or self.r.choice(["name", "name", "code"])
        return E(self.proj[form], "PROJECT", "proj")

    def neg(self, pool, kind):
        return N(self.r.choice(pool), kind)

    def other_org(self):
        if not self.others:
            return N(self.r.choice(REGULATORS), "REGULATOR")
        o = self.r.choice(self.others)
        return N(self.r.choice([o["th"], o["en"]]), "OTHER_ORG")

    def host(self, i):
        h = self.p.host(self.cust["abbr"], self.cust["domain"], i)
        self.hosts.append(h)
        return E(h, "HOST", f"h{i}")

    def ip(self, i):
        return E(self.p.ip(self.net if self.r.random() < 0.7 else None), "IP", f"ip{i}")

    def account(self, i):
        a = self.p.account(self.proj["code"])
        self.accts.append(a)
        return E(a, "ACCOUNT", f"acct{i}")


# ---------------------------------------------------------------- ส่วนของเอกสาร
def sec_cover(d, w):
    r = w.r
    did = w.p.doc_id(w.prov["abbr"], w.cust["abbr"])
    ctx = {"proj": w.project("name"), "code": w.project("code"), "cust": w.cust_name("th"),
           "cust_en": w.cust_name("en"), "abbr": w.cust_name("abbr"), "prov": w.prov_name("th"),
           "prov_en": w.prov_name("en"), "doc": E(did, "DOC_ID", "doc"), "date": w.p.date(),
           "ver": f"{r.randint(0, 3)}.{r.randint(0, 9)}"}
    if w.lang == "en":
        d.line(w.pick(["Technical Proposal: {proj} (Project \"{code}\")",
                       "Request for Proposal Response - {proj}",
                       "{proj} - Solution Proposal for {cust_en}",
                       "Proposal for {proj} Phase {ver}"]), ctx)
        d.line("Submitted to: {cust_en} (\"{abbr}\")", ctx)
        d.line("Prepared by: {prov_en}", ctx)
        d.line(w.pick(["Proposal No. {doc}  Version {ver}  Date {date}", "Ref: {doc} | Rev {ver} | {date}",
                       "No. {doc} / v{ver} / dated {date}", "Document ID: {doc}, issued {date}"]), ctx)
    else:
        d.line(w.pick(["ข้อเสนอโครงการ (Technical Proposal)", "เอกสารเสนอราคาและขอบเขตงาน",
                       "ข้อกำหนดขอบเขตของงาน (Terms of Reference)", "รายละเอียดข้อเสนอทางเทคนิคและราคา",
                       "เอกสารประกอบการนำเสนอโครงการ"]), ctx)
        d.line(w.pick(["โครงการ{proj} (Project \"{code}\")", "โครงการพัฒนาระบบ {proj} ระยะที่ {ver}",
                       "Project: {proj} (รหัสโครงการ {code})", "ชื่อโครงการ: {proj} หรือโครงการ {code}"]), ctx)
        d.line(w.pick(["เสนอต่อ: {cust} ({cust_en} หรือ \"{abbr}\")", "เรียน {cust}",
                       "ถึง {abbr} ({cust})", "หน่วยงานผู้ว่าจ้าง: {cust} ({abbr})"]), ctx)
        d.line(w.pick(["จัดทำโดย: {prov} ({prov_en})", "ผู้เสนอ: {prov}", "นำเสนอโดย {prov_en} ({prov})",
                       "บริษัทผู้รับจ้าง: {prov_en}"]), ctx)
        d.line(w.pick(["เลขที่เอกสาร {doc}  ฉบับ {ver}  วันที่ {date}", "อ้างอิง: {doc} ลงวันที่ {date}",
                       "หมายเลขเอกสาร: {doc} (Rev. {ver}) {date}", "Doc No. {doc} Version {ver} ({date})"]), ctx)
    d.line()


def sec_summary(d, w):
    r = w.r
    ctx = {"cust": w.cust_name(), "prod1": w.neg(PRODUCTS, "PRODUCT"), "prod2": w.neg(PRODUCTS, "PRODUCT"),
           "prod3": w.neg(PRODUCTS, "PRODUCT"), "std": w.neg(STANDARDS, "STANDARD"),
           "reg": w.neg(REGULATORS, "REGULATOR"), "prov": w.prov_name("abbr"), "proj": w.project(),
           "date": w.p.date(), "sla": N(f"{r.choice(['99.5', '99.9', '99.95'])}%", "PCT"),
           "yrs": r.randint(3, 15), "other": w.other_org()}
    if w.lang == "en":
        d.line("1. Executive Summary")
        d.line(w.pick([
            "{cust} plans to migrate its legacy workloads from {prod1} to {prod2}. {prov} proposes a phased "
            "approach aligned with {std} and the guidelines of {reg}, targeting {sla} availability.",
            "Following the kick-off on {date}, {cust} asked {prov} to deliver {proj} on {prod2} with {prod3} "
            "as the integration layer. The design follows {std}.",
            "To support {proj}, {prov} will deploy {prod2} for {cust} and connect it to {other} through {prod1}. "
            "Target availability is {sla} under {std}.",
            "{prov} has {yrs} years of delivery experience, including integration work with {other}. For "
            "{proj} we recommend {prod1} together with {prod3}, compliant with {std}."]), ctx)
    else:
        d.line(w.pick(["1. บทสรุปผู้บริหาร", "1. Executive Summary", "1. ภาพรวมโครงการ (Overview)", "1. ความเป็นมาของโครงการ"]))
        d.line(w.pick([
            "จากการประชุมร่วมกับทีม IT ของ {cust} เมื่อวันที่ {date} ทางลูกค้าต้องการย้ายระบบเดิมซึ่งทำงานบน "
            "{prod1} ไปยัง {prod2} โดยใช้ {prod3} เป็นส่วนเชื่อมต่อ {prov} จึงขอเสนอแนวทางตามมาตรฐาน {std} "
            "และแนวปฏิบัติของ{reg}",
            "{cust} มีความประสงค์จะจัดทำโครงการ {proj} เพื่อรองรับการให้บริการตลอด 24 ชั่วโมง ด้วยระดับบริการ {sla} "
            "ระบบใหม่จะพัฒนาบน {prod2} และเชื่อมต่อข้อมูลกับ{other} ผ่าน {prod3}",
            "{prov} มีประสบการณ์ {yrs} ปี ในการวางระบบ {prod1} และ {prod2} ให้กับองค์กรขนาดใหญ่ "
            "ทั้งนี้โครงการ {proj} ของ {cust} จะปฏิบัติตาม {std} อย่างเคร่งครัด",
            "{prov} ได้รับมอบหมายจาก {cust} ให้ศึกษาความเป็นไปได้ของโครงการ {proj} โดยประเมินการใช้ {prod1} "
            "ร่วมกับ {prod2} ภายใต้กรอบ {std}",
            "ปัจจุบัน{cust}ใช้งาน {prod1} มาเป็นเวลา {yrs} ปี และพบช่องโหว่ เช่น {cve} จึงต้องการปรับปรุงระบบ "
            "ให้สอดคล้องกับ {std} และประกาศของ{reg}"]), {**ctx, "cve": N(r.choice(CVES), "CVE")})
    d.line()


def sec_team(d, w):
    r = w.r
    rows = []
    for i, p in enumerate(w.pp):
        rows.append(("p", i, r.choice(["Project Manager", "Solution Architect", "Tech Lead", "System Engineer",
                                       "Business Analyst", "ผู้จัดการโครงการ"])))
    d.line(w.pick(["2. ทีมงานที่เสนอ (Proposed Team)", "2. Project Team", "2. โครงสร้างทีมงานโครงการ", "2. รายชื่อบุคลากรหลัก"]))
    style = r.choice(["list", "table", "prose"])
    if style == "table":
        d.line(w.pick(["ตำแหน่ง | ชื่อ-นามสกุล | เลขประจำตัว | โทร | อีเมล", "Role\tName\tID\tPhone\tEmail",
                       "Position | Full name | Staff ID | Tel. | Mail", "| Role | Name | Emp. ID | Mobile | E-mail |"]))
    for who, i, role in rows:
        p = w.pp[i]
        ctx = {"role": role, "name": w.person(who, i, r.choice(["th", "en"])), "ens": w.person(who, i, "ens"),
               "id": E(p["empid"], "PERSON_ID", f"{who}p{i}"), "tel": w.phone(who, i), "mail": w.email(who, i),
               "cert": N(r.choice(CERTS), "CERT"), "nick": w.person(who, i, "nick"), "yrs": r.randint(3, 20)}
        if style == "table":
            sep = r.choice([" | ", "\t"])
            d.line(sep.join(["{role}", "{name}", "{id}", "{tel}", "{mail}"]), ctx)
        elif style == "list":
            d.line(w.pick(["{role}: {name} ({ens}) รหัสพนักงาน {id} โทร {tel} {mail}",
                           "- {role}: {name}, {cert}, ติดต่อ {tel} / {mail}",
                           "* {name} ตำแหน่ง {role} (Staff ID: {id}) e-mail {mail} tel. {tel}",
                           "{role} - {name} (ชื่อเล่น {nick}) Emp No. {id} Mobile {tel}"]), ctx)
        else:
            d.line(w.pick(["{name} ดำรงตำแหน่ง {role} มีประสบการณ์ {yrs} ปี และได้รับ {cert} ติดต่อได้ที่ {mail}",
                           "{role}: {name} has {yrs} years of experience and holds {cert}. Reach at {tel}.",
                           "{role} คือ {nick} ({ens}) ถือ {cert} มีประสบการณ์ {yrs} ปี อีเมล {mail}",
                           "ผู้รับผิดชอบหลักคือ {nick} ({name}) ตำแหน่ง {role} โทร {tel}"]), ctx)
    d.line()


def sec_price(d, w):
    r = w.r
    items = r.sample(["ค่าลิขสิทธิ์ซอฟต์แวร์", "ค่าพัฒนาระบบ", "ค่าติดตั้งและตั้งค่า", "ค่าฝึกอบรม",
                      "ค่าบำรุงรักษารายปี (MA)", "License subscription", "Implementation service",
                      "Data migration", "Hardware"], r.randint(2, 5))
    vals = [w.p.price() for _ in items]
    total = sum(vals)
    disc = r.choice([0, 0, 5, 8, 10, 12, 15])
    net = int(total * (100 - disc) / 100) // 1000 * 1000
    d.line(w.pick(["3. ราคา (Commercial)", "3. ใบเสนอราคา", "3. Pricing Summary", "3. รายละเอียดค่าใช้จ่าย (Cost Breakdown)",
                   "3. งบประมาณโครงการ"]))
    unit = r.choice(["บาท", "THB", "บาท"])
    fmt = w.pick(["{item} | {v} {unit}", "{item}\t{v}", "- {item}: {v} {unit}", "{item} = {v} {unit}",
                  "{item} ........ {v} {unit}"])
    for k, (it, v) in enumerate(zip(items, vals)):
        d.line(fmt, {"item": it, "v": E(money(v), "PRICE", f"price{k}"), "unit": unit})
    ctx = {"total": E(money(total), "PRICE", "total"), "net": E(money(net), "PRICE", "net"),
           "disc": E(f"{disc}%", "PRICE", "disc"), "unit": unit, "cust": w.cust_name("abbr"),
           "baht": E(w.p.baht_text(net), "PRICE", "net"), "vat": N("7%", "PCT"),
           "days": r.choice([30, 60, 90]), "ma": E(f"{r.choice([15, 18, 20])}%", "PRICE", "ma")}
    # อัตราค่า MA เป็นเงื่อนไขราคาของดีลนี้เหมือนส่วนลด จึงต้องปิด (รอบ 1 ติดป้าย PCT ผิด ขัดกับ disc)
    # % ที่เป็นค่ากลางทั่วไป (VAT 7%, SLA 99.9%) ยังเป็นตัวหลอก PCT
    if disc:
        d.line(w.pick(["มูลค่ารวม {total} {unit} (ไม่รวม VAT) ส่วนลดพิเศษสำหรับ {cust} {disc} คงเหลือ {net} {unit} ({baht})",
                       "Total {total} {unit}, special discount {disc} for {cust}, net {net} {unit} excl. VAT {vat}",
                       "ราคาก่อนส่วนลด {total} {unit} ลด {disc} ให้ {cust} ราคาสุทธิ {net} {unit} (ไม่รวม VAT {vat})",
                       "รวมเป็นเงิน {total} {unit} หักส่วนลด {disc} เหลือ {net} {unit} ยืนราคา {days} วัน"]), ctx)
    else:
        d.line(w.pick(["มูลค่าโครงการรวม {total} {unit} ({baht}) ยังไม่รวมภาษีมูลค่าเพิ่ม {vat}",
                       "Grand total: {total} {unit} (excluding VAT {vat}), valid for {days} days",
                       "Total project cost {total} {unit} ({baht}), quotation valid for {days} days",
                       "รวมทั้งสิ้น {total} {unit} ค่าบำรุงรักษาปีถัดไปคิด {ma} ของราคาซอฟต์แวร์"]), ctx)
    d.line()


def sec_servers(d, w):
    r = w.r
    n = r.randint(2, 6)
    d.line(w.pick(["4. รายการเครื่องแม่ข่าย (Server Inventory)", "Server List", "4. Infrastructure Design",
                   "ภาคผนวก ก รายการเครื่องเซิร์ฟเวอร์", "ตารางเครื่องที่ใช้ในโครงการ"]))
    sep = w.pick([" | ", "\t", " , ", " ; ", "  "])
    d.line(sep.join(["Hostname", "IP Address", "OS", "Role", "Env"]))
    for i in range(1, n + 1):
        ctx = {"h": w.host(i), "ip": w.ip(i), "os": w.neg(["Ubuntu 22.04", "Windows Server 2022", "RHEL 9",
                                                             "Oracle Linux 8", "Rocky Linux 9"], "PRODUCT"),
               "role": r.choice(["App", "Web", "DB", "API Gateway", "Batch", "Jump host"]),
               "env": r.choice(["PRD", "UAT", "SIT", "DR"])}
        d.line(sep.join(["{h}", "{ip}", "{os}", "{role}", "{env}"]), ctx)
    ctx = {"cidr": E(f"{w.net}.0/24", "IP", "net"), "port": N(str(r.choice([443, 8443, 5432, 1521, 22])), "PORT"),
           "fw": w.neg(["FortiGate", "Palo Alto NGFW", "Cisco ASA", "F5 BIG-IP"], "PRODUCT"),
           "url": E(w.p.url(w.cust["domain"]), "HOST", "url"), "vpn": E(f"vpn.{w.cust['domain']}", "HOST", "vpn")}
    d.line(w.pick(["Subnet {cidr} เปิด port {port} ผ่าน {fw}", "Network: {cidr}; allow TCP {port} on {fw}",
                   "อนุญาตให้ผู้รับจ้างเข้าวง {cidr} ผ่าน {vpn} ที่ port {port}",
                   "ผู้รับจ้างเข้าถึงผ่าน {vpn} และเรียก API ที่ {url}"]), ctx)
    d.line()


def sec_creds(d, w):
    r = w.r
    acct = w.account(1)
    pw = w.p.password()
    ip = w.p.ip(w.net)
    host = w.hosts[0] if w.hosts else w.p.host(w.cust["abbr"], w.cust["domain"], 1)
    conn = w.p.conn(acct.text, pw, ip, host)
    ctx = {"acct": acct, "pw": E(pw, "SECRET", "pw1"), "key": E(w.p.api_key(), "SECRET", "key1"),
           "conn": E(conn, "SECRET", "conn1"), "acct2": w.account(2), "pw2": E(w.p.password(), "SECRET", "pw2"),
           "host": E(host, "HOST", "h1") if w.hosts else E(host, "HOST", "hc"),
           "name": w.person("p", 0, r.choice(["first", "nick"])), "date": w.p.date()}
    d.line(w.pick(["5. ข้อมูลการเข้าถึงระบบทดสอบ", "Access Details (UAT)", "ข้อมูลสำหรับทีมพัฒนา",
                   "ข้อมูลบัญชีผู้ใช้ (Account Information)", "Appendix B - Credentials"]))
    d.line(w.pick(["Username: {acct}  Password: {pw}", "user = {acct}\npassword = {pw}",
                   "บัญชีทดสอบ {acct} รหัสผ่าน {pw} (เปลี่ยนก่อนวันที่ {date})",
                   "Account: {acct} / Pass: {pw}", "login {acct} / {pw} เข้าที่ {host}"]), ctx)
    d.line(w.pick(["Connection string: {conn}", "DB_URL={conn}", "สตริงเชื่อมต่อ: {conn}", "ต่อฐานข้อมูลด้วย {conn}"]), ctx)
    if r.random() < 0.6:
        d.line(w.pick(["API key: {key}", "Authorization: Bearer {key}", "export API_TOKEN={key}",
                       "token สำหรับเรียก API คือ {key}", "ส่ง key {key} ให้{name}แล้วทาง LINE"]), ctx)
    if r.random() < 0.5:
        d.line(w.pick(["บัญชีสำรอง {acct2} / {pw2}", "Service account: {acct2} (pwd: {pw2})",
                       "บัญชี admin สำรอง: {acct2} รหัส {pw2}", "admin user {acct2} password {pw2}"]), ctx)
    d.line()


def sec_mom(d, w):
    r = w.r
    ctx = {"date": w.p.date(), "proj": w.project(), "cust": w.cust_name(), "prov": w.prov_name()}
    d.line(w.pick(["บันทึกการประชุม (Minutes of Meeting)", "MoM - {proj} Weekly Status",
                   "Meeting Minutes: {proj}", "สรุปการประชุมติดตามงาน {proj}"]), ctx)
    d.line(w.pick(["วันที่ {date} ณ ห้องประชุม 12A", "Date: {date} (Microsoft Teams)", "ประชุม {date} ที่สำนักงานลูกค้า",
                   "ประชุมเมื่อ {date} ผ่าน Zoom"]), ctx)
    att = [w.person("c", i, r.choice(["th", "first", "nick", "en"])) for i in range(len(w.cp))]
    att += [w.person("p", i, r.choice(["th", "first", "en"])) for i in range(len(w.pp))]
    d.line("ผู้เข้าร่วม: ")
    for a in att:
        d.line("- {a}", {"a": a})
    d.line(w.pick(["ประเด็นที่หารือ", "Action Items", "Discussion Points", "สรุปมติที่ประชุม"]))
    for k in range(r.randint(2, 4)):
        who, i = r.choice([("c", r.randrange(len(w.cp))), ("p", r.randrange(len(w.pp)))])
        c2 = {"n": w.person(who, i, r.choice(["first", "nick", "en"])), "date": w.p.date(),
              "prod": w.neg(PRODUCTS, "PRODUCT"), "acct": w.account(10 + k), "cust": w.cust_name(),
              "other": w.other_org(), "std": w.neg(STANDARDS, "STANDARD")}
        d.line(w.pick(["{k}. {n} จะส่ง network diagram ภายใน {date}",
                       "{k}. {n} ขอให้เปิด account {acct} บน {prod} ก่อนเริ่ม SIT",
                       "{k}. {cust} ยืนยันให้ใช้ {prod} ตามที่ {n} เสนอ",
                       "{k}. {n} will check the interface spec with {other} by {date}",
                       "{k}. {n} แจ้งว่าจะทดสอบ {prod} ร่วมกับ {other} ภายใน {date}",
                       "{k}. ที่ประชุมให้ {n} ประเมินช่องว่างเทียบกับ {std}"]), {**c2, "k": k + 1})
    d.line()


def sec_email(d, w):
    r = w.r
    ci, pi = r.randrange(len(w.cp)), r.randrange(len(w.pp))
    ctx = {"from": w.person("p", pi, r.choice(["en", "th"])), "fmail": w.email("p", pi),
           "to": w.person("c", ci, r.choice(["en", "th"])), "tmail": w.email("c", ci),
           "cc": w.email("c", (ci + 1) % len(w.cp)), "subj": r.choice(SUBJECTS), "proj": w.project(),
           "greet": w.person("c", ci, r.choice(["first", "nick"])), "date": w.p.date(),
           "sig": w.person("p", pi, "th"), "tel": w.phone("p", pi), "prov": w.prov_name(),
           "doc": E(w.p.doc_id(w.prov["abbr"], w.cust["abbr"]), "DOC_ID", "doc2")}
    d.line(w.pick(["From: {from} <{fmail}>\nTo: {to} <{tmail}>\nCc: {cc}\nSubject: [{proj}] {subj}",
                   "จาก: {fmail}\nถึง: {tmail}\nสำเนา: {cc}\nเรื่อง: {subj} - {proj}",
                   "Sender: {fmail}\nRecipient: {to} <{tmail}>\nCC: {cc}\nTitle: {subj} ({proj})",
                   "-----Original Message-----\nFrom: {fmail}\nSent: {date}\nTo: {tmail}\nSubject: RE: {subj}"]), ctx)
    d.line()
    d.line(w.pick(["เรียน {greet}", "Dear {greet},", "สวัสดีครับ{greet}", "ถึง {greet}", "Hi {greet}"]), ctx)
    d.line(w.pick(["ตามที่คุยกันเมื่อ {date} ผมแนบเอกสาร {doc} มาให้พิจารณาครับ",
                   "Please find attached {doc} for your review. Let me know if you need any changes.",
                   "As discussed on {date}, the updated document {doc} is attached for your approval.",
                   "รบกวนตรวจสอบรายละเอียดใน {doc} และยืนยันกลับภายในสัปดาห์นี้นะคะ"]), ctx)
    d.line()
    d.line(w.pick(["ขอบคุณครับ\n{sig}\n{prov}\nMobile: {tel}", "Best regards,\n{from}\n{prov} | {tel}",
                   "Regards,\n{sig}\n{prov}\nTel. {tel}", "ด้วยความนับถือ\n{sig} โทร {tel}"]), ctx)
    d.line()


def sec_company(d, w):
    r = w.r
    gov = w.cust["gov"]
    ctx = {"cust": w.cust_name("th"), "addr": E(w.p.address(), "ADDRESS", "cust_addr"),
           "tax": E(w.p.tax_id(gov), "TAX_ID", "cust_tax"), "tel": E(w.cust["phone"], "PHONE", "cust_tel"),
           "web": E(w.cust["web"], "HOST", "cust_web"), "prov": w.prov_name("th"),
           "paddr": E(w.p.address(), "ADDRESS", "prov_addr"), "ptax": E(w.p.tax_id(), "TAX_ID", "prov_tax")}
    d.line(w.pick(["ข้อมูลผู้ว่าจ้าง", "Customer Information", "Client Details", "รายละเอียดคู่สัญญา"]))
    d.line(w.pick(["{cust}\nที่อยู่ {addr}\nเลขประจำตัวผู้เสียภาษี {tax}\nโทร {tel}  {web}",
                   "ชื่อ: {cust} | Tax ID: {tax} | Address: {addr} | Tel. {tel}",
                   "Customer: {cust}, located at {addr}, tax registration no. {tax}, phone {tel}",
                   "ผู้ว่าจ้าง {cust} ตั้งอยู่เลขที่ {addr} เลขผู้เสียภาษีอากร {tax}"]), ctx)
    if r.random() < 0.4:
        c = w.cp[0]
        d.line(w.pick(["ผู้มีอำนาจลงนาม {n} เลขประจำตัวประชาชน {nid}", "Authorized signatory: {n} (ID card {nid})",
                       "ผู้ลงนามแทน {n} (เลขบัตรประชาชน {nid})", "ลงนามโดย {n} บัตรประชาชนเลขที่ {nid}"]),
               {"n": w.person("c", 0, "th"), "nid": E(c["nid"], "PERSON_ID", "cp0")})
    if r.random() < 0.5:
        d.line(w.pick(["ผู้รับจ้าง {prov} ที่อยู่ {paddr} เลขผู้เสียภาษี {ptax}",
                       "Vendor: {prov}, {paddr}, Tax ID {ptax}",
                       "ผู้รับจ้าง: {prov} เลขผู้เสียภาษี {ptax} ที่ตั้ง {paddr}",
                       "และ {prov} สำนักงานใหญ่ {paddr} (เลขประจำตัวผู้เสียภาษี {ptax})"]), ctx)
    d.line()


def sec_rights(d, w):
    r = w.r
    d.line(w.pick(["ตารางสิทธิ์ผู้ใช้งาน (User Access Matrix)", "User Rights", "Access Control List", "สิทธิ์การเข้าถึงระบบ"]))
    sep = w.pick([" | ", "\t", " , ", " ; "])
    d.line(sep.join(["Name", "Username", "Role", "System"]))
    for i in range(len(w.cp)):
        ctx = {"n": w.person("c", i, r.choice(["th", "en"])), "u": w.account(20 + i),
               "role": r.choice(["Admin", "Maker", "Checker", "Viewer", "Approver"]),
               "sys": w.neg(PRODUCTS, "PRODUCT")}
        d.line(sep.join(["{n}", "{u}", "{role}", "{sys}"]), ctx)
    d.line()


def sec_refs(d, w):
    """ผลงานที่ผ่านมา / ระบบภายนอก: องค์กรอื่นเป็นตัวหลอก (role swap)"""
    r = w.r
    d.line(w.pick(["ผลงานที่ผ่านมา", "Reference Projects", "ประสบการณ์ที่เกี่ยวข้อง", "ระบบภายนอกที่ต้องเชื่อมต่อ"]))
    for _ in range(r.randint(1, 3)):
        ctx = {"o": w.other_org(), "prod": w.neg(PRODUCTS, "PRODUCT"), "reg": w.neg(REGULATORS, "REGULATOR"),
               "y": r.choice(["2565", "2566", "2567", "2568"])}
        d.line(w.pick(["- ระบบ {prod} ให้กับ {o} (ปี {y})", "- {o}: {prod} implementation, {y}",
                       "- {o} ใช้ {prod} ตั้งแต่ปี {y}", "- เชื่อมต่อข้อมูลกับ {o} และส่งรายงานให้{reg}"]), ctx)
    d.line()


SECTIONS = {
    "proposal": [sec_cover, sec_summary, sec_team, sec_price, sec_refs, sec_company],
    "tor": [sec_cover, sec_summary, sec_servers, sec_company, sec_price],
    "mom": [sec_mom, sec_creds],
    "spec": [sec_cover, sec_servers, sec_creds, sec_rights],
    "email": [sec_email, sec_price],
    "handover": [sec_servers, sec_creds, sec_rights, sec_email],
}


def make_doc(pools, rng, split, other_orgs, i):
    w = World(pools, rng, split, other_orgs)
    doc_type = rng.choice(list(SECTIONS))
    secs = list(SECTIONS[doc_type])
    # สุ่มตัดหรือเพิ่มบางส่วน เพื่อให้โครงสร้างไม่ตายตัว
    if len(secs) > 2 and rng.random() < 0.4:
        secs.pop(rng.randrange(1, len(secs)))
    if rng.random() < 0.3:
        secs.append(rng.choice([sec_email, sec_refs, sec_creds, sec_team]))
    d = Doc()
    for s in secs:
        s(d, w)
    text = d.text().rstrip() + "\n"
    spans = [s for s in d.spans if s[1] <= len(text)]
    negs = [s for s in d.negs if s[1] <= len(text)]
    # ช่วงว่างหรือขึ้นต้น/ลงท้ายด้วยช่องว่างถือเป็นบั๊กของแม่แบบ
    for s, e, *_ in spans:
        assert e > s and text[s:e] == text[s:e].strip(), (text[s:e], doc_type)
    return {"id": f"{split}-{i:05d}", "text": text, "spans": spans, "negs": negs, "doc_type": doc_type,
            "lang": w.lang, "generator": GENERATOR, "split": split}, w.cust


def generate(split, n, seed):
    rng = random.Random(seed)
    pools = Pools(split, rng)
    seen_orgs, out = [], []
    for i in range(n):
        doc, cust = make_doc(pools, rng, split, seen_orgs[-50:], i)
        seen_orgs.append(cust)
        out.append(doc)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--train", type=int, default=10000)
    ap.add_argument("--dev", type=int, default=500)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--check-test", help="test.jsonl ของรอบก่อน: ยืนยันว่า test ใหม่เหมือนเดิมทุกไบต์")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, (split, n) in enumerate([("train", a.train), ("dev", a.dev), ("test", a.test)]):
        docs = generate(split, n, a.seed + k)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for doc in docs:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
        print(f"{split}: {len(docs)} docs -> {out / f'{split}.jsonl'}")
    if a.check_test:
        sys.exit(check_test(out / "test.jsonl", Path(a.check_test)))


def check_test(new_path, old_path):
    """test ใหม่ต้องมีข้อความเหมือนรอบก่อนทุกฉบับ ป้ายต่างได้เฉพาะที่ตั้งใจแก้ (รายงานจำนวน) คืน exit code"""
    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    new, old = load(new_path), load(old_path)
    if len(new) != len(old) or any(a["id"] != b["id"] or a["text"] != b["text"] for a, b in zip(new, old)):
        print("คำเตือน: ข้อความใน test ต่างจากรอบก่อน")
        return 1
    if new_path.read_bytes() == old_path.read_bytes():
        print("test เหมือนรอบก่อนทุกไบต์")
        return 0
    moved = Counter()
    for a, b in zip(new, old):
        sa, sb = {tuple(x[:3]) for x in a["spans"]}, {tuple(x[:3]) for x in b["spans"]}
        na, nb = {tuple(x) for x in a["negs"]}, {tuple(x) for x in b["negs"]}
        for x in sa - sb:
            moved[f"+span {x[2]}"] += 1
        for x in sb - sa:
            moved[f"-span {x[2]}"] += 1
        for x in na - nb:
            moved[f"+neg {x[2]}"] += 1
        for x in nb - na:
            moved[f"-neg {x[2]}"] += 1
    print("ข้อความ test เหมือนรอบก่อนทุกฉบับ ป้ายที่เปลี่ยน:", dict(moved))
    return 0


if __name__ == "__main__":
    main()
