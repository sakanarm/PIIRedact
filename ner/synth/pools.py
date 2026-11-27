"""แหล่งค่าสมมติสำหรับเติมแม่แบบ ทุกค่าสุ่มขึ้นเอง ไม่มาจากเอกสารจริง

แบ่งชุดชื่อเป็น train / dev / test (70/10/20 แบบคงที่ตาม hash) ให้ dev และ test มีชื่อที่ model ไม่เคยเห็น
ส่วนของ test เหมือนรอบ 1 ทุกตัว (hash % 10 < 2) ส่วน dev แบ่งออกมาจากส่วนที่เคยเป็น train
รากชื่อองค์กร / ชื่อบริษัทอังกฤษ / ชื่อรหัสโครงการมีน้อย จึงเติมรายการเฉพาะ dev (DEV_EXTRA) ให้พอสุ่ม
"""
import hashlib
import random
import string

from pythainlp.corpus import provinces, thai_family_names, thai_female_names, thai_male_names
from pythainlp.transliterate import romanize
from pythainlp.util import bahttext


def _part_of(x):
    """test = hash % 10 ใน {0, 1} (20%), dev = 2 (10%), train = ที่เหลือ (คงที่ทุกครั้งที่รัน)"""
    h = int(hashlib.md5(x.encode()).hexdigest(), 16) % 10
    return "test" if h < 2 else "dev" if h == 2 else "train"


def _split(items, part):
    return sorted(x for x in items if _part_of(x) == part)


def _first_cons(word):
    """พยัญชนะตัวแรก ข้ามสระหน้า เ แ โ ใ ไ"""
    for c in word:
        if "ก" <= c <= "ฮ":
            return c
    return word[0]


def _clean(names):
    return [n for n in names if 2 <= len(n) <= 14 and all("฀" <= c <= "๿" for c in n)]


FEMALE = _clean(thai_female_names())
MALE = _clean(thai_male_names())
FAMILY = _clean(thai_family_names())
PROVINCES = sorted(provinces())

NICKNAMES = ["แอน", "บอย", "ต้น", "เบียร์", "นุ่น", "ปู", "เอ", "บี", "กอล์ฟ", "ฝน", "มิ้นท์", "ตั้ม",
             "ป๊อป", "แนน", "เจ", "โอ๊ต", "หนิง", "แบงค์", "พลอย", "เก่ง", "ฟ้า", "นัท", "อ้อม", "ตูน"]

ORG_ROOTS = ["สยาม", "ไทย", "รุ่งเรือง", "ศรี", "กรุง", "พัฒนา", "มั่นคง", "ทรัพย์", "เจริญ", "อุดม", "ธนา",
             "บูรพา", "ทักษิณ", "ล้านนา", "อีสาน", "สุวรรณ", "พิทักษ์", "รัตน", "ประชา", "สากล", "นคร",
             "มหา", "เกษตร", "อมร", "วัฒนา", "ชัย", "ทอง", "เพชร", "ภูมิ", "ปัญญา", "นิรันดร์", "อารีย์",
             "ศิลา", "ชลา", "วารี", "เมธา", "ก้าวหน้า", "สหกิจ", "ประเสริฐ", "บุญ", "สินธุ์", "ธารา"]

EN_TECH_ROOTS = ["Northstar", "Bluepeak", "Corelink", "Datavine", "Nexora", "Brightwave", "Silverline",
                 "Quantix", "Arcwell", "Stratus", "Ironleaf", "Omnigate", "Clearpath", "Tidal", "Vertexa",
                 "Lumina", "Skyforge", "Pinecrest", "Redwood", "Novacore", "Helix", "Orbitra", "Zenlogic"]

SECTORS = {
    "bank": ("ธนาคาร{r}", "{e} Bank", "B", ".co.th"),
    "insurance": ("{r}ประกันภัย", "{e} Insurance", "I", ".co.th"),
    "life": ("{r}ประกันชีวิต", "{e} Life Assurance", "L", ".co.th"),
    "public_co": ("บริษัท {r} จำกัด (มหาชน)", "{e} Public Company Limited", "", ".co.th"),
    "hospital": ("โรงพยาบาล{r}", "{e} Hospital", "H", ".or.th"),
    "state": ("การประปา{r}", "{e} Waterworks Authority", "WA", ".or.th"),
    "dept": ("กรม{r}", "Department of {e}", "D", ".go.th"),
    "office": ("สำนักงาน{r}", "{e} Office", "O", ".go.th"),
    "university": ("มหาวิทยาลัย{r}", "{e} University", "U", ".ac.th"),
    "retail": ("บริษัท {r} รีเทล จำกัด", "{e} Retail Co., Ltd.", "R", ".co.th"),
}

PROVIDER_FORMS = [("บริษัท {r} ซิสเต็มส์ จำกัด", "{e} Systems Co., Ltd."),
                  ("บริษัท {r} เทคโนโลยี จำกัด", "{e} Technology Co., Ltd."),
                  ("บริษัท {r} คอนซัลติ้ง จำกัด", "{e} Consulting Co., Ltd."),
                  ("บริษัท {r} โซลูชั่นส์ จำกัด (มหาชน)", "{e} Solutions PCL")]

PROJECT_WORDS = (["Core", "Digital", "Smart", "Unified", "Next-Gen", "Cloud", "Enterprise", "Customer", "e-",
                  "Integrated", "Mobile", "Data"],
                 ["Lending", "Claim", "Payment", "Onboarding", "Billing", "Procurement", "HR", "Treasury",
                  "Analytics", "Portal", "Workflow", "Identity", "Service Desk", "Logistics"],
                 ["Platform", "Modernization", "Migration", "Transformation", "System", "Hub", "Program"])
CODENAMES = ["Naga", "Garuda", "Kinnaree", "Erawan", "Hanuman", "Phoenix", "Atlas", "Orion", "Mekong",
             "Chao Phraya", "Siam Gate", "Lotus", "Indra", "Suriya", "Chandra", "Kraisorn"]

ROADS = ["สุขุมวิท", "พหลโยธิน", "รัชดาภิเษก", "พระราม 9", "วิภาวดีรังสิต", "แจ้งวัฒนะ", "สีลม", "สาทร",
         "เพชรบุรีตัดใหม่", "ลาดพร้าว", "บางนา-ตราด", "มิตรภาพ", "เจริญกรุง", "งามวงศ์วาน"]
BKK_AREAS = [("ห้วยขวาง", "ห้วยขวาง"), ("จตุจักร", "จตุจักร"), ("ทุ่งมหาเมฆ", "สาทร"), ("สีลม", "บางรัก"),
             ("คลองตันเหนือ", "วัฒนา"), ("ทุ่งสองห้อง", "หลักสี่"), ("บางนาใต้", "บางนา"), ("มักกะสัน", "ราชเทวี")]

# ตัวหลอก: ปรากฏในเอกสารแต่ไม่ต้องปิด
PRODUCTS = ["Oracle Database 19c", "SAP S/4HANA", "Microsoft SQL Server 2022", "PostgreSQL 15", "MySQL 8.0",
            "Red Hat OpenShift", "Kubernetes", "VMware vSphere 8", "Microsoft Azure", "AWS", "Google Cloud",
            "Microsoft Teams", "Zoom", "FortiGate", "Palo Alto NGFW", "Ubuntu 22.04", "Windows Server 2022",
            "Nginx 1.24", "Apache Kafka", "Elasticsearch", "Jira", "Confluence", "Power BI", "Tableau",
            "SharePoint Online", "Exchange Online", "Veeam Backup", "Redis", "MongoDB", "Docker", "GitLab",
            "Splunk", "CyberArk", "F5 BIG-IP", "Cisco ASA", "Oracle WebLogic", "IBM MQ", "Keycloak"]
STANDARDS = ["ISO/IEC 27001", "ISO/IEC 27701", "PCI DSS v4.0", "ITIL 4", "TOGAF", "NIST CSF 2.0", "OWASP ASVS",
             "ISO 22301", "CIS Benchmark"]
REGULATORS = ["ธนาคารแห่งประเทศไทย", "สำนักงาน ก.ล.ต.", "สำนักงาน คปภ.", "กรมบัญชีกลาง",
              "สำนักงานพัฒนารัฐบาลดิจิทัล", "สำนักงานคณะกรรมการคุ้มครองข้อมูลส่วนบุคคล",
              "สำนักงานคณะกรรมการการรักษาความมั่นคงปลอดภัยไซเบอร์แห่งชาติ",
              "กระทรวงดิจิทัลเพื่อเศรษฐกิจและสังคม", "Bank of Thailand", "PDPC"]
CERTS = ["AWS Certified Solutions Architect – Professional", "CISSP", "PMP", "ITIL 4 Foundation", "CKA",
         "Oracle Certified Professional", "CCNP Security", "Azure Solutions Architect Expert", "CISA"]
ROLES = ["ผู้อำนวยการฝ่ายเทคโนโลยีสารสนเทศ", "หัวหน้าส่วนพัฒนาระบบ", "นักวิชาการคอมพิวเตอร์ชำนาญการ",
         "IT Manager", "Head of Infrastructure", "Project Manager", "Business Analyst", "System Engineer",
         "ผู้จัดการโครงการ", "เจ้าหน้าที่ความมั่นคงปลอดภัยสารสนเทศ", "Solution Architect", "DBA"]
CVES = ["CVE-2024-3094", "CVE-2023-4966", "CVE-2021-44228", "CVE-2024-6387", "CVE-2023-34362"]
THAI_MONTHS = ["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน", "กรกฎาคม", "สิงหาคม",
               "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม"]
THAI_MONTHS_SHORT = ["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]
SUBJECTS = ["ขอปรับราคา", "server list", "แก้ไขขอบเขตงาน", "นัดประชุม UAT", "สรุป action items", "ขอ account ทดสอบ"]


# เฉพาะ dev: ไม่ซ้ำกับรายการหลัก (ตรวจใน Pools)
DEV_EXTRA = {
    "roots": ["ไพศาล", "มงคล", "อนันต์", "เกียรติ", "วิไล", "จันทรา", "ไพบูลย์", "สมบูรณ์"],
    "en_roots": ["Cobaltix", "Meridia", "Fernway"],
    "codenames": ["Makara", "Vayu", "Kaveri", "Sindhu"],
}


class Pools:
    def __init__(self, part, rng):
        assert part in ("train", "dev", "test"), part
        self.rng = rng
        self.female = _split(FEMALE, part)
        self.male = _split(MALE, part)
        self.family = _split(FAMILY, part)
        self.roots = _split(ORG_ROOTS, part)
        self.en_roots = _split(EN_TECH_ROOTS, part)
        self.codenames = _split(CODENAMES, part) or CODENAMES
        if part == "dev":
            for k, base in [("roots", ORG_ROOTS), ("en_roots", EN_TECH_ROOTS), ("codenames", CODENAMES)]:
                assert not set(DEV_EXTRA[k]) & set(base), k
                setattr(self, k, sorted(getattr(self, k) + DEV_EXTRA[k]))

    # ---------- บุคคล ----------
    def person(self, domain):
        r = self.rng
        female = r.random() < 0.5
        first = r.choice(self.female if female else self.male)
        last = r.choice(self.family)
        fe, le = romanize(first, engine="royin").capitalize(), romanize(last, engine="royin").capitalize()
        email_user = r.choice([f"{fe}.{le[0]}", f"{fe}{le[0]}", f"{fe[0]}.{le}", f"{fe}.{le}"]).lower()
        title = r.choice(["นางสาว", "นาง", "คุณ", "ดร."] if female else ["นาย", "คุณ", "ดร."])
        return {
            "th": f"{first} {last}", "first": first, "en": f"{fe} {le}", "ens": f"{fe} {le[0]}.",
            "nick": r.choice(NICKNAMES), "email": f"{email_user}@{domain}", "phone": self.phone(mobile=True),
            "empid": self.empid(), "nid": self.national_id(), "title": title, "role": r.choice(ROLES),
            "female": female,
        }

    def phone(self, mobile=False):
        r = self.rng
        if mobile:
            a, b, c = r.choice("689"), r.randint(0, 9), r.randint(1000000, 9999999)
            s = f"0{a}{b}{c}"
            return r.choice([f"{s[:3]}-{s[3:6]}-{s[6:]}", f"+66 {s[1:3]} {s[3:6]} {s[6:]}", s])
        area = r.choice(["02", "038", "053", "043", "074"])
        n = str(r.randint(1000000, 9999999)) if area == "02" else str(r.randint(100000, 999999))
        return r.choice([f"{area}-{n[:3]}-{n[3:]}", f"{area} {n[:3]} {n[3:]}", f"0 {area[1:]}{n[:2]} {n[2:]}"])

    def empid(self):
        r = self.rng
        return r.choice([f"EMP{r.randint(100000, 999999)}", str(r.randint(1000000, 9999999)),
                         f"{r.choice(string.ascii_uppercase)}{r.randint(10000, 99999)}"])

    @staticmethod
    def _checksum13(d12):
        s = sum(int(d) * (13 - i) for i, d in enumerate(d12))
        return d12 + str((11 - s % 11) % 10)

    def national_id(self):
        r = self.rng
        n = self._checksum13(str(r.randint(1, 8)) + "".join(str(r.randint(0, 9)) for _ in range(11)))
        return r.choice([n, f"{n[0]}-{n[1:5]}-{n[5:10]}-{n[10:12]}-{n[12]}"])

    def tax_id(self, gov=False):
        r = self.rng
        head = "0994000" if gov else r.choice(["0105", "0107", "0115"]) + str(r.randint(540, 569))
        return self._checksum13(head + "".join(str(r.randint(0, 9)) for _ in range(12 - len(head))))

    # ---------- องค์กร ----------
    def _roots(self):
        r = self.rng
        a, b = r.sample(self.roots, 2)
        en = " ".join(romanize(x, engine="royin").capitalize() for x in (a, b))
        return a, b, en

    def org(self):
        r = self.rng
        sector = r.choice(list(SECTORS))
        th_f, en_f, suffix, tld = SECTORS[sector]
        a, b, en_r = self._roots()
        th_r = a + b
        en = en_f.format(e=en_r)
        abbr = "".join(w[0] for w in en_r.split()) + suffix
        short = {"bank": "ธนาคารฯ", "insurance": "ผู้รับจ้างตัวอย่าง", "life": "ผู้รับจ้างตัวอย่าง", "public_co": "ผู้รับจ้างตัวอย่าง",
                 "retail": "ผู้รับจ้างตัวอย่าง", "hospital": "โรงพยาบาลฯ", "university": "มหาวิทยาลัยฯ"}.get(sector)
        th = th_f.format(r=th_r)
        # ชื่อย่อไทย เช่น กสท. ธ.สยามไทย  (พยัญชนะตัวแรกของแต่ละคำ)
        ca, cb = _first_cons(a), _first_cons(b)
        th_abbr = {"bank": "ธ." + th_r, "dept": f"ก{ca}{cb}.", "office": f"ส{ca}{cb}.",
                   "state": f"กป{ca}{cb}.", "university": "ม." + th_r, "hospital": "รพ." + th_r}.get(sector)
        dom = abbr.lower() + tld
        return {"th": th, "en": en, "abbr": abbr, "th_abbr": th_abbr, "short": short,
                "domain": dom, "web": f"www.{dom}", "phone": self.phone(), "sector": sector,
                "gov": tld == ".go.th", "root": th_r}

    def provider(self):
        r = self.rng
        th_f, en_f = r.choice(PROVIDER_FORMS)
        en_r = r.choice(self.en_roots)
        th_r = {"Northstar": "นอร์ธสตาร์"}.get(en_r, en_r)  # ส่วนใหญ่ใช้ชื่ออังกฤษทับศัพท์ไม่ได้ จึงใช้อักษรโรมันในชื่อไทยด้วย
        en = en_f.format(e=en_r)
        return {"th": th_f.format(r=th_r), "en": en, "abbr": en_r, "domain": en_r.lower() + ".com"}

    # ---------- โครงการ ราคา เอกสาร ที่อยู่ ----------
    def project(self):
        r = self.rng
        a, b, c = (r.choice(x) for x in PROJECT_WORDS)
        name = f"{a}{b}" if a == "e-" else f"{a} {b}"
        return {"name": f"{name} {c}", "code": r.choice(self.codenames)}

    def price(self):
        r = self.rng
        v = r.choice([r.randint(5, 999) * 10000, r.randint(10, 990) * 100000, r.randint(1, 95) * 1000000])
        return v

    def doc_id(self, prov_abbr, cust_abbr):
        r = self.rng
        y = r.choice(["2568", "2569", "2570"])
        return r.choice([f"{prov_abbr[:2].upper()}-PRE-{y}-{r.randint(1, 999):04d}",
                         f"TOR-{cust_abbr}-{r.randint(1, 99):02d}/{y}", f"PO-{r.randint(10000000, 99999999)}",
                         f"{cust_abbr}/IT/{r.randint(100, 999)}/{y}", f"สัญญาเลขที่ {r.randint(1, 250)}/{y}"])

    def address(self):
        r = self.rng
        no = r.choice([str(r.randint(1, 999)), f"{r.randint(1, 999)}/{r.randint(1, 99)}"])
        if r.random() < 0.5:
            tambon, khet = r.choice(BKK_AREAS)
            return f"{no} ถนน{r.choice(ROADS)} แขวง{tambon} เขต{khet} กรุงเทพมหานคร 10{r.randint(100, 900)}"
        p = r.choice([x for x in PROVINCES if x != "กรุงเทพมหานคร"])
        return f"{no} หมู่ {r.randint(1, 12)} ตำบล{r.choice(['ในเมือง', 'หนองปรือ', 'บ้านใหม่', 'ท่าข้าม'])} " \
               f"อำเภอเมือง{p} จังหวัด{p} {r.randint(10, 96)}{r.randint(0, 9)}00"

    # ---------- เทคนิค ----------
    def ip(self, prefix=None):
        r = self.rng
        if prefix:
            return f"{prefix}.{r.randint(2, 250)}"
        return r.choice([f"10.{r.randint(0, 254)}.{r.randint(0, 254)}.{r.randint(2, 250)}",
                         f"172.{r.randint(16, 31)}.{r.randint(0, 254)}.{r.randint(2, 250)}",
                         f"192.168.{r.randint(0, 254)}.{r.randint(2, 250)}",
                         f"{r.randint(20, 220)}.{r.randint(0, 254)}.{r.randint(0, 254)}.{r.randint(2, 250)}"])

    def host(self, abbr, domain, i):
        r = self.rng
        env = r.choice(["prd", "uat", "sit", "dev", "dr"])
        role = r.choice(["app", "web", "db", "api", "batch", "esb", "jump"])
        return r.choice([f"{abbr.lower()}-{env}-{role}{i:02d}.intra.{domain}", f"{env}{role}{i:02d}.{domain}",
                         f"{role}-{env}-{i:02d}", f"vpn.{domain}" if i == 2 else f"{role}{i:02d}-{env}.{domain}"])

    def url(self, domain):
        r = self.rng
        return r.choice([f"https://api.{domain}/v1/{r.choice(['payments', 'customers', 'claims'])}",
                         f"https://portal.{domain}/login", f"sftp://files.{domain}:22/inbound"])

    def account(self, proj_word):
        r = self.rng
        w = proj_word.lower().replace(" ", "").replace("-", "")[:8]
        return r.choice([f"svc_{w}", f"uat_vendor{r.randint(1, 9):02d}", f"{w}_admin", f"app_{w}",
                         f"dba_{r.choice(['ops', 'report', 'etl'])}", f"{w}{r.randint(1, 99)}_ro"])

    def password(self):
        r = self.rng
        if r.random() < 0.4:
            return r.choice(["Welcome@", "P@ssw0rd", "Change#Me", "Admin@", "Init!"]) + str(r.randint(10, 2570))
        chars = string.ascii_letters + string.digits + "!@#$%&*"
        return "".join(r.choice(chars) for _ in range(r.randint(10, 16)))

    def api_key(self):
        r = self.rng
        hexs = "".join(r.choice("0123456789abcdef") for _ in range(32))
        up = "".join(r.choice(string.ascii_uppercase + string.digits) for _ in range(16))
        alnum = "".join(r.choice(string.ascii_letters + string.digits) for _ in range(36))
        return r.choice([f"sk_live_{hexs}", f"gw_sbx_{hexs}", f"AKIA{up}", f"ghp_{alnum}", f"xoxb-{hexs[:24]}"])

    def conn(self, acct, pw, ip, host):
        r = self.rng
        db = r.choice(["core", "claim", "billing", "crm", "hr"]) + r.choice(["_uat", "_prd", ""])
        return r.choice([f"postgresql://{acct}:{pw}@{ip}:5432/{db}",
                         f"Server={host};Database={db};User Id={acct};Password={pw};",
                         f"jdbc:oracle:thin:{acct}/{pw}@{host}:1521/{db.upper()}",
                         f"mongodb://{acct}:{pw}@{ip}:27017/{db}"])

    # ---------- ตัวหลอกและค่าทั่วไป ----------
    def date(self):
        r = self.rng
        d, m, y = r.randint(1, 28), r.randint(0, 11), r.choice([2568, 2569, 2570])
        return r.choice([f"{d} {THAI_MONTHS[m]} {y}", f"{d} {THAI_MONTHS_SHORT[m]} {str(y)[2:]}",
                         f"{y - 543}-{m + 1:02d}-{d:02d}", f"{d}/{m + 1}/{y}"])

    @staticmethod
    def baht_text(v):
        return bahttext(v)
