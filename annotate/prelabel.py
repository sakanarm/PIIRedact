"""ขั้น 3: ติดป้ายร่างด้วยกฎ + Qwen บน gateway ภายใน ให้คนตรวจแก้ต่อ (ไม่ใช่ป้ายเฉลย)

ใช้ (ต้องอยู่ในเครือข่ายภายใน):
  set LITELLM_API_KEY=...            (PowerShell: $env:LITELLM_API_KEY = "...")
  .venv/Scripts/python annotate/prelabel.py --work data/real_work --model Qwen3.6
  .venv/Scripts/python annotate/prelabel.py --rules-only          ไม่เรียก LLM (ทดสอบ / ไม่มี key)
  คณะ Qwen สำหรับรอบตรวจเฉลย (ผลแยกไฟล์ ไม่ทับป้ายร่าง):
  .venv/Scripts/python annotate/prelabel.py --work data/real_work --mode single --tag qsingle_r1

ความปลอดภัย: ไฟล์นี้ส่งข้อความเอกสารจริงออกไป จึงยอมเฉพาะ host ใน ALLOWED_HOSTS และ model ชื่อ Qwen
ตรวจแค่ "IP ภายใน" ไม่พอ: gateway cloud ขององค์กร ก็ resolve เป็น IP ภายใน แต่ส่งต่อไป model cloud
เพิ่ม host / model ภายในอื่นได้ด้วย env PIIREDACT_INTERNAL_HOSTS, PIIREDACT_INTERNAL_MODELS (คั่นด้วย ,)

ขั้นตอนต่อเอกสาร: ให้ Qwen สรุปว่าใครคือลูกค้า / ผู้จัดทำ / โครงการ จากต้นเอกสาร (เก็บ cache)
แล้วต่อท่อน: กฎ regex + Qwen แยก 3 กลุ่ม (บุคคล / ธุรกิจ / เทคนิค) โดยใส่บริบทนั้น
ข้อความที่ LLM คืนมา หาตำแหน่งทุกจุดในท่อน (ชื่อเดียวกันต้องปิดทุกที่)
เขียน prelabels.jsonl ต่อท้าย รันซ้ำจะข้ามท่อนที่ทำแล้ว พิมพ์เฉพาะตัวเลข
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "ner"))
from labels import TYPES  # noqa: E402
from postprocess import _boundary_ok  # noqa: E402
from run_eval import Client, detect_rules, detect_single, detect_split, get_profile, profile_context  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
PROFILE_CHARS = 12000


ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
ALLOWED_MODEL = re.compile(r"qwen", re.IGNORECASE)


def _env_list(name):
    return {x.strip() for x in os.environ.get(name, "").split(",") if x.strip()}


def internal_only(url, model):
    host = (urlparse(url).hostname or "").lower()
    if host not in ALLOWED_HOSTS | _env_list("PIIREDACT_INTERNAL_HOSTS"):
        sys.exit(f"ปฏิเสธ: {host} ไม่อยู่ในรายชื่อ gateway ภายใน ห้ามส่งเอกสารจริงออกนอกองค์กร")
    if not (ALLOWED_MODEL.search(model) or model in _env_list("PIIREDACT_INTERNAL_MODELS")):
        sys.exit(f"ปฏิเสธ: model {model} ไม่ใช่ model ที่รันในองค์กร")


def locate(text, needle):
    needle = needle.strip()
    if len(needle.replace(" ", "")) < 2:
        return []
    hits = [(m.start(), m.end()) for m in re.finditer(re.escape(needle), text)]
    if not hits:  # LLM มักยุบ / เพิ่มช่องว่าง ขึ้นบรรทัด
        pat = r"\s*".join(re.escape(c) for c in needle if not c.isspace())
        hits = [(m.start(), m.end()) for m in re.finditer(pat, text)]
    return [(s, e) for s, e in hits if _boundary_ok(text, s, e)]


def to_spans(text, findings, source):
    out, miss = [], 0
    for f in findings:
        t = f["type"].strip().upper()
        if t not in TYPES:
            continue
        hits = locate(text, f["text"])
        miss += not hits
        out += [(s, e, t, source) for s, e in hits]
    return out, miss


def resolve(spans):
    """ช่วงทับกัน: เก็บช่วงยาวกว่า ถ้ายาวเท่ากันเก็บของกฎก่อน (regex แม่นกว่าสำหรับ EMAIL / IP)"""
    keep, cov = [], set()
    for s, e, t, src in sorted(set(spans), key=lambda x: (-(x[1] - x[0]), x[3] != "rule", x[0])):
        if not cov.intersection(range(s, e)):
            keep.append([s, e, t, src])
            cov.update(range(s, e))
    return sorted(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/real_work")
    ap.add_argument("--model", default="Qwen3.6")
    ap.add_argument("--base-url", default=os.environ.get("LITELLM_BASE_URL", "http://localhost:4000/v1"))
    ap.add_argument("--rules-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="", help="ผลแยกไฟล์ prelabels_<tag>.jsonl (ใช้กับคณะ Qwen ตรวจเฉลย ไม่ทับป้ายร่าง)")
    ap.add_argument("--mode", default="role_split", choices=["role_split", "role_single", "single"],
                    help="role_split = สรุปบทบาท + 3 กลุ่ม (ป้ายร่าง), role_single = สรุปบทบาท + รอบเดียว, single = รอบเดียว")
    a = ap.parse_args()
    work = Path(a.work)
    client = None
    if not a.rules_only:
        internal_only(a.base_url, a.model)
        key = os.environ.get("LITELLM_API_KEY")
        if not key:
            sys.exit("ตั้ง LITELLM_API_KEY ก่อน (หรือใช้ --rules-only)")
        client = Client(a.base_url, key, a.model)

    out_path = work / ("prelabels_rules.jsonl" if a.rules_only else f"prelabels_{a.tag}.jsonl" if a.tag else "prelabels.jsonl")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in open(out_path, encoding="utf-8") if l.strip()}
    sample = [json.loads(l) for l in open(work / "sample.jsonl", encoding="utf-8")]
    todo = [c for c in sample if c["id"] not in done][:a.limit or None]
    docs = {}
    if client and a.mode != "single":
        need = {c["doc"] for c in todo}
        for l in open(work / "docs.jsonl", encoding="utf-8"):
            d = json.loads(l)
            if d["id"] in need:
                docs[d["id"]] = d["text"][:PROFILE_CHARS]
    prof_path = work / (f"profiles_{a.tag}.json" if a.tag else "profiles.json")  # แต่ละรอบของคณะสรุปบทบาทเอง
    profiles = json.loads(prof_path.read_text(encoding="utf-8")) if prof_path.exists() else {}

    tot = Counter()
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as fo:
        for i, c in enumerate(todo, 1):
            text = c["text"]
            spans = [(s, e, t, "rule") for s, e, t, _ in to_spans(text, detect_rules(text), "rule")[0]]
            try:
                if client and a.mode == "single":
                    sp, miss = to_spans(text, detect_single(client, text), "qwen")
                    spans += sp
                    tot["llm_text_not_found"] += miss
                elif client:
                    if c["doc"] not in profiles:
                        profiles[c["doc"]] = get_profile(client, docs[c["doc"]])
                        prof_path.write_text(json.dumps(profiles, ensure_ascii=False), encoding="utf-8")
                    p = profiles[c["doc"]]
                    named = ([{"text": x, "type": "CUSTOMER_ORG"} for x in p["customer_names"]]
                             + [{"text": x, "type": "PROVIDER_ORG"} for x in p["provider_names"]]
                             + [{"text": x, "type": "PROJECT"} for x in p["project_names"]])
                    sp, _ = to_spans(text, named, "profile")
                    spans += sp
                    detect = detect_split if a.mode == "role_split" else detect_single
                    sp, miss = to_spans(text, detect(client, text, profile_context(p)), "qwen")
                    spans += sp
                    tot["llm_text_not_found"] += miss
            except Exception as e:  # noqa: BLE001  ท่อนที่ล้มเหลวไม่บันทึก รันใหม่จะลองอีกครั้ง
                tot[f"error:{type(e).__name__}"] += 1
                print(f"  ท่อนที่ {i}: {type(e).__name__}")
                continue
            final = resolve(spans)
            tot["chunks"] += 1
            tot["spans"] += len(final)
            for x in final:
                tot[f"src:{x[3]}"] += 1
            fo.write(json.dumps({"id": c["id"], "spans": final, "model": "rules" if a.rules_only else a.model,
                                 "mode": None if a.rules_only else a.mode},
                                ensure_ascii=False) + "\n")
            fo.flush()
            if i % 5 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} ท่อน  {time.time() - t0:.0f} วินาที")

    print(f"เสร็จ {tot['chunks']} ท่อน (ทำไว้ก่อนแล้ว {len(done)}) span ร่าง {tot['spans']}")
    print({k: v for k, v in tot.items() if k not in ("chunks", "spans")})
    if client:
        print(f"LLM เรียก {client.calls} ครั้ง token เข้า {client.tokens_in:,} ออก {client.tokens_out:,} "
              f"JSON เสีย {client.parse_fail} ถูกตัด {client.truncated}")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
