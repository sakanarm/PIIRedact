"""ขั้น Qwen บน TOR สาธารณะ (ผลแยกไฟล์ ไม่ทับ prelabels.jsonl / profiles.json)

ค่าเริ่มต้นใช้ gateway ภายใน ใส่ --base-url อื่นได้ (เช่น endpoint ภายนอก) จึงยอมเฉพาะ TOR ที่มี URL สาธารณะ
ห้ามใช้กับ data/real_work (เอกสารจริงใช้ annotate/prelabel.py ซึ่งยอมเฉพาะ gateway ภายใน)
ขั้นตอนต่อท่อนเหมือน prelabel.py: กฎ + โปรไฟล์เอกสาร (ลูกค้า/ผู้จัดทำ/โครงการ) + Qwen แยก 3 กลุ่ม

  PIIREDACT_QWEN36_API_KEY ใน env
  .venv/Scripts/python annotate/qwen_tor.py --model Qwen3.6 --tag qwen36
-> data/tor_pub_work/prelabels_<tag>.jsonl, profiles_<tag>.json
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "annotate"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "ner"))
from prelabel import PROFILE_CHARS, resolve, to_spans  # noqa: E402
from run_eval import Client, detect_rules, detect_single, detect_split, get_profile, profile_context  # noqa: E402
from simlib import is_real_path  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
WORK = ROOT / "data" / "tor_pub_work"


def public_only(work):
    """ทุกท่อนต้องมาจากไฟล์ที่มี URL สาธารณะใน manifest.csv ไม่งั้นไม่ส่งอะไรออกไปเลย"""
    if is_real_path(work) or "real" in work.as_posix().lower():
        sys.exit("ปฏิเสธ: ใช้กับ TOR สาธารณะเท่านั้น")
    man = {r["file"]: r["url"] for r in csv.DictReader(open(ROOT / "data" / "tor_pub" / "manifest.csv", encoding="utf-8-sig"))}
    doc_file = {}
    for line in open(work / "files.tsv", encoding="utf-8"):
        k, _, v = line.rstrip("\n").partition("\t")
        if Path(v).name != "manifest.csv":  # ตัว manifest เองไม่ใช่เอกสาร ไม่ส่ง (เหมือน cloud_label.guard)
            doc_file[k] = Path(v).name
    bad = [d for d, f in doc_file.items() if not man.get(f, "").startswith("http")]
    if bad:
        sys.exit(f"ปฏิเสธ: {len(bad)} เอกสารไม่มี URL สาธารณะ")
    return set(doc_file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3.6")
    ap.add_argument("--tag", default="qwen36")
    ap.add_argument("--key-env", default="PIIREDACT_QWEN36_API_KEY")
    ap.add_argument("--base-url", default=os.environ.get("LITELLM_BASE_URL", "http://localhost:4000/v1"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", default="role_split", choices=["role_split", "role_single", "single"],
                    help="role_split = สรุปบทบาท + 3 กลุ่ม (ค่าเริ่มต้น), role_single = สรุปบทบาท + รอบเดียว, single = รอบเดียว")
    ap.add_argument("--profile-tag", default="qwen36", help="ใช้โปรไฟล์ชุดเดียวกันได้ ไม่ต้องเรียกซ้ำ")
    a = ap.parse_args()
    ok_docs = public_only(WORK)
    key = os.environ.get(a.key_env)
    if not key:
        sys.exit(f"ตั้ง {a.key_env} ก่อน")
    client = Client(a.base_url, key, a.model)

    out_path = WORK / f"prelabels_{a.tag}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["id"] for l in open(out_path, encoding="utf-8") if l.strip()}
    sample = [json.loads(l) for l in open(WORK / "sample.jsonl", encoding="utf-8")]
    if any(c["doc"] not in ok_docs for c in sample):
        sys.exit("ปฏิเสธ: มีท่อนที่ไม่อยู่ใน files.tsv")
    todo = [c for c in sample if c["id"] not in done][:a.limit or None]
    need = {c["doc"] for c in todo}
    docs = {}
    for l in open(WORK / "docs.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["id"] in need:
            docs[d["id"]] = d["text"][:PROFILE_CHARS]
    prof_path = WORK / f"profiles_{a.profile_tag}.json"
    profiles = json.loads(prof_path.read_text(encoding="utf-8")) if prof_path.exists() else {}

    tot = Counter()
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as fo:
        for i, c in enumerate(todo, 1):
            text = c["text"]
            spans = [(s, e, t, "rule") for s, e, t, _ in to_spans(text, detect_rules(text), "rule")[0]]
            try:
                if a.mode == "single":
                    sp, miss = to_spans(text, detect_single(client, text), "qwen")
                    spans += sp
                    tot["llm_text_not_found"] += miss
                    raise StopIteration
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
            except StopIteration:
                pass
            except Exception as e:  # noqa: BLE001
                tot[f"error:{type(e).__name__}"] += 1
                print(f"  ท่อนที่ {i}: {type(e).__name__}: {str(e)[:120]}")
                continue
            final = resolve(spans)
            tot["chunks"] += 1
            tot["spans"] += len(final)
            fo.write(json.dumps({"id": c["id"], "spans": final, "model": a.model}, ensure_ascii=False) + "\n")
            fo.flush()
            if i % 5 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} ท่อน  {time.time() - t0:.0f} วินาที", flush=True)
    print(f"เสร็จ {tot['chunks']} ท่อน (ทำไว้ก่อน {len(done)}) span {tot['spans']}  {dict(tot)}")
    print(f"LLM เรียก {client.calls} ครั้ง token เข้า {client.tokens_in:,} ออก {client.tokens_out:,} "
          f"JSON เสีย {client.parse_fail} ถูกตัด {client.truncated}")


if __name__ == "__main__":
    main()
