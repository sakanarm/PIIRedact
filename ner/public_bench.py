"""เทียบกับงานอื่นบนชุดทดสอบสาธารณะชุดเดียวกัน (อ้างอิงใน docs/public_benchmarks.md)

ชุดทดสอบ (ดาวน์โหลดไว้ใน data/public/ แปลงเป็นรูปแบบเดียวกับ data/synth_v2 ด้วยคำสั่ง convert)
  ducker_test   Thai-PII-Synthetic v6.0.0 split test (2,000 ข้อความ, CC-BY-4.0) ชุดทดสอบของ DuckerPII
  thainer_test  Thai NER 2.0 split test (1,313 ข้อความข่าว, CC-BY-3.0) ชุดทดสอบของ thainer-corpus-v2-base-model
  synth_test    ชุดทดสอบสังเคราะห์ของเรา (data/synth_v2/test.jsonl)

ระบบ
  ours:<path>        model ของเรา (โหมด ner = o_bias 0, deploy = o_bias ที่บันทึกไว้ + กระจายชื่อ)
  hf:duckerpii       DuckerMaster/DuckerPII-Thai-Base
  hf:thainer         pythainlp/thainer-corpus-v2-base-model (ป้อนเป็นคำตามวิธีใน README ของเขา)

วัดเฉพาะประเภทที่ทั้งชุดทดสอบและระบบมีตรงกัน (TYPESETS) ทั้งแบบตรงขอบ (strict) และแบบขอบทับกัน (overlap)
เพราะขอบของแต่ละงานต่างกัน เช่น DuckerPII นับคำนำหน้าชื่อเป็นส่วนของชื่อ แต่ของเราไม่นับ

  python -I ner/public_bench.py convert
  python -I ner/public_bench.py run --bench ducker_test --system ours:runs_v3/ft2_xlmr_cuepub_s1/model
  python -I ner/public_bench.py run --bench thainer_test --system hf:thainer
  python -I ner/public_bench.py report --out reports/public_bench.md
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from labels import BASELINE_MAP, TYPES  # noqa: E402
from score import score  # noqa: E402

PUB = ROOT / "data" / "public"
BENCH_DIR = PUB / "bench"
PRED_DIR = ROOT / "runs_public"

HF = {
    "duckerpii": {"id": "DuckerMaster/DuckerPII-Thai-Base", "map": "duckerpii", "feed": "raw", "family": "duckerpii"},
    "thainer": {"id": "pythainlp/thainer-corpus-v2-base-model", "map": "thainer", "feed": "words", "family": "wangchanberta"},
}

P5 = ["PERSON", "PHONE", "EMAIL", "ADDRESS", "PERSON_ID"]
P3 = ["PERSON", "PHONE", "EMAIL"]
# ชุดประเภทที่ใช้วัดต่อชุดทดสอบ: ชื่อ -> (ประเภท, รวม PROVIDER_ORG เข้ากับ CUSTOMER_ORG หรือไม่)
TYPESETS = {
    "ducker_test": {"P5 (DuckerPII ∩ ours)": (P5, False)},
    "thainer_test": {"P3 (thainer ∩ ours)": (P3, False), "ORG (ไม่แยกบทบาท)": (["CUSTOMER_ORG"], True)},
    "synth_test": {"P5 (DuckerPII ∩ ours)": (P5, False), "P3 (thainer ∩ ours)": (P3, False),
                   "ORG (ไม่แยกบทบาท)": (["CUSTOMER_ORG"], True), "ทั้ง 15 ประเภท": (TYPES, False)},
}
# ระบบไหนวัดชุดประเภทไหนได้ (ไม่วัดสิ่งที่ระบบนั้นไม่มีป้าย)
CAN = {"duckerpii": {"P5"}, "thainer": {"P3", "ORG"}}


def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def dump_jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        for r in rows:
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))


# ---------------------------------------------------------------- convert
def convert_ducker():
    src = PUB / "thai_pii_synthetic" / "data" / "test.json"
    m = BASELINE_MAP["duckerpii"]
    out, bad = [], 0
    for r in json.load(open(src, encoding="utf-8")):
        text, spans, ign, eids = r["text"], [], [], {}
        for e in r["entities"]:
            s, t = e["start"], e["end"]
            if text[s:t] != e["value"]:
                bad += 1
                continue
            ours = m.get(e["label"])
            if ours is None:
                ign.append([s, t])
                continue
            eid = eids.setdefault((ours, e["value"]), f"e{len(eids)}")
            spans.append([s, t, ours, eid])
        out.append({"id": r["id"], "text": text, "spans": spans, "ignore": ign, "negs": [],
                    "doc_type": r.get("template_id", ""), "lang": "th", "generator": "thai_pii_synthetic_v6",
                    "split": "test"})
    dump_jsonl(BENCH_DIR / "ducker_test.jsonl", out)
    print(f"ducker_test: {len(out)} ข้อความ, {sum(len(d['spans']) for d in out)} จุด, ค่าไม่ตรง offset {bad}")


THAINER_TAGS = None


def thainer_tags():
    global THAINER_TAGS
    if THAINER_TAGS is None:
        names, on = [], False
        for line in open(PUB / "thainer_v2" / "README.md", encoding="utf-8"):
            if "names:" in line:
                on = True
                continue
            if on:
                s = line.strip()
                if not s.startswith("'"):
                    break
                names.append(s.split(":", 1)[1].strip())
        THAINER_TAGS = names
    return THAINER_TAGS


def bio_words_to_spans(words, tags):
    """คำ + ป้าย BIO ต่อคำ -> (ข้อความ, [(s, e, type)], ช่วงตัวอักษรของแต่ละคำ)"""
    pos, offs = 0, []
    for w in words:
        offs.append((pos, pos + len(w)))
        pos += len(w)
    text = "".join(words)
    spans, cur = [], None
    for (a, b), tag in zip(offs, tags):
        if tag == "O" or "-" not in tag:
            cur = None
            continue
        p, t = tag.split("-", 1)
        if p == "I" and cur and cur[2] == t:
            cur[1] = b
        else:
            cur = [a, b, t]
            spans.append(cur)
    out = []
    for a, b, t in spans:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            out.append((a, b, t))
    return text, out, offs


def convert_thainer():
    import pyarrow.parquet as pq
    src = next((PUB / "thainer_v2" / "data").glob("test-*.parquet"))
    names = thainer_tags()
    m = BASELINE_MAP["thainer"]
    out = []
    for i, r in enumerate(pq.read_table(src).to_pylist()):
        tags = [names[x] for x in r["ner"]]
        text, spans, _ = bio_words_to_spans(r["words"], tags)
        sp, k = [], 0
        for s, e, t in spans:
            ours = m.get(t)
            if ours:
                sp.append([s, e, ours, f"e{k}"])
                k += 1
        out.append({"id": f"thainer_test_{i:05d}", "text": text, "spans": sp, "negs": [],
                    "words": r["words"], "tags": tags, "doc_type": "news", "lang": "th",
                    "generator": "thainer_v2.0", "split": "test"})
    dump_jsonl(BENCH_DIR / "thainer_test.jsonl", out)
    print(f"thainer_test: {len(out)} ข้อความ, {sum(len(d['spans']) for d in out)} จุดที่มีคู่ในป้ายของเรา")


def bench_docs(name, limit=None):
    p = ROOT / "data" / "synth_v2" / "test.jsonl" if name == "synth_test" else BENCH_DIR / f"{name}.jsonl"
    docs = load_jsonl(p)
    return docs[:limit] if limit else docs


# ---------------------------------------------------------------- run
def windowed_logprobs(model, tok, seqs, max_len, stride, batch_size=16):
    """seqs = [(ids, offs)] ต่อเอกสาร ตัดหน้าต่างซ้อนกัน token ใช้ผลจากหน้าต่างที่ตัวมันอยู่ใกล้กลางที่สุด"""
    import torch
    from align import windows
    body = max_len - 2
    nl = model.config.num_labels
    jobs = [(di, s, e) for di, (ids, _) in enumerate(seqs) for s, e in windows(len(ids), body, stride)]
    jobs.sort(key=lambda j: j[2] - j[1])
    out = [torch.zeros((len(ids), nl)) for ids, _ in seqs]
    cent = [torch.full((len(ids),), -1, dtype=torch.long) for ids, _ in seqs]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    with torch.no_grad():
        for k in range(0, len(jobs), batch_size):
            batch = jobs[k:k + batch_size]
            qs = [[tok.cls_token_id] + seqs[di][0][s:e] + [tok.sep_token_id] for di, s, e in batch]
            L = max(len(q) for q in qs)
            inp = torch.full((len(qs), L), pad, dtype=torch.long)
            att = torch.zeros((len(qs), L), dtype=torch.long)
            for i, q in enumerate(qs):
                inp[i, :len(q)] = torch.tensor(q)
                att[i, :len(q)] = 1
            lp = torch.log_softmax(model(input_ids=inp, attention_mask=att).logits.float(), -1)
            for i, (di, s, e) in enumerate(batch):
                idx = torch.arange(s, e)
                c = torch.minimum(idx - s, e - 1 - idx)
                m = c > cent[di][idx]
                out[di][idx[m]] = lp[i, 1:1 + e - s][m]
                cent[di][idx[m]] = c[m]
    return out


def word_seqs(tok, docs, space_tok=False):
    """ป้อนแบบ thainer: แบ่งคำ (ใช้คำเฉลยถ้ามี ไม่งั้น newmm) แล้ว tokenize ทีละคำ
    ค่าตั้งต้นป้อนคำดิบแบบ train_model.ipynb ของผู้พัฒนา (ได้ F1 ใกล้ 0.848 ที่รายงาน)
    space_tok=True แทนช่องว่างด้วย <_> ตาม README (ได้ต่ำกว่า)
    subword แรกของคำได้ช่วงของคำ ตัวที่เหลือเป็นช่วงว่าง (decode ข้ามไปโดยไม่ตัด entity)"""
    from pythainlp.tokenize import word_tokenize
    seqs = []
    for d in docs:
        if "words" in d:
            words = d["words"]
        else:
            words = word_tokenize(d["text"], engine="newmm", keep_whitespace=True)
            assert "".join(words) == d["text"]
        fed = [w.replace(" ", "<_>") for w in words] if space_tok else words
        enc = tok(fed, add_special_tokens=False)["input_ids"]
        ids, offs, pos = [], [], 0
        for w, wi in zip(words, enc):
            for j, x in enumerate(wi):
                ids.append(x)
                offs.append((pos, pos + len(w)) if j == 0 else (pos, pos))
            pos += len(w)
        seqs.append((ids, offs))
    return seqs


def run_hf(key, docs, batch_size, feed=None):
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    from align import decode_tokens, token_offsets
    spec = dict(HF[key])
    if feed:
        spec["feed"] = feed
    tok = AutoTokenizer.from_pretrained(spec["id"])
    model = AutoModelForTokenClassification.from_pretrained(spec["id"]).eval()
    id2 = model.config.id2label
    m = BASELINE_MAP[spec["map"]]
    max_len = min(int(tok.model_max_length) if tok.model_max_length < 10**6 else 512, 512,
                  model.config.max_position_embeddings - 2)  # RoBERTa เริ่มตำแหน่งที่ 2
    stride = int(max_len * 0.75)
    if spec["feed"] in ("words", "words_sp"):
        seqs = word_seqs(tok, docs, space_tok=spec["feed"] == "words_sp")
    else:  # prep = ตัวพิมพ์เล็ก + <_> แบบ WangchanBERTa, raw = ป้อนข้อความตรง ๆ ตาม README ของ DuckerPII
        fam = spec["family"] if spec["feed"] == "prep" else "raw"
        seqs = [token_offsets(tok, d["text"], fam) for d in docs]
    t0 = time.time()
    lp = windowed_logprobs(model, tok, seqs, max_len, stride, batch_size)
    sec = time.time() - t0
    preds, native = [], []
    for d, (ids, offs), x in zip(docs, seqs, lp):
        labs = [id2[i] for i in x.argmax(-1).tolist()]
        native.append(labs)
        mapped = []
        for lab in labs:
            if lab == "O" or "-" not in lab:
                mapped.append("O")
                continue
            p, t = lab.split("-", 1)
            ours = m.get(t)
            mapped.append(f"{'I' if p in ('I', 'E') else 'B'}-{ours}" if ours else "O")
        preds.append([list(s) for s in decode_tokens(d["text"], offs, mapped)])
    out = {"ner": preds}
    meta = {"system": spec["id"], "feed": spec["feed"], "max_len": max_len, "sec": sec,
            "chars": sum(len(d["text"]) for d in docs)}
    if spec["feed"] in ("words", "words_sp") and all("tags" in d for d in docs):
        meta["native_word_f1"] = native_word_f1(docs, seqs, native)
    return out, meta


def native_word_f1(docs, seqs, native):
    """F1 ระดับ entity บนป้ายเดิมของ thainer ทุกประเภท (ใช้ตรวจว่าเรารันซ้ำได้ใกล้ตัวเลขที่เขารายงาน)"""
    tp = fp = fn = 0
    for d, (_, offs), labs in zip(docs, seqs, native):
        first = {a: lab for (a, b), lab in zip(offs, labs) if b > a}  # ตำแหน่งเริ่มคำ -> ป้ายของ subword แรก
        words, tags, wl, pos = [], [], [], 0
        for w, t in zip(d["words"], d["tags"]):
            if pos in first:  # คำที่ไม่มี token (เช่นช่องว่างเมื่อป้อนคำดิบ) ไม่นับ เหมือน seqeval ใน train_model.ipynb
                words.append(w)
                tags.append(t)
                wl.append(first[pos])
            pos += len(w)
        _, g, _ = bio_words_to_spans(words, tags)
        _, p, _ = bio_words_to_spans(words, wl)
        g, p = set(g), set(p)
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    pr = tp / (tp + fp) if tp + fp else 0
    rc = tp / (tp + fn) if tp + fn else 0
    return {"p": pr, "r": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0}


def run_ours(path, docs, batch_size):
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    from postprocess import propagate
    from train import decode, predict_logprobs
    cfg = json.load(open(Path(path) / "piiredact.json", encoding="utf-8"))
    base, max_len, stride, ob = cfg["base_model"], cfg["max_len"], cfg["stride"], cfg.get("o_bias", 0.0)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForTokenClassification.from_pretrained(path).eval()
    units = [{"id": d["id"], "text": d["text"]} for d in docs]
    t0 = time.time()
    lp = predict_logprobs(model, tok, units, base, max_len, stride, batch_size=batch_size)
    sec = time.time() - t0
    ner = decode(units, lp, 0.0)
    dep = [propagate(u["text"], p) for u, p in zip(units, decode(units, lp, ob))]
    out = {"ner": [[list(x[:3]) for x in p] for p in ner], "deploy": [[list(x[:3]) for x in p] for p in dep]}
    return out, {"system": str(path), "o_bias": ob, "sec": sec, "chars": sum(len(d["text"]) for d in docs)}


def sys_name(system):
    kind, val = system.split(":", 1)
    return val if kind == "hf" else Path(val).parent.name if Path(val).name == "model" else Path(val).name


def cmd_run(a):
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    import torch
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    torch.set_num_threads(os.cpu_count() or 4)
    docs = bench_docs(a.bench, a.limit)
    kind, val = a.system.split(":", 1)
    out, meta = run_hf(val, docs, a.batch, a.feed) if kind == "hf" else run_ours(val, docs, a.batch)
    name = sys_name(a.system)
    meta.update({"bench": a.bench, "n_docs": len(docs), "name": name, "kind": kind})
    for mode, preds in out.items():
        dump_jsonl(PRED_DIR / a.bench / f"{name}__{mode}.jsonl",
                   [{"id": d["id"], "pred": p} for d, p in zip(docs, preds)])
    (PRED_DIR / a.bench / f"{name}__meta.json").write_bytes(json.dumps(meta, ensure_ascii=False, indent=1).encode())
    print(f"[{a.bench}] {name}: {len(docs)} ข้อความ {meta['chars']:,} ตัวอักษร {meta['sec']:.0f} วินาที"
          + (f"  native F1 (ป้ายเดิมทุกประเภท) {meta['native_word_f1']['f1']:.4f}" if "native_word_f1" in meta else ""))


# ---------------------------------------------------------------- report
# คำนำหน้าชื่อ ยศ และคำเรียก: งานอื่นนับเป็นส่วนของชื่อ ของเราไม่นับ (ตัดออกทั้งเฉลยและคำทำนายก่อนวัดแบบ "ตัดคำนำหน้า")
TITLE_RE = re.compile(r"(?:(?:[ก-ฮ]{1,4}\.)+|นางสาว|นาง|นาย|คุณ|พี่|น้อง|หมอ|ท่าน|"
                      r"(?:Mr|Mrs|Ms|Dr|Khun|Miss)\.?(?=\s))\s*")


def strip_title(text, s, e):
    while True:
        m = TITLE_RE.match(text, s, e)
        if not m or m.end() >= e:
            return s
        s = m.end()


def restrict(docs, preds, types, collapse_org, norm=False):
    def tmap(t):
        return "CUSTOMER_ORG" if collapse_org and t == "PROVIDER_ORG" else t

    def fix(text, s, e, t):
        if norm and t == "PERSON":
            s2 = strip_title(text, s, e)
            if TITLE_RE.fullmatch(text, s, e):
                return None
            return s2
        return s
    D, P = [], []
    for d, p in zip(docs, preds):
        tx = d["text"]
        sp = []
        for s, e, t, eid in d["spans"]:
            t = tmap(t)
            if t in types:
                s2 = fix(tx, s, e, t)
                sp.append([s if s2 is None else s2, e, t, eid])
        pr = []
        for s, e, t in p:
            t = tmap(t)
            if t in types:
                s2 = fix(tx, s, e, t)
                if s2 is not None:
                    pr.append((s2, e, t))
        D.append({**d, "spans": sp, "negs": d.get("negs", []) if set(types) == set(TYPES) else []})
        P.append(pr)
    return D, P


def overlap_prf(docs, preds):
    tp_p = n_p = tp_g = n_g = 0
    for d, p in zip(docs, preds):
        g = [(s, e, t) for s, e, t, _ in d["spans"]]
        ign = d.get("ignore", [])
        p = [x for x in p if not any(a <= x[0] and x[1] <= b for a, b in ign)]
        n_p += len(p)
        n_g += len(g)
        tp_p += sum(any(t == u and s < f and c < e for c, f, u in g) for s, e, t in p)
        tp_g += sum(any(t == u and s < f and c < e for c, f, u in p) for s, e, t in g)
    pr = tp_p / n_p if n_p else 0
    rc = tp_g / n_g if n_g else 0
    return {"p": pr, "r": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0}


def cmd_report(a):
    lines = ["# ผลเทียบบนชุดทดสอบสาธารณะ\n",
             "สร้างโดย `ner/public_bench.py report` แหล่งข้อมูลและการอ้างอิงดู docs/public_benchmarks.md\n",
             "strict = ขอบตรงทุกตัวอักษร, overlap = ช่วงทับกันและประเภทตรง, "
             "leak = สัดส่วน entity ที่ถูกปิดไม่ครบ (ยิ่งต่ำยิ่งดี)\n"]
    for bench, sets in TYPESETS.items():
        bdir = PRED_DIR / bench
        if not bdir.exists():
            continue
        metas = sorted(bdir.glob("*__meta.json"))
        if not metas:
            continue
        lines.append(f"\n## {bench}\n")
        for mp in metas:
            mt = json.load(open(mp, encoding="utf-8"))
            if "native_word_f1" in mt:
                nf = mt["native_word_f1"]
                lines.append(f"- {mt['name']}: รันซ้ำบนป้ายเดิมทุกประเภท F1 {nf['f1']:.4f} "
                             f"(P {nf['p']:.4f} R {nf['r']:.4f}) ใช้ตรวจว่าการรันของเราใกล้ตัวเลขที่ผู้พัฒนารายงาน\n")
        for setname, (types, collapse) in sets.items():
            rows = []
            for mp in metas:
                mt = json.load(open(mp, encoding="utf-8"))
                key = mt["name"]
                if mt["kind"] == "hf" and setname.split(" ")[0] not in CAN.get(key, set()):
                    continue
                if mt["kind"] == "hf" and set(types) == set(TYPES):
                    continue
                docs = bench_docs(bench)[:mt["n_docs"]]
                for pp in sorted(bdir.glob(f"{key}__*.jsonl")):
                    mode = pp.stem.split("__", 1)[1]
                    preds = [r["pred"] for r in load_jsonl(pp)]
                    D, P = restrict(docs, preds, types, collapse)
                    sc = score(D, P, by_bucket=False)
                    st, ov = sc["strict"]["micro"], overlap_prf(D, P)
                    Dn, Pn = restrict(docs, preds, types, collapse, norm=True)
                    sn = score(Dn, Pn, by_bucket=False)
                    rows.append((key, mode, mt["n_docs"], st, ov, sc["redaction"]["entity_leak_rate"],
                                 sn["strict"]["micro"]["f1"], sn["redaction"]["entity_leak_rate"]))
            if not rows:
                continue
            lines.append(f"\n### {setname}\n")
            lines.append("| ระบบ | โหมด | n | strict P | strict R | strict F1 | F1 ตัดคำนำหน้า | overlap F1 | leak | leak ตัดคำนำหน้า |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            f3 = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
            for key, mode, n, st, ov, lk, fn, lkn in rows:
                lines.append(f"| {key} | {mode} | {n} | {st['p']:.3f} | {st['r']:.3f} | {st['f1']:.3f} | {fn:.3f} | "
                             f"{ov['f1']:.3f} | {f3(lk)} | {f3(lkn)} |")
            lines.append("")
    txt = "\n".join(lines)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(txt.encode("utf-8"))
    sys.stdout.reconfigure(encoding="utf-8")
    print(txt)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("convert")
    r = sub.add_parser("run")
    r.add_argument("--bench", required=True, choices=list(TYPESETS))
    r.add_argument("--system", required=True, help="ours:<path model> หรือ hf:duckerpii | hf:thainer")
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--batch", type=int, default=16)
    r.add_argument("--feed", default=None, choices=["prep", "raw", "words", "words_sp"], help="แทนวิธีป้อนค่าตั้งต้นของ baseline")
    rp = sub.add_parser("report")
    rp.add_argument("--out", default="reports/public_bench.md")
    a = ap.parse_args()
    if a.cmd == "convert":
        convert_ducker()
        convert_thainer()
    elif a.cmd == "run":
        cmd_run(a)
    else:
        cmd_report(a)


if __name__ == "__main__":
    main()
