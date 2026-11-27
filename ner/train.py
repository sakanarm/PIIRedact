"""Fine-tune encoder สำหรับ NER ข้อมูลอ่อนไหวในเอกสาร IT แล้ววัดผลด้วย score.py

ทุก model ใช้ข้อมูล การตัดหน้าต่าง และตัววัดเดียวกัน ต่างกันแค่ encoder
รันบน Colab (GPU) เป็นหลัก รันบนเครื่องได้เฉพาะทดสอบสั้น ๆ (--limit 20 --max-len 128 --epochs 1)

ตัวอย่าง:
  python ner/train.py --model wangchanberta --data data/synth --out runs --seed 1
  python ner/train.py --model mdeberta --seed 2 --save-model
  python ner/train.py --model xlmr --seed 1 --train-limit 2500 --name xlmr_n2500   (learning curve)

ผลลัพธ์ใน <out>/<model>_s<seed>/ :
  metrics.json      ผลวัดของแต่ละชุด (dev, test, cases_it ถ้ามี) + เวลา + ค่าตั้ง
  preds_<set>.jsonl ช่วงที่ทำนายต่อเอกสาร (ใช้คำนวณ CI / paired test ทีหลัง)
  model/            (ถ้าใส่ --save-model)
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from transformers import (AutoConfig, AutoModelForTokenClassification, AutoTokenizer,  # noqa: E402
                          DataCollatorForTokenClassification, Trainer, TrainingArguments, set_seed)

from align import decode_tokens, encode_spans, token_offsets, windows  # noqa: E402
from labels import BIO, ID2LABEL, LABEL2ID, TYPES  # noqa: E402
from postprocess import propagate  # noqa: E402
from score import score  # noqa: E402

ALIASES = {
    "wangchanberta": "airesearch/wangchanberta-base-att-spm-uncased",
    "phayathaibert": "clicknext/phayathaibert",
    "xlmr": "FacebookAI/xlm-roberta-base",
    "mdeberta": "microsoft/mdeberta-v3-base",
    # จุดเริ่มแบบ transfer สองต่อ (ผ่าน NER ไทยมาก่อน)
    "phayathaibert-thainer": "Pavarissy/phayathaibert-thainer",
    "duckerpii": "DuckerMaster/DuckerPII-Thai-Base",
}


def load_jsonl(path, limit=None):
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
            if limit and len(docs) >= limit:
                break
    return docs


def gold(doc):
    return [(s, e, t) for s, e, t, *_ in doc["spans"] if t in TYPES]


def featurize(tok, docs, base, max_len, stride):
    feats = []
    for d in docs:
        for f in encode_spans(tok, d["text"], gold(d), base, max_len, stride):
            f.pop("offsets")
            f["attention_mask"] = [1] * len(f["input_ids"])
            feats.append(f)
    return feats


@torch.no_grad()
def predict_logprobs(model, tok, docs, base, max_len, stride, batch_size=32):
    """ทำนายทั้งเอกสาร: ตัดหน้าต่างซ้อนกัน แต่ละ token ใช้ผลจากหน้าต่างที่ token อยู่ใกล้กลางที่สุด
    เรียงหน้าต่างตามความยาวก่อนจัด batch เพื่อลด padding (เร็วขึ้น)
    คืน [(offsets, log-prob ขนาด [n_token, n_label])] ต่อเอกสาร"""
    model.eval()
    device = next(model.parameters()).device
    body = max_len - 2
    toks, jobs = [], []
    for di, d in enumerate(docs):
        ids, offs = token_offsets(tok, d["text"], base)
        toks.append((ids, offs))
        jobs += [(di, s, e) for s, e in windows(len(ids), body, stride)]
    jobs.sort(key=lambda j: j[2] - j[1])
    out = [torch.zeros((len(ids), len(BIO))) for ids, _ in toks]
    cent = [torch.full((len(ids),), -1, dtype=torch.long) for ids, _ in toks]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for k in range(0, len(jobs), batch_size):
        batch = jobs[k:k + batch_size]
        seqs = [[tok.cls_token_id] + toks[di][0][s:e] + [tok.sep_token_id] for di, s, e in batch]
        L = max(len(q) for q in seqs)
        inp = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, q in enumerate(seqs):
            inp[i, :len(q)] = torch.tensor(q)
            att[i, :len(q)] = 1
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(input_ids=inp.to(device), attention_mask=att.to(device)).logits
        lp = torch.log_softmax(logits.float(), -1).cpu()
        for i, (di, s, e) in enumerate(batch):
            idx = torch.arange(s, e)
            c = torch.minimum(idx - s, e - 1 - idx)
            m = c > cent[di][idx]
            out[di][idx[m]] = lp[i, 1:1 + e - s][m]
            cent[di][idx[m]] = c[m]
    return [(toks[di][1], out[di]) for di in range(len(docs))]


def decode(docs, token_lp, o_bias=0.0):
    """o_bias > 0 ลดคะแนนป้าย O ทำให้เอนไปทางปิดมากขึ้น (ยอมปิดเกินเพื่อลดการรั่ว)"""
    o = LABEL2ID["O"]
    preds = []
    for d, (offs, lp) in zip(docs, token_lp):
        x = lp.clone()
        x[:, o] -= o_bias
        preds.append(decode_tokens(d["text"], offs, x.argmax(-1).tolist()))
    return preds


O_BIASES = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]


def brief(sc):
    m, r = sc["strict"]["micro"], sc["redaction"]
    return {"f1": m["f1"], "p": m["p"], "r": m["r"], "mention_recall": r["mention_recall"],
            "entity_leak_rate": r["entity_leak_rate"], "char_precision": r["char_precision"],
            "trap_hit": sc["traps"]["hit_rate"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="ชื่อย่อใน ALIASES หรือ HF id หรือ path")
    ap.add_argument("--name", default=None, help="ชื่อ run (ค่าเริ่มต้น = ชื่อย่อ model)")
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=0, help="0 = ใช้ค่าสูงสุดของ model (ไม่เกิน 512)")
    ap.add_argument("--stride", type=int, default=384)
    ap.add_argument("--limit", type=int, default=None, help="ใช้เอกสารแค่ N ฉบับต่อชุด (ทดสอบเร็ว)")
    ap.add_argument("--train-limit", type=int, default=None,
                    help="ใช้ train แค่ N ฉบับแรก (ทำ learning curve เช่น 1000/2500/5000/10000)")
    ap.add_argument("--eval-sets", default="dev,test,cases_it")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--save-model", action="store_true")
    a = ap.parse_args()

    base = ALIASES.get(a.model, a.model)
    name = a.name or a.model.replace("/", "_")
    run = Path(a.out) / f"{name}_s{a.seed}"
    run.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    cuda = torch.cuda.is_available()
    print(f"[run] {run}  base={base}  gpu={torch.cuda.get_device_name(0) if cuda else 'none'}", flush=True)

    tok = AutoTokenizer.from_pretrained(base)
    cfg = AutoConfig.from_pretrained(base)
    max_len = a.max_len or min(512, tok.model_max_length, getattr(cfg, "max_position_embeddings", 514) - 2)
    stride = min(a.stride, (max_len - 2) * 3 // 4)
    data = Path(a.data)
    train_docs = load_jsonl(data / "train.jsonl", a.train_limit or a.limit)
    sets = {s: load_jsonl(data / f"{s}.jsonl", a.limit) for s in a.eval_sets.split(",") if (data / f"{s}.jsonl").exists()}

    t0 = time.time()
    train_feats = featurize(tok, train_docs, base, max_len, stride)
    dev_feats = featurize(tok, sets["dev"], base, max_len, stride) if "dev" in sets else None
    print(f"[data] train {len(train_docs)} docs -> {len(train_feats)} windows (max_len {max_len}, stride {stride})",
          flush=True)

    model = AutoModelForTokenClassification.from_pretrained(
        base, num_labels=len(BIO), id2label=ID2LABEL, label2id=LABEL2ID, ignore_mismatched_sizes=True)

    steps = math.ceil(len(train_feats) / (a.bs * a.grad_accum)) * a.epochs
    targs = TrainingArguments(
        output_dir=str(run / "_tmp"), seed=a.seed, data_seed=a.seed,
        per_device_train_batch_size=a.bs, per_device_eval_batch_size=a.bs * 2,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, num_train_epochs=a.epochs,
        weight_decay=a.wd, warmup_steps=int(steps * a.warmup), lr_scheduler_type="linear",
        eval_strategy="epoch" if dev_feats else "no", save_strategy="no", logging_steps=50,
        report_to="none", fp16=cuda and not a.no_fp16, dataloader_num_workers=2 if cuda else 0,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_feats, eval_dataset=dev_feats,
                      data_collator=DataCollatorForTokenClassification(tok), processing_class=tok)
    trainer.train()
    train_sec = time.time() - t0

    results = {}
    for s, docs in sets.items():
        t1 = time.time()
        token_lp = predict_logprobs(model, tok, docs, base, max_len, stride)
        sec = time.time() - t1
        preds = decode(docs, token_lp)
        prop = [propagate(d["text"], p) for d, p in zip(docs, preds)]
        results[s] = {"ner": score(docs, preds), "ner+prop": score(docs, prop), "predict_sec": sec,
                      "chars_per_sec": sum(len(d["text"]) for d in docs) / sec,
                      "o_bias_sweep": {}}
        for b in O_BIASES:
            pb = decode(docs, token_lp, b)
            results[s]["o_bias_sweep"][str(b)] = {
                "ner": brief(score(docs, pb, by_bucket=False)),
                "ner+prop": brief(score(docs, [propagate(d["text"], p) for d, p in zip(docs, pb)], by_bucket=False))}
        with open(run / f"preds_{s}.jsonl", "w", encoding="utf-8") as f:
            for d, p, q in zip(docs, preds, prop):
                f.write(json.dumps({"id": d["id"], "ner": p, "ner+prop": q}, ensure_ascii=False) + "\n")
        for k in ("ner", "ner+prop"):
            b = brief(results[s][k])
            print(f"[{s}:{k}] F1 {b['f1']:.4f}  P {b['p']:.4f}  R {b['r']:.4f}  "
                  f"entity leak {b['entity_leak_rate']:.4f}  traps {b['trap_hit']}", flush=True)

    meta = {"base_model": base, "name": name, "seed": a.seed, "args": vars(a), "max_len": max_len,
            "stride": stride, "train_docs": len(train_docs), "train_windows": len(train_feats),
            "train_sec": train_sec, "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "torch": torch.__version__, "log_history": trainer.state.log_history}
    with open(run / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": results}, f, ensure_ascii=False, indent=1)
    if a.save_model:
        trainer.save_model(str(run / "model"))
        tok.save_pretrained(str(run / "model"))
        with open(run / "model" / "piiredact.json", "w") as f:
            json.dump({"base_model": base, "max_len": max_len, "stride": stride}, f)
    # ลบไฟล์ชั่วคราวของ Trainer
    tmp = run / "_tmp"
    if tmp.exists():
        for p in sorted(tmp.rglob("*"), reverse=True):
            p.unlink() if p.is_file() else p.rmdir()
        tmp.rmdir()
    print(f"[done] {run}  train {train_sec / 60:.1f} min", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
