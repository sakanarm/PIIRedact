"""fine-tune รอบ 2 (ablation เทคนิค) ใช้จาก ner/colab_round2.ipynb หรือรันบนเครื่องแบบสั้นเพื่อทดสอบโค้ด

วิธี train เหมือน colab_finetune.ipynb (รอบ 1) ทุกอย่าง: PyTorch loop, lr แยก encoder/head, fp16, accum 2,
clip 1.0, warmup + linear decay, เก็บ epoch ที่ dev F1 ดีสุด, เลือก o_bias จาก dev
เพิ่มในรอบ 2 (ค่าเริ่มต้นปิด):
  aug_cue  ความน่าจะเป็นที่จะลบคำนำหน้าค่าแต่ละ span ใน train (augment.cue_drop)
  aug_pub  ความน่าจะเป็นที่เอกสาร train จะถูกแทรกบรรทัดรหัสสาธารณะเป็นตัวหลอก (augment.public_negs)
กฎหลัง NER (drop_public_ids) ไม่ต้อง train จึงคำนวณตอนวิเคราะห์ (ner/analyze_round2.py) จาก preds_*.jsonl

ทดสอบบนเครื่อง (CPU, ไม่กี่นาที):
  .venv/Scripts/python ner/ft.py --model xlmr --data data/synth_v2 --runs runs_smoke --limit 16 --max-len 128 \
      --epochs 1 --aug-cue 0.5 --aug-pub 0.5
"""
import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import (AutoConfig, AutoModelForTokenClassification, AutoTokenizer,  # noqa: E402
                          DataCollatorForTokenClassification, get_linear_schedule_with_warmup)

from augment import augment  # noqa: E402
from labels import BIO, ID2LABEL, LABEL2ID  # noqa: E402
from postprocess import propagate  # noqa: E402
from score import score  # noqa: E402
from train import ALIASES, O_BIASES, brief, decode, featurize, load_jsonl, predict_logprobs  # noqa: E402

CFG = dict(epochs=3, batch=8, accum=2, lr=3e-5, lr_head=1e-4, llrd=1.0, warmup=0.1, wd=0.01,
           mode='full', top_k=4, n_train=None, max_len=0, aug_cue=0.0, aug_pub=0.0)
EVAL_SETS = ['dev', 'test', 'test_nocue', 'cases_it']
LAYER_RE = re.compile(r'\.encoder\.layer\.(\d+)\.')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_amp = device.type == 'cuda'


def seed_all(s):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_sets(data, limit=None):
    train = load_jsonl(f'{data}/train.jsonl', limit)
    sets = {s: load_jsonl(f'{data}/{s}.jsonl', limit) for s in EVAL_SETS if os.path.exists(f'{data}/{s}.jsonl')}
    return train, sets


def group_of(model, name):
    """'head' / เลขชั้น encoder / -1 (embedding และส่วนอื่นของ encoder)"""
    if not name.startswith(model.base_model_prefix + '.'):
        return 'head'
    m = LAYER_RE.search(name)
    return int(m.group(1)) if m else -1


def set_trainable(model, mode, top_k=4):
    L = model.config.num_hidden_layers
    for n, p in model.named_parameters():
        g = group_of(model, n)
        p.requires_grad = (g == 'head' or mode == 'full'
                           or (mode == 'top' and g != -1 and g >= L - top_k))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_optimizer(model, lr, lr_head, llrd, wd):
    L = model.config.num_hidden_layers
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g = group_of(model, n)
        plr = lr_head if g == 'head' else lr * llrd ** (L if g == -1 else L - 1 - g)
        pwd = 0.0 if (n.endswith('bias') or 'LayerNorm' in n or 'layer_norm' in n) else wd
        groups.setdefault((plr, pwd), []).append(p)
    return torch.optim.AdamW([{'params': ps, 'lr': a, 'weight_decay': b} for (a, b), ps in groups.items()])


def lengths(tok, base, max_len=0):
    cfg = AutoConfig.from_pretrained(base)
    m = max_len or min(512, tok.model_max_length, getattr(cfg, 'max_position_embeddings', 514) - 2)
    return m, min(384, (m - 2) * 3 // 4)


def run_preds(docs, lp, o_bias=0.0, prop=True):
    preds = decode(docs, lp, o_bias)
    return [propagate(d['text'], p) for d, p in zip(docs, preds)] if prop else preds


def train_one(key, seed, name, runs, train_all, sets, save=False, log=print, **over):
    """train + วัดผล 1 run เขียน <runs>/<name>_s<seed>/{metrics.json, preds_*.jsonl, model/}
    ถ้ามี metrics.json แล้วจะข้าม (รันเซลล์ซ้ำหลังหลุดได้)"""
    cfg = {**CFG, **over}
    run = f'{runs}/{name}_s{seed}'
    if os.path.exists(f'{run}/metrics.json'):
        log(f'ข้าม (เสร็จแล้ว): {run}')
        return
    os.makedirs(run, exist_ok=True)
    base = ALIASES.get(key, key)
    log(f'\n===== {name}  seed {seed}  ({base})  aug_cue={cfg["aug_cue"]} aug_pub={cfg["aug_pub"]}')
    seed_all(seed)

    tok = AutoTokenizer.from_pretrained(base)
    max_len, stride = lengths(tok, base, cfg['max_len'])
    train_docs = train_all[:cfg['n_train']] if cfg['n_train'] else train_all
    train_docs = augment(train_docs, seed, cfg['aug_cue'], cfg['aug_pub'])
    feats = featurize(tok, train_docs, base, max_len, stride)
    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(feats, batch_size=cfg['batch'], shuffle=True, generator=gen,
                        collate_fn=DataCollatorForTokenClassification(tok), num_workers=2 if use_amp else 0)
    log(f'train {len(train_docs)} เอกสาร -> {len(feats)} หน้าต่าง (max_len {max_len}, stride {stride})')

    model = AutoModelForTokenClassification.from_pretrained(
        base, num_labels=len(BIO), id2label=ID2LABEL, label2id=LABEL2ID, ignore_mismatched_sizes=True).to(device)
    n_tr = set_trainable(model, cfg['mode'], cfg['top_k'])
    opt = make_optimizer(model, cfg['lr'], cfg['lr_head'], cfg['llrd'], cfg['wd'])
    steps = math.ceil(len(loader) / cfg['accum']) * cfg['epochs']
    sched = get_linear_schedule_with_warmup(opt, int(cfg['warmup'] * steps), steps)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    crit = nn.CrossEntropyLoss(ignore_index=-100)
    dev = sets['dev']

    hist, best, best_f1, best_ep, t0 = [], None, -1.0, 0, time.time()
    for ep in range(cfg['epochs']):
        model.train()
        if cfg['mode'] == 'feature':
            model.base_model.eval()
        tot = 0.0
        opt.zero_grad()
        for i, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=batch['input_ids'], attention_mask=batch['attention_mask']).logits
            loss = crit(logits.float().view(-1, logits.size(-1)), batch['labels'].view(-1))
            scaler.scale(loss / cfg['accum']).backward()
            if (i + 1) % cfg['accum'] == 0 or i + 1 == len(loader):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad()
            tot += loss.item()
        b = brief(score(dev, run_preds(dev, predict_logprobs(model, tok, dev, base, max_len, stride), prop=False),
                        by_bucket=False))
        hist.append({'epoch': ep + 1, 'loss': tot / len(loader), **{f'dev_{k}': v for k, v in b.items()}})
        log(f"Epoch [{ep + 1}/{cfg['epochs']}] loss {tot / len(loader):.4f} | dev F1 {b['f1']:.4f} "
            f"(P {b['p']:.3f} R {b['r']:.3f}) leak {b['entity_leak_rate']:.4f} trap {b['trap_hit']:.3f}  "
            f"[{(time.time() - t0) / 60:.1f} นาที]")
        if b['f1'] > best_f1:
            best_f1, best_ep = b['f1'], ep + 1
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_sec = time.time() - t0
    model.load_state_dict(best)
    del best

    dev_lp = predict_logprobs(model, tok, dev, base, max_len, stride)
    sweep = {ob: brief(score(dev, run_preds(dev, dev_lp, ob), by_bucket=False)) for ob in O_BIASES}
    o_bias = min([ob for ob in O_BIASES if sweep[ob]['f1'] >= sweep[0.0]['f1'] - 0.01],
                 key=lambda ob: (sweep[ob]['entity_leak_rate'], ob))
    log(f'best epoch {best_ep}, o_bias ที่เลือก {o_bias}')

    results = {}
    for s, docs in sets.items():
        t1 = time.time()
        lp = dev_lp if s == 'dev' else predict_logprobs(model, tok, docs, base, max_len, stride)
        sec = time.time() - t1
        p_ner, p_prop, p_dep = run_preds(docs, lp, prop=False), run_preds(docs, lp), run_preds(docs, lp, o_bias)
        results[s] = {'ner': score(docs, p_ner), 'ner+prop': score(docs, p_prop), 'deploy': score(docs, p_dep),
                      'predict_sec': sec,
                      'o_bias_sweep': {str(ob): brief(score(docs, run_preds(docs, lp, ob, False), by_bucket=False))
                                       for ob in O_BIASES}}
        with open(f'{run}/preds_{s}.jsonl', 'w', encoding='utf-8') as f:
            for d, a, b_, c in zip(docs, p_ner, p_prop, p_dep):
                f.write(json.dumps({'id': d['id'], 'ner': a, 'ner+prop': b_, 'deploy': c}, ensure_ascii=False) + '\n')
        x = brief(results[s]['ner'])
        log(f"[{s}:ner] F1 {x['f1']:.4f}  P {x['p']:.4f}  R {x['r']:.4f}  leak {x['entity_leak_rate']:.4f}  "
            f"trap {x['trap_hit']:.4f}")

    meta = {'base_model': base, 'name': name, 'seed': seed, 'cfg': cfg, 'max_len': max_len, 'stride': stride,
            'train_docs': len(train_docs), 'train_windows': len(feats), 'train_sec': train_sec,
            'best_epoch': best_ep, 'o_bias': o_bias, 'trainable_params': n_tr, 'history': hist,
            'dev_o_bias_sweep': {str(k): v for k, v in sweep.items()},
            'gpu': torch.cuda.get_device_name(0) if use_amp else None, 'torch': torch.__version__}
    # บันทึก model ก่อน metrics.json: ถ้าหลุดระหว่างบันทึก รันใหม่จะไม่ข้าม run นี้
    if save:
        model.save_pretrained(f'{run}/model')
        tok.save_pretrained(f'{run}/model')
        with open(f'{run}/model/piiredact.json', 'w') as f:
            json.dump({'base_model': base, 'max_len': max_len, 'stride': stride, 'o_bias': o_bias, 'labels': BIO,
                       'aug_cue': cfg['aug_cue'], 'aug_pub': cfg['aug_pub']}, f)
    with open(f'{run}/metrics.json', 'w', encoding='utf-8') as f:
        json.dump({'meta': meta, 'results': results}, f, ensure_ascii=False, indent=1)
    del model, opt
    if use_amp:
        torch.cuda.empty_cache()
    log(f'[done] {run}  train {train_sec / 60:.1f} นาที')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='xlmr')
    ap.add_argument('--name', default=None)
    ap.add_argument('--data', default='data/synth_v2')
    ap.add_argument('--runs', default='runs_smoke')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--epochs', type=float, default=CFG['epochs'])
    ap.add_argument('--max-len', type=int, default=0)
    ap.add_argument('--aug-cue', type=float, default=0.0)
    ap.add_argument('--aug-pub', type=float, default=0.0)
    a = ap.parse_args()
    train_all, sets = load_sets(a.data, a.limit)
    train_one(a.model, a.seed, a.name or f'ft2_{a.model}', a.runs, train_all, sets,
              epochs=int(a.epochs), max_len=a.max_len, aug_cue=a.aug_cue, aug_pub=a.aug_pub)


if __name__ == '__main__':
    main()
