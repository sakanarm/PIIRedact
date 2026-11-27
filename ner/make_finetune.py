"""สร้าง ner/colab_finetune.ipynb: fine-tune จริง 3 encoder ด้วย PyTorch loop ที่เขียนเอง (โครงตามตัวอย่าง EfficientNet)

ต่างจาก train.py (HF Trainer):
- lr แยก encoder / head + เลือก layer-wise LR decay ได้
- วัด dev ทุก epoch แล้วเก็บ epoch ที่ดีที่สุด
- เลือก o_bias จาก dev แล้วบันทึกไว้กับ model (โหมด "deploy" = ค่าที่ใช้งานจริง)
- เลือก freeze ได้ (feature / top / full) สำหรับ ablation
ผลอยู่ในรูปแบบเดียวกับ train.py (metrics.json, preds_*.jsonl, model/) จึงใช้ summarize.py และเทียบ baseline ได้ทันที

ใช้:  .venv/Scripts/python ner/make_finetune.py
ชนิดเซลล์ "code-colab" = ใช้เฉพาะบน Colab (ข้ามตอนทดสอบบนเครื่อง)
"""
from make_notebook import write

CELLS = [
    ("md", """# PIIRedact: fine-tune NER หาข้อมูลอ่อนไหวในเอกสาร IT (3 encoder)

fine-tune **WangchanBERTa / PhayaThaiBERT / XLM-R** ด้วยข้อมูลสังเคราะห์ 10,000 ฉบับ แต่ละตัว 3 seed
ได้ model ที่ใช้ต่อใน webapp และผลสำหรับเทียบกับ baseline ในเปเปอร์

ขั้นตอนตามโครงของตัวอย่าง EfficientNet: เตรียมข้อมูล → โหลด pretrained + head ใหม่ → เลือกชั้นที่ train → loss/optimizer → training loop → predict → visualization → เทียบ feature extraction

**ต้องอัปโหลด `piiredact_colab.zip` ชุดใหม่ก่อน** (แก้บั๊กการตัด token ที่ทำให้ entity แตกเป็นเศษ) ผลเก่าใน `runs/` ใช้ไม่ได้แล้ว notebook นี้เขียนผลลง `runs_v2/`

เวลาโดยประมาณบน T4: 20–30 นาทีต่อ run, 9 run รวม 3–4.5 ชั่วโมง ถ้าหลุดกลางทาง รันเซลล์เดิมซ้ำ run ที่เสร็จแล้วจะถูกข้าม

**ห้ามอัปโหลดเอกสารจริงขึ้น Colab**"""),

    ("md", "## 1. เตรียมเครื่อง: GPU, Drive, ไลบรารี"),
    ("code-colab", """!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount('/content/drive')
import os
ROOT = '/content/drive/MyDrive/PIIRedact'
ZIP = f'{ROOT}/piiredact_colab.zip'
assert os.path.exists(ZIP), f'ไม่พบ {ZIP}'
!rm -rf /content/work && mkdir -p /content/work && unzip -q -o "{ZIP}" -d /content/work
%cd /content/work
!pip install -q "transformers==5.22.2" "accelerate==1.15.0" sentencepiece protobuf
try:
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
except Exception:
    pass"""),

    ("code", """import os, sys, re, json, math, time, random, html
sys.path.insert(0, 'ner')
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (AutoConfig, AutoTokenizer, AutoModelForTokenClassification,
                          DataCollatorForTokenClassification, get_linear_schedule_with_warmup)
from labels import BIO, TYPES, LABEL2ID, ID2LABEL
from train import ALIASES, load_jsonl, featurize, predict_logprobs, decode, brief, O_BIASES
from postprocess import propagate
from score import score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_amp = device.type == 'cuda'
print(device, torch.cuda.get_device_name(0) if use_amp else '')

def seed_all(s):
    random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)"""),

    ("md", """## 2. ตั้งค่าการทดลอง

| ค่า | ความหมาย |
|---|---|
| `lr` / `lr_head` | learning rate ของ encoder (ต่ำ ไม่ให้ลืมความรู้เดิม) / ของ head ใหม่ (สูงกว่า เพราะเริ่มจากสุ่ม) |
| `llrd` | layer-wise LR decay: ชั้นล่างได้ lr × llrd^ความลึก (1.0 = ปิด, ลอง 0.9) |
| `accum` | สะสม gradient: batch จริง = batch × accum = 16 |
| `mode` | `full` = train ทั้งหมด / `top` = เฉพาะ `top_k` ชั้นบน / `feature` = head อย่างเดียว |"""),
    ("code", """RUNS = f'{ROOT}/runs_v2'
MODELS = ['wangchanberta', 'phayathaibert', 'xlmr']
SEEDS = [1, 2, 3]
SAVE_SEED = 1                     # เก็บ model ไว้ใช้ต่อเฉพาะ seed นี้ (ตัวละ 0.4–1.1 GB)
CFG = dict(epochs=3, batch=8, accum=2, lr=3e-5, lr_head=1e-4, llrd=1.0, warmup=0.1, wd=0.01,
           mode='full', top_k=4, n_train=None, max_len=0)
os.makedirs(RUNS, exist_ok=True)"""),

    ("md", """## 3. โหลดข้อมูล

- `train` 10,000 ฉบับ ใช้ fine-tune
- `dev` 500 ฉบับ ใช้เลือก epoch ที่ดีที่สุดและเลือก `o_bias`
- `test` 1,000 ฉบับ แม่แบบและชื่อคนไม่ซ้ำกับ train ใช้รายงานผล
- `test_nocue` = test เดิมแต่ลบคำนำหน้าค่า ("คุณ", "โทร", "password", "From:" ...) ใช้วัดว่า model พึ่งคำนำแค่ไหน (context ablation)
- `cases_it` เคสที่เขียนด้วยมือ ใช้รายงานผล"""),
    ("code", """DATA = 'data/synth'
TRAIN_ALL = load_jsonl(f'{DATA}/train.jsonl')
SETS = {s: load_jsonl(f'{DATA}/{s}.jsonl') for s in ['dev', 'test', 'test_nocue', 'cases_it'] if os.path.exists(f'{DATA}/{s}.jsonl')}
print('train', len(TRAIN_ALL), {s: len(d) for s, d in SETS.items()})"""),

    ("md", """## 4. Model: pretrained encoder + head ใหม่ และการเลือกชั้นที่ train

`AutoModelForTokenClassification` = encoder ที่ pretrain มาแล้ว + head ใหม่ (Dropout + Linear → 31 ป้าย BIO)
เทียบกับตัวอย่าง: `EfficientNet.from_pretrained` + เปลี่ยน `_fc`

ชื่อ parameter: `<prefix>.embeddings...`, `<prefix>.encoder.layer.0...11`, `classifier.weight` (head)

**Freeze / Unfreeze layer** (เหมือนตัวอย่าง: `for param in model.parameters(): param.requires_grad = False`)
- `freeze(model)` แช่แข็งทุกชั้น = `requires_grad = False` ไม่ถูกปรับน้ำหนักตอน train
- `unfreeze(model, which)` ปลดชั้นที่เลือกให้ train ได้ = `requires_grad = True`
- `set_trainable` ใช้ 2 ฟังก์ชันนี้ตาม `mode`
  - `feature`: freeze encoder ทั้งหมด unfreeze แค่ head (= feature extraction)
  - `top`: unfreeze head + encoder `top_k` ชั้นบน
  - `full`: unfreeze ทุกชั้น (ใช้ในการรันหลัก)"""),
    ("code", """LAYER_RE = re.compile(r'\\.encoder\\.layer\\.(\\d+)\\.')

def group_of(model, name):
    \"\"\"'head' / เลขชั้น encoder / -1 (embedding และส่วนอื่นของ encoder)\"\"\"
    if not name.startswith(model.base_model_prefix + '.'):
        return 'head'
    m = LAYER_RE.search(name)
    return int(m.group(1)) if m else -1


def freeze(model):
    \"\"\"แช่แข็งทุก parameter: ไม่คำนวณ gradient ไม่ถูกปรับตอน train\"\"\"
    for p in model.parameters():
        p.requires_grad = False


def unfreeze(model, which):
    \"\"\"ปลดแช่แข็ง parameter ที่ which(group) เป็นจริง (group = 'head' / เลขชั้น / -1)\"\"\"
    for n, p in model.named_parameters():
        if which(group_of(model, n)):
            p.requires_grad = True


def set_trainable(model, mode, top_k=4):
    L = model.config.num_hidden_layers
    freeze(model)                                               # 1) freeze ทั้ง model ก่อน
    unfreeze(model, lambda g: g == 'head')                      # 2) head ใหม่ต้อง train เสมอ
    if mode == 'top':
        unfreeze(model, lambda g: g != 'head' and g != -1 and g >= L - top_k)   # 3a) unfreeze top_k ชั้นบน
    elif mode == 'full':
        unfreeze(model, lambda g: True)                         # 3b) unfreeze ทุกชั้น
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f'[{mode}] train {n_tr / 1e6:.1f}M / {n_all / 1e6:.1f}M parameter ({100 * n_tr / n_all:.1f}%)')
    return n_tr


def make_optimizer(model, lr, lr_head, llrd, wd):
    \"\"\"AdamW แยกกลุ่ม: head ได้ lr_head, encoder ชั้น i ได้ lr * llrd^(L-1-i), embedding ได้ lr * llrd^L
    ไม่ใส่ weight decay ให้ bias และ LayerNorm\"\"\"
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
    return m, min(384, (m - 2) * 3 // 4)"""),

    ("md", """## 5. Training loop + ประเมินผล

แต่ละ run ทำ:
1. tokenize แล้วตัดเอกสารเป็นหน้าต่างซ้อนกัน
2. train ทีละ epoch (fp16, gradient accumulation, warmup + linear decay, clip gradient)
3. วัด dev ทุก epoch แล้วเก็บน้ำหนักของ epoch ที่ F1 สูงสุด
4. เลือก `o_bias` จาก dev คือค่าที่อัตราลืมปิดต่ำสุด โดย F1 ลดไม่เกิน 0.01
5. วัดผล dev / test / cases_it 3 โหมด
   - `ner`: model อย่างเดียว
   - `ner+prop`: บวกการกระจายชื่อทั้งฉบับ
   - `deploy`: บวก `o_bias` ที่เลือก ซึ่งเป็นค่าที่ใช้งานจริง
6. บันทึก `metrics.json`, `preds_*.jsonl`, และ `model/` (seed ที่เลือก) ลง Drive"""),
    ("code", """def run_preds(docs, lp, o_bias=0.0, prop=True):
    preds = decode(docs, lp, o_bias)
    return [propagate(d['text'], p) for d, p in zip(docs, preds)] if prop else preds


def train_one(key, seed, name=None, save=None, **over):
    cfg = {**CFG, **over}
    name = name or f"ft_{key}" + ('' if cfg['mode'] == 'full' else f"_{cfg['mode']}")
    run = f'{RUNS}/{name}_s{seed}'
    if os.path.exists(f'{run}/metrics.json'):
        print('ข้าม (เสร็จแล้ว):', run); return
    os.makedirs(run, exist_ok=True)
    base = ALIASES.get(key, key)
    print(f'\\n===== {name}  seed {seed}  ({base})')
    seed_all(seed)

    # --- ข้อมูล
    tok = AutoTokenizer.from_pretrained(base)
    max_len, stride = lengths(tok, base, cfg['max_len'])
    train_docs = TRAIN_ALL[:cfg['n_train']] if cfg['n_train'] else TRAIN_ALL
    feats = featurize(tok, train_docs, base, max_len, stride)
    gen = torch.Generator(); gen.manual_seed(seed)
    loader = DataLoader(feats, batch_size=cfg['batch'], shuffle=True, generator=gen,
                        collate_fn=DataCollatorForTokenClassification(tok), num_workers=2 if use_amp else 0)
    print(f'train {len(train_docs)} เอกสาร -> {len(feats)} หน้าต่าง (max_len {max_len}, stride {stride})')

    # --- model + optimizer
    model = AutoModelForTokenClassification.from_pretrained(
        base, num_labels=len(BIO), id2label=ID2LABEL, label2id=LABEL2ID, ignore_mismatched_sizes=True).to(device)
    n_tr = set_trainable(model, cfg['mode'], cfg['top_k'])
    opt = make_optimizer(model, cfg['lr'], cfg['lr_head'], cfg['llrd'], cfg['wd'])
    steps = math.ceil(len(loader) / cfg['accum']) * cfg['epochs']
    sched = get_linear_schedule_with_warmup(opt, int(cfg['warmup'] * steps), steps)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    crit = nn.CrossEntropyLoss(ignore_index=-100)
    dev = SETS['dev']

    # --- train
    hist, best, best_f1, best_ep, t0 = [], None, -1.0, 0, time.time()
    for ep in range(cfg['epochs']):
        model.train()
        if cfg['mode'] == 'feature':
            model.base_model.eval()
        tot, opt_steps = 0.0, 0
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
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()
            tot += loss.item()
        b = brief(score(dev, run_preds(dev, predict_logprobs(model, tok, dev, base, max_len, stride), prop=False),
                        by_bucket=False))
        hist.append({'epoch': ep + 1, 'loss': tot / len(loader), **{f'dev_{k}': v for k, v in b.items()}})
        print(f"Epoch [{ep + 1}/{cfg['epochs']}] loss {tot / len(loader):.4f} | dev F1 {b['f1']:.4f} "
              f"(P {b['p']:.3f} R {b['r']:.3f}) leak {b['entity_leak_rate']:.4f}  [{(time.time() - t0) / 60:.1f} นาที]")
        if b['f1'] > best_f1:
            best_f1, best_ep = b['f1'], ep + 1
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_sec = time.time() - t0
    model.load_state_dict(best)
    del best

    # --- เลือก o_bias จาก dev
    dev_lp = predict_logprobs(model, tok, dev, base, max_len, stride)
    sweep = {ob: brief(score(dev, run_preds(dev, dev_lp, ob), by_bucket=False)) for ob in O_BIASES}
    o_bias = min([ob for ob in O_BIASES if sweep[ob]['f1'] >= sweep[0.0]['f1'] - 0.01],
                 key=lambda ob: (sweep[ob]['entity_leak_rate'], ob))
    print(f'best epoch {best_ep}, o_bias ที่เลือก {o_bias}')

    # --- วัดผลทุกชุด
    results = {}
    for s, docs in SETS.items():
        t1 = time.time()
        lp = predict_logprobs(model, tok, docs, base, max_len, stride)
        sec = time.time() - t1
        p_ner, p_prop, p_dep = run_preds(docs, lp, prop=False), run_preds(docs, lp), run_preds(docs, lp, o_bias)
        results[s] = {'ner': score(docs, p_ner), 'ner+prop': score(docs, p_prop), 'deploy': score(docs, p_dep),
                      'predict_sec': sec, 'chars_per_sec': sum(len(d['text']) for d in docs) / sec,
                      'o_bias_sweep': {str(ob): {'ner': brief(score(docs, run_preds(docs, lp, ob, False), by_bucket=False)),
                                                 'ner+prop': brief(score(docs, run_preds(docs, lp, ob), by_bucket=False))}
                                       for ob in O_BIASES}}
        with open(f'{run}/preds_{s}.jsonl', 'w', encoding='utf-8') as f:
            for d, a, b_, c in zip(docs, p_ner, p_prop, p_dep):
                f.write(json.dumps({'id': d['id'], 'ner': a, 'ner+prop': b_, 'deploy': c}, ensure_ascii=False) + '\\n')
        for k in ('ner', 'deploy'):
            x = brief(results[s][k])
            print(f"[{s}:{k}] F1 {x['f1']:.4f}  P {x['p']:.4f}  R {x['r']:.4f}  leak {x['entity_leak_rate']:.4f}  "
                  f"trap {x['trap_hit']:.4f}")

    meta = {'base_model': base, 'name': name, 'seed': seed, 'cfg': cfg, 'max_len': max_len, 'stride': stride,
            'train_docs': len(train_docs), 'train_windows': len(feats), 'train_sec': train_sec,
            'best_epoch': best_ep, 'o_bias': o_bias, 'trainable_params': n_tr, 'history': hist,
            'gpu': torch.cuda.get_device_name(0) if use_amp else None, 'torch': torch.__version__}
    # บันทึก model ก่อน metrics.json: ถ้าหลุดระหว่างบันทึก รันใหม่จะไม่ข้าม run นี้ (metrics.json = เครื่องหมายว่าเสร็จครบ)
    if save if save is not None else seed == SAVE_SEED:
        model.save_pretrained(f'{run}/model'); tok.save_pretrained(f'{run}/model')
        with open(f'{run}/model/piiredact.json', 'w') as f:
            json.dump({'base_model': base, 'max_len': max_len, 'stride': stride, 'o_bias': o_bias, 'labels': BIO}, f)
        print('บันทึก model:', f'{run}/model')
    with open(f'{run}/metrics.json', 'w', encoding='utf-8') as f:
        json.dump({'meta': meta, 'results': results}, f, ensure_ascii=False, indent=1)
    del model, opt
    torch.cuda.empty_cache()
    print(f'[done] {run}  train {train_sec / 60:.1f} นาที')"""),

    ("md", "## 6. Fine-tune 3 encoder × 3 seed"),
    ("code", """for m in MODELS:
    for s in SEEDS:
        train_one(m, s)"""),

    ("md", """## 7. สรุปผล (mean ± sd ข้าม seed)

`deploy` คือผลที่ใช้งานจริง (model + กระจายชื่อ + o_bias ที่เลือกจาก dev) ใช้ตัวนี้เทียบ baseline"""),
    ("code", """for st in ['test', 'test_nocue', 'cases_it']:
    for mode in ['ner', 'deploy']:
        !python ner/summarize.py "{RUNS}" --set {st} --mode {mode}"""),
    ("code", """import matplotlib.pyplot as plt
import pandas as pd

def load_runs(prefix='ft_'):
    out = {}
    for d in sorted(os.listdir(RUNS)):
        p = f'{RUNS}/{d}/metrics.json'
        if d.startswith(prefix) and os.path.exists(p):
            out[d] = json.load(open(p, encoding='utf-8'))
    return out

R = load_runs()
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for d, r in R.items():
    if not d.endswith('_s1') or r['meta']['cfg']['mode'] != 'full':
        continue
    h = r['meta']['history']; ep = [x['epoch'] for x in h]
    ax[0].plot(ep, [x['loss'] for x in h], marker='o', label=d)
    ax[1].plot(ep, [x['dev_f1'] for x in h], marker='o', label=d)
    ax[2].plot(ep, [x['dev_entity_leak_rate'] for x in h], marker='o', label=d)
for a, t in zip(ax, ['Train loss', 'Dev F1 (higher = better)', 'Dev entity leak (lower = better)']):
    a.set_title(t); a.set_xlabel('epoch'); a.grid(alpha=.3); a.legend(fontsize=8)
plt.tight_layout(); plt.show()

rows = []
for d, r in R.items():
    for st in ['test', 'test_nocue', 'cases_it']:
        if st in r['results']:
            x = brief(r['results'][st]['deploy'])
            rows.append({'run': d, 'set': st, 'F1': x['f1'], 'leak': x['entity_leak_rate'], 'trap': x['trap_hit'],
                         'best_epoch': r['meta']['best_epoch'], 'o_bias': r['meta']['o_bias'],
                         'train_min': r['meta']['train_sec'] / 60})
df = pd.DataFrame(rows)
df['model'] = df['run'].str.replace(r'_s\\d+$', '', regex=True)
df.groupby(['set', 'model'])[['F1', 'leak', 'trap', 'train_min']].agg(['mean', 'std']).round(4)"""),

    ("md", """## 8. ใช้ model ที่ train แล้ว: ทำนายและปิดข้อมูล

โหลดจาก Drive แบบเดียวกับที่ webapp จะโหลด (`AutoModelForTokenClassification.from_pretrained(<โฟลเดอร์ model>)`)
`piiredact.json` เก็บ model ตั้งต้น ความยาวหน้าต่าง และ `o_bias` ที่เลือกไว้"""),
    ("code", """USE = f'{RUNS}/ft_xlmr_s1/model'      # เปลี่ยนเป็นตัวที่ดีที่สุดจากข้อ 7
info = json.load(open(f'{USE}/piiredact.json'))
tok_u = AutoTokenizer.from_pretrained(USE)
model_u = AutoModelForTokenClassification.from_pretrained(USE).to(device).eval()


def predict_text(text, o_bias=None):
    doc = {'text': text}
    lp = predict_logprobs(model_u, tok_u, [doc], info['base_model'], info['max_len'], info['stride'])
    return run_preds([doc], lp, info['o_bias'] if o_bias is None else o_bias)[0]


def redact(text, spans):
    out, last = [], 0
    for s, e, t in sorted(spans):
        if s >= last:
            out += [text[last:s], f'[{t}]']; last = e
    return ''.join(out + [text[last:]])


sample = '''เรียน คุณสมชาย ใจดี ผู้จัดการฝ่ายไอที บริษัท ทดสอบสมมติ จำกัด (มหาชน)

ตามที่ได้หารือกับคุณสมชายเมื่อวันที่ 3 พ.ย. 2569 ทีมงานขอเสนอราคาโครงการ Project Phoenix รวม 1,250,000 บาท
ติดต่อ somchai.j@testcorp.co.th โทร 081-234-5678
Server: app01.testcorp.local (10.20.30.40)  user: admin  password: P@ssw0rd!2026
ระบบใช้ Microsoft SQL Server 2022 และออกแบบตามมาตรฐาน ISO/IEC 27001'''
pred = predict_text(sample)
print(redact(sample, pred))"""),
    ("code", """from IPython.display import HTML, display

PALETTE = ['#ffd6a5', '#caffbf', '#9bf6ff', '#bdb2ff', '#ffc6ff', '#fdffb6', '#a0c4ff', '#ffadad',
           '#d0f4de', '#e4c1f9', '#fcf6bd', '#a9def9', '#f1c0e8', '#cfbaf0', '#b9fbc0']
COLOR = {t: PALETTE[i % len(PALETTE)] for i, t in enumerate(TYPES)}


def render(text, spans, title, missed=()):
    missed = {(s, e) for s, e, *_ in missed}
    out, last = [], 0
    for s, e, t, *_ in sorted(spans):
        if s < last:
            continue
        border = 'border:2px solid #d00;' if (s, e) in missed else ''
        out.append(html.escape(text[last:s]))
        out.append(f'<span title="{t}" style="background:{COLOR.get(t, "#eee")};{border}padding:0 2px;border-radius:3px">'
                   f'{html.escape(text[s:e])}<sub style="font-size:9px;color:#555"> {t}</sub></span>')
        last = e
    out.append(html.escape(text[last:]))
    return (f'<div style="flex:1;min-width:320px"><b>{title}</b><div style="white-space:pre-wrap;font-size:13px;'
            f'background:#fff;color:#111;padding:8px;border:1px solid #ccc;border-radius:6px">{"".join(out)}</div></div>')


def compare(doc, o_bias=None):
    g = [(s, e, t) for s, e, t, *_ in doc['spans'] if t in TYPES]
    p = predict_text(doc['text'], o_bias)
    miss = [x for x in g if not any(ps <= x[0] and x[1] <= pe for ps, pe, _ in p)]
    display(HTML('<div style="display:flex;gap:12px;flex-wrap:wrap">'
                 + render(doc['text'], g, 'เฉลย (gold)  ขอบแดง = ลืมปิด', miss)
                 + render(doc['text'], p, f'model ทำนาย  (ลืมปิด {len(miss)} จาก {len(g)})') + '</div>'))


display(HTML(render(sample, pred, 'ข้อความตัวอย่าง')))
compare(SETS['test'][0])
compare(SETS['cases_it'][0])"""),

    ("md", """## 9. Ablation: feature extraction / fine-tune ชั้นบน / full (เทียบแบบฝึกหัดข้อ 3 ของอาจารย์)

ใช้ encoder ที่ดีที่สุด seed 1 (full = ผลจากข้อ 6) ใช้เวลาเพิ่มประมาณ 30–40 นาที
ใช้ตอบในเปเปอร์ว่าทำไมต้อง fine-tune ทั้ง encoder"""),
    ("code", """BEST = 'xlmr'   # แก้ตามผลข้อ 7
train_one(BEST, 1, mode='feature', lr_head=1e-3, save=False)
train_one(BEST, 1, mode='top', top_k=4, save=False)

R = load_runs(f'ft_{BEST}')
rows = []
for d, r in R.items():
    if not d.endswith('_s1'):
        continue
    x = brief(r['results']['test']['deploy'])
    rows.append({'แบบ': r['meta']['cfg']['mode'], 'parameter ที่ train (M)': round(r['meta']['trainable_params'] / 1e6, 1),
                 'train (นาที)': round(r['meta']['train_sec'] / 60, 1), 'Test F1': round(x['f1'], 4),
                 'Test leak': round(x['entity_leak_rate'], 4), 'trap': round(x['trap_hit'], 4)})
pd.DataFrame(rows)"""),

    ("md", """## 10. นำ model กลับมาใช้บนเครื่อง

model อยู่ที่ `MyDrive/PIIRedact/runs_v2/ft_<model>_s1/model/` ดาวน์โหลดทั้งโฟลเดอร์จาก Google Drive มาวางในโปรเจกต์ (เช่น `models/ft_xlmr/`)
แล้วทดสอบกับเอกสารจริง**บนเครื่องเท่านั้น**

โหลดด้วย `AutoModelForTokenClassification.from_pretrained('models/ft_xlmr')` แล้วใช้ `predict_logprobs` และ `o_bias` จาก `piiredact.json`"""),
]


if __name__ == "__main__":
    write(CELLS, "colab_finetune.ipynb")
