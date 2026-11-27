"""สร้าง ner/colab_finetune_tutorial.ipynb: fine-tune NER ทีละขั้นแบบเดียวกับตัวอย่าง EfficientNet ของอาจารย์

เขียน loop เองด้วย PyTorch (ไม่ใช้ HF Trainer) เพื่อให้เห็นทุกขั้น แล้วเทียบ 3 แบบ:
feature extraction (freeze encoder ทั้งหมด) / fine-tune เฉพาะชั้นบน / full fine-tune

ใช้:  .venv/Scripts/python ner/make_tutorial.py
ชนิดเซลล์ "code-colab" = ใช้เฉพาะบน Colab (ข้ามตอนทดสอบบนเครื่องด้วย ner/test_tutorial.py)
"""
from make_notebook import write

CELLS = [
    ("md", """# Fine-tuning WangchanBERTa สำหรับหาข้อมูลอ่อนไหว (NER) ทีละขั้น

notebook นี้ทำตามโครงของตัวอย่าง *Fine-Tuning EfficientNet* แต่เปลี่ยนจากจำแนกรูปอาหารเป็นหาข้อมูลอ่อนไหวในเอกสาร IT

| ตัวอย่าง EfficientNet | notebook นี้ |
|---|---|
| รูป 1 รูป → 1 คลาส (image classification) | เอกสาร 1 ฉบับ → ป้ายต่อ token (token classification / NER) |
| `transforms` (resize, normalize) | tokenizer + ตัดเอกสารยาวเป็นหน้าต่างซ้อนกัน |
| `EfficientNet.from_pretrained('efficientnet-b0')` | `AutoModel.from_pretrained('wangchanberta')` |
| `_blocks.13-15` (MBConv blocks) | `encoder.layer.8-11` (Transformer layers) |
| head ใหม่ `_fc` | head ใหม่ `Linear(768 → 31 ป้าย)` |
| Accuracy | F1 ระดับ entity + **อัตราการรั่ว** (ชื่อที่ลืมปิด) |

ข้อ 9 เทียบ **feature extraction / fine-tune ชั้นบน / full fine-tune** แบบเดียวกับแบบฝึกหัดข้อ 3 ของอาจารย์

ใช้ข้อมูลสังเคราะห์ 2,000 ฉบับ ใช้เวลาประมาณ 15–20 นาทีบน T4 (การทดลองจริงใน `colab_train.ipynb` ใช้ 10,000 ฉบับ และใช้ HF Trainer ซึ่งเท่ากับแบบ full ในที่นี้)

**ห้ามอัปโหลดเอกสารจริงขึ้น Colab** ใช้เฉพาะข้อมูลสังเคราะห์"""),

    ("md", "## 1. ติดตั้งไลบรารีและเตรียมข้อมูล (เหมือน `colab_train.ipynb` ข้อ 2–3)"),
    ("code-colab", """from google.colab import drive
drive.mount('/content/drive')
ZIP = '/content/drive/MyDrive/PIIRedact/piiredact_colab.zip'
!rm -rf /content/work && mkdir -p /content/work && unzip -q -o "{ZIP}" -d /content/work
%cd /content/work
!pip install -q "transformers==5.22.2" "accelerate==1.15.0" sentencepiece protobuf"""),

    ("md", "## 2. Import"),
    ("code", """import sys, time, random, html
sys.path.insert(0, 'ner')          # โมดูลของโปรเจกต์: ป้าย, การตัดหน้าต่าง, ตัววัด
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel, DataCollatorForTokenClassification, get_linear_schedule_with_warmup
from transformers.modeling_outputs import TokenClassifierOutput

from labels import BIO, TYPES, ID2LABEL        # 15 ประเภท -> 31 ป้าย BIO (O, B-PERSON, I-PERSON, ...)
from train import load_jsonl, featurize, predict_logprobs, decode
from postprocess import propagate
from score import score"""),

    ("md", "## 3. ตั้งค่าอุปกรณ์"),
    ("code", """device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"     # fp16 บน GPU: เร็วขึ้นราว 2 เท่า ใช้หน่วยความจำน้อยลง
print(device, torch.cuda.get_device_name(0) if use_amp else "")

def seed_all(s):
    random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)"""),

    ("md", """## 4. เตรียมข้อมูลและโหลด dataset

ต่างจากรูปภาพตรงที่ข้อความต้องผ่าน **tokenizer** (เทียบได้กับ `transforms`)
1. ตระกูล WangchanBERTa แปลงเป็นตัวพิมพ์เล็กและแทนช่องว่างด้วย `<_>` (ทำให้ใน `featurize` อัตโนมัติ)
2. ตัดคำเป็น sub-word แล้วให้แต่ละ token ได้ป้ายตามตำแหน่งตัวอักษร (`B-` = ต้น entity, `I-` = ต่อ, `O` = ไม่ใช่)
3. เอกสารยาวเกิน 510 token ตัดเป็นหน้าต่างซ้อนกัน (เทียบได้กับ `Resize` ที่ทำให้ input ขนาดพอดี model)"""),
    ("code", """BASE = 'airesearch/wangchanberta-base-att-spm-uncased'
N_TRAIN, N_DEV, N_TEST = 2000, 300, 300
MAX_LEN, STRIDE = 510, 381          # ค่าเดียวกับที่ train.py คำนวณให้ WangchanBERTa
BATCH = 8
EPOCHS = 3

tok = AutoTokenizer.from_pretrained(BASE)
train_docs = load_jsonl('data/synth/train.jsonl', N_TRAIN)
dev_docs = load_jsonl('data/synth/dev.jsonl', N_DEV)
test_docs = load_jsonl('data/synth/test.jsonl', N_TEST)    # แม่แบบและชื่อคนไม่ซ้ำกับ train

train_feats = featurize(tok, train_docs, BASE, MAX_LEN, STRIDE)
collate = DataCollatorForTokenClassification(tok)           # เติม padding ให้ทุกหน้าต่างใน batch ยาวเท่ากัน
train_loader = DataLoader(train_feats, batch_size=BATCH, shuffle=True, collate_fn=collate)
print(f'train {len(train_docs)} เอกสาร -> {len(train_feats)} หน้าต่าง, {len(train_loader)} batch ต่อ epoch')"""),
    ("code", """# ดูตัวอย่าง: ข้อความ -> token -> ป้าย
d = train_docs[0]
print(d['text'][:300], '...\\n')
f = train_feats[0]
for i, l in list(zip(f['input_ids'], f['labels']))[1:60]:
    lab = ID2LABEL.get(l, "-")
    if lab != 'O':
        print(f'{tok.convert_ids_to_tokens(i):>20s}  {lab}')"""),

    ("md", """## 5. โหลด pretrained encoder และใส่ head ใหม่

`AutoModel` ให้เฉพาะตัว encoder (เทียบกับ EfficientNet ที่ตัด `_fc` ออก) ส่วน output เป็นเวกเตอร์ 768 มิติต่อ token
เราใส่ head ใหม่ที่แปลงเวกเตอร์นั้นเป็นคะแนน 31 ป้าย

head เป็น Linear ชั้นเดียว (มาตรฐานของงาน NER) แทน MLP แบบตัวอย่าง เพราะ encoder ให้ feature ที่ดีพออยู่แล้ว ลองเปลี่ยนเป็น MLP ได้ที่ `HEAD = 'mlp'`"""),
    ("code", """HEAD = 'linear'   # หรือ 'mlp'

class NerModel(nn.Module):
    def __init__(self, base, num_labels, head=HEAD):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(base)
        h = self.backbone.config.hidden_size
        if head == 'mlp':
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, 256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, num_labels))
        else:
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, num_labels))

    def forward(self, input_ids, attention_mask=None, **kw):
        x = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # [batch, token, 768]
        return TokenClassifierOutput(logits=self.head(x))                                        # [batch, token, 31]"""),
    ("md", """### ชื่อ parameter (เทียบกับ `_blocks.N` ของ EfficientNet)

```
embeddings.word_embeddings.weight          <- ตาราง embedding ของคำ
encoder.layer.0.attention.self.query.weight
...
encoder.layer.11.output.dense.weight       <- Transformer ชั้นบนสุด (มี 12 ชั้น: 0-11)
head.1.weight                              <- head ใหม่ของเรา
```
ชั้นล่างเรียนรู้รูปคำและไวยากรณ์ทั่วไป ชั้นบนเรียนรู้ความหมายตามบริบท จึงเลือก unfreeze ชั้นบนก่อนเหมือนตัวอย่าง"""),
    ("code", """def set_trainable(model, mode, top_k=4):
    \"\"\"mode: 'feature' = freeze encoder ทั้งหมด (train แค่ head)
             'top'     = unfreeze เฉพาะ top_k ชั้นบน (เหมือนตัวอย่างที่ unfreeze _blocks.13-15)
             'full'    = unfreeze ทั้งหมด\"\"\"
    n = model.backbone.config.num_hidden_layers
    top = tuple(f'encoder.layer.{i}.' for i in range(n - top_k, n))
    for name, p in model.backbone.named_parameters():
        p.requires_grad = mode == 'full' or (mode == 'top' and name.startswith(top))
    for p in model.head.parameters():
        p.requires_grad = True
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f'[{mode}] train {n_train / 1e6:.2f}M / {n_all / 1e6:.1f}M parameter ({100 * n_train / n_all:.1f}%)')
    return n_train"""),

    ("md", """## 6. Loss และ optimizer

- `CrossEntropyLoss(ignore_index=-100)` ไม่นับ token พิเศษ (`<s>`, `</s>`, padding)
- learning rate แยกสองกลุ่มเหมือนตัวอย่าง: encoder ต่ำ (3e-5) เพื่อไม่ให้ลืมความรู้เดิม head สูงกว่า (5e-4) เพราะเริ่มจากสุ่ม
- เพิ่ม **warmup + linear decay** ซึ่งเป็นมาตรฐานของ Transformer (ถ้าใช้ lr คงที่ ช่วงแรก gradient จาก head ที่สุ่มจะไปทำลาย encoder)"""),
    ("code", """criterion = nn.CrossEntropyLoss(ignore_index=-100)

def make_optimizer(model, lr_backbone=3e-5, lr_head=5e-4, wd=0.01):
    groups = [{'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': lr_backbone},
              {'params': list(model.head.parameters()), 'lr': lr_head}]
    return torch.optim.AdamW([g for g in groups if g['params']], weight_decay=wd)"""),

    ("md", """## 7. Training loop

ต่างจากตัวอย่างสองจุด
1. **ไม่ใช้ accuracy รวม** เพราะ token ราว 90% เป็น `O` model ที่ตอบ `O` ทุกตัวก็ได้ accuracy 90% ระหว่าง train จึงดู accuracy เฉพาะ token ที่เป็น entity
2. **validation วัดระดับเอกสาร** ด้วยตัววัดเดียวกับเปเปอร์: F1 ของช่วง entity และ *entity leak* = สัดส่วนชื่อ/เลข/รหัสที่มีอย่างน้อยหนึ่งจุดในเอกสารไม่ถูกปิด (ต่ำ = ดี)"""),
    ("code", """def evaluate(model, docs, o_bias=0.0, prop=False):
    lp = predict_logprobs(model, tok, docs, BASE, MAX_LEN, STRIDE)   # ทำนายทั้งเอกสาร (หน้าต่างซ้อนกัน)
    preds = decode(docs, lp, o_bias)
    if prop:
        preds = [propagate(d['text'], p) for d, p in zip(docs, preds)]
    return score(docs, preds, by_bucket=False), preds


def train_model(model, mode, epochs=EPOCHS, lr_backbone=3e-5, lr_head=5e-4):
    n_train = set_trainable(model, mode)
    optimizer = make_optimizer(model, lr_backbone, lr_head)
    total = epochs * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total), total)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    history, t0 = [], time.time()

    for epoch in range(epochs):
        # Training phase
        model.train()
        if mode == 'feature':
            model.backbone.eval()           # encoder ถูก freeze: ปิด dropout ของมันด้วย
        running_loss, correct, total_ent = 0.0, 0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch['labels']

            # Forward pass (fp16)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(batch['input_ids'], batch['attention_mask']).logits
            loss = criterion(logits.float().view(-1, logits.size(-1)), labels.view(-1))

            # Backward pass and optimization
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()
            ent = (labels != -100) & (labels != 0)          # token ที่เป็น entity จริง
            correct += (logits.argmax(-1)[ent] == labels[ent]).sum().item()
            total_ent += ent.sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = 100.0 * correct / max(total_ent, 1)

        # Validation phase
        sc, _ = evaluate(model, dev_docs)
        m, leak = sc['strict']['micro'], sc['redaction']['entity_leak_rate']
        history.append({'epoch': epoch + 1, 'loss': train_loss, 'train_ent_acc': train_acc,
                        'dev_f1': m['f1'], 'dev_leak': leak})
        print(f'Epoch [{epoch + 1}/{epochs}], Loss: {train_loss:.4f}, Train entity-token acc: {train_acc:.2f}%'
              f'  |  Dev F1: {m["f1"]:.4f} (P {m["p"]:.3f} R {m["r"]:.3f}), entity leak: {leak:.3f}'
              f'  [{(time.time() - t0) / 60:.1f} min]')
    return {'history': history, 'train_min': (time.time() - t0) / 60, 'trainable': n_train}"""),

    ("md", """## 8. Train ทีละแบบ

| แบบ | train อะไร | lr |
|---|---|---|
| `feature` (feature extraction) | head อย่างเดียว | head 1e-3 (ต้องสูงกว่าเพราะมีแค่ head ที่ขยับได้) |
| `top` | 4 ชั้นบน + head | encoder 3e-5, head 5e-4 |
| `full` | ทั้งหมด | encoder 3e-5, head 5e-4 |

ทุกแบบใช้ seed และข้อมูลเดียวกัน จึงเทียบกันได้ตรง ๆ ใช้เวลาประมาณ 2–6 นาทีต่อแบบบน T4"""),
    ("code", """SETUPS = {
    'feature': dict(lr_head=1e-3),
    'top':     dict(lr_backbone=3e-5, lr_head=5e-4),
    'full':    dict(lr_backbone=3e-5, lr_head=5e-4),
}
runs = {}
for mode, hp in SETUPS.items():
    print(f'\\n===== {mode} =====')
    seed_all(1)
    model = NerModel(BASE, len(BIO)).to(device)
    runs[mode] = train_model(model, mode, **hp)
    test_sc, _ = evaluate(model, test_docs)
    runs[mode]['test'] = test_sc
    if mode != 'full':                       # เก็บแบบ full ไว้ใช้ทำนายในข้อ 10–11
        del model
        torch.cuda.empty_cache()"""),

    ("md", """## 9. เปรียบเทียบ feature extraction / fine-tune ชั้นบน / full fine-tune (ชุด test)"""),
    ("code", """import pandas as pd
rows = []
for mode, r in runs.items():
    t = r['test']
    rows.append({'แบบ': mode,
                 'parameter ที่ train (M)': round(r['trainable'] / 1e6, 2),
                 'เวลา train (นาที)': round(r['train_min'], 1),
                 'Dev F1': round(r['history'][-1]['dev_f1'], 4),
                 'Test F1': round(t['strict']['micro']['f1'], 4),
                 'Test recall': round(t['strict']['micro']['r'], 4),
                 'Entity leak (ต่ำ=ดี)': round(t['redaction']['entity_leak_rate'], 4),
                 'ปิดผิดตัวหลอก (ต่ำ=ดี)': round(t['traps']['hit_rate'], 4)})
pd.DataFrame(rows)"""),
    ("code", """import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for mode, r in runs.items():
    ep = [h['epoch'] for h in r['history']]
    ax[0].plot(ep, [h['loss'] for h in r['history']], marker='o', label=mode)
    ax[1].plot(ep, [h['dev_f1'] for h in r['history']], marker='o', label=mode)
    ax[2].plot(ep, [h['dev_leak'] for h in r['history']], marker='o', label=mode)
for a, t in zip(ax, ['Train loss', 'Dev F1 (higher = better)', 'Dev entity leak (lower = better)']):
    a.set_title(t); a.set_xlabel('epoch'); a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.show()"""),
    ("md", """**อ่านผล**
- **Feature extraction** train เร็วสุด แต่ผลต่ำสุด encoder ที่ฝึกจากข่าวและเว็บไม่เคยเห็นงานแบบ "ชื่อนี้เป็นลูกค้า ชื่อนั้นเป็นผู้ผลิตซอฟต์แวร์" ถ้าไม่ปรับ encoder เลย head ชั้นเดียวแยกความต่างนี้ไม่ได้
- **Top-4** ได้ผลส่วนใหญ่ของ full โดย train parameter ราวหนึ่งในสาม
- **Full fine-tune** ดีสุด เป็นแบบที่ใช้ในการทดลองหลัก (`train.py`)

งานนี้ต่างจากรูปอาหารตรงที่ "ความหมายตามบริบท" สำคัญมาก จึงได้ประโยชน์จากการปรับ encoder มากกว่า
(ตัวเลขจริงขึ้นกับรอบที่รัน ให้ดูจากตารางด้านบน)"""),

    ("md", """## 10. Predict task: ทำนายข้อความใหม่แล้วปิดข้อมูล

ใช้ model แบบ full ขั้นตอนเหมือนตอนใช้งานจริง
1. ตัดหน้าต่างซ้อนกันแล้วทำนาย
2. `o_bias` > 0 เอนไปทางปิดมากขึ้น (ยอมปิดเกินเพื่อลดการรั่ว)
3. `propagate` เจอชื่อที่ไหนก็ปิดทุกที่ที่ชื่อนั้นซ้ำในเอกสาร"""),
    ("code", """def predict_text(model, text, o_bias=1.0, use_prop=True):
    doc = {'text': text}
    lp = predict_logprobs(model, tok, [doc], BASE, MAX_LEN, STRIDE)
    spans = decode([doc], lp, o_bias)[0]
    return propagate(text, spans) if use_prop else spans


def redact(text, spans):
    out, last = [], 0
    for s, e, t in sorted(spans):
        if s < last:
            continue
        out += [text[last:s], f'[{t}]']
        last = e
    return ''.join(out + [text[last:]])


# ข้อความสมมติ (ชื่อ เบอร์ IP รหัสผ่าน ทั้งหมดแต่งขึ้น)
sample = '''เรียน คุณสมชาย ใจดี ผู้จัดการฝ่ายไอที บริษัท ทดสอบสมมติ จำกัด (มหาชน)

ตามที่ได้หารือกับคุณสมชายเมื่อวันที่ 3 พ.ย. 2569 ทีมงานขอเสนอราคาโครงการ Project Phoenix รวม 1,250,000 บาท
ติดต่อ somchai.j@testcorp.co.th โทร 081-234-5678
Server: app01.testcorp.local (10.20.30.40)  user: admin  password: P@ssw0rd!2026
ระบบใช้ Microsoft SQL Server 2022 และออกแบบตามมาตรฐาน ISO/IEC 27001'''

pred = predict_text(model, sample)
print(redact(sample, pred))"""),

    ("md", """## 11. Visualization: ระบายสีสิ่งที่ model เจอ

เทียบเฉลย (gold) กับผลทำนายบนเอกสาร test แต่ละสีคือหนึ่งประเภท ขอบแดงคือ entity ในเฉลยที่ model พลาด (รั่ว)"""),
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


def compare(doc, model, o_bias=1.0):
    g = [(s, e, t) for s, e, t, *_ in doc['spans'] if t in TYPES]
    p = predict_text(model, doc['text'], o_bias)
    covered = lambda s, e: any(ps <= s and e <= pe for ps, pe, _ in p)
    miss = [x for x in g if not covered(x[0], x[1])]
    display(HTML('<div style="display:flex;gap:12px;flex-wrap:wrap">'
                 + render(doc['text'], g, 'เฉลย (gold)', miss)
                 + render(doc['text'], p, f'model ทำนาย  (พลาด {len(miss)} จาก {len(g)})') + '</div>'))


display(HTML(render(sample, pred, 'ข้อความตัวอย่าง')))
compare(test_docs[0], model)"""),
    ("code", """# ลองเอกสารอื่น / ลองเปลี่ยน o_bias (0 = ปกติ, 3 = ปิดเยอะขึ้น)
compare(test_docs[5], model, o_bias=0.0)
compare(test_docs[5], model, o_bias=3.0)"""),

    ("md", """## แบบฝึกหัดต่อยอด
1. เปลี่ยน `top_k` ใน `set_trainable` (เช่น 2, 6, 8) แล้ววาดกราฟ F1 เทียบจำนวน parameter ที่ train
2. เปลี่ยน `HEAD = 'mlp'` เทียบกับ linear
3. เปลี่ยน `BASE` เป็น `FacebookAI/xlm-roberta-base` (`MAX_LEN, STRIDE` ใช้ค่าเดิมได้)
4. เพิ่ม `N_TRAIN` เป็น 5000 ดูว่าช่องว่างระหว่าง feature extraction กับ full แคบลงหรือไม่"""),
]


if __name__ == "__main__":
    write(CELLS, "colab_finetune_tutorial.ipynb")
