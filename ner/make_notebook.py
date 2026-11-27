"""สร้าง ner/colab_train.ipynb (เขียนเป็นสคริปต์เพื่อให้แก้และตรวจได้ง่ายกว่าแก้ JSON ตรง ๆ)

ใช้:  .venv/Scripts/python ner/make_notebook.py
"""
import json
from pathlib import Path

CELLS = [
    ("md", """# PIIRedact: fine-tune NER บน Colab

ก่อนเริ่ม:
1. บนเครื่อง รัน `.venv/Scripts/python ner/pack_colab.py` ได้ไฟล์ `dist/piiredact_colab.zip`
2. อัปโหลด zip ไปที่ Google Drive โฟลเดอร์ `MyDrive/PIIRedact/`
3. เมนู **Runtime > Change runtime type > T4 GPU** (หรือ L4/A100 ถ้ามี Colab Pro)
4. (ไม่บังคับ) ใส่ Hugging Face token ที่ 🔑 Secrets ชื่อ `HF_TOKEN` แล้วเปิดสิทธิ์ให้ notebook นี้

**ห้ามอัปโหลดเอกสารจริงหรือป้ายที่ได้จากเอกสารจริงขึ้น Colab** ใช้เฉพาะข้อมูลสังเคราะห์/สาธารณะ

ผลทุก run บันทึกลง Drive ทันทีที่ run จบ ถ้าหลุดกลางทาง รันเซลล์เดิมซ้ำได้ run ที่เสร็จแล้วจะถูกข้าม"""),
    ("md", "## 1. ตรวจ GPU"),
    ("code", "!nvidia-smi"),
    ("md", "## 2. เชื่อม Google Drive และแตกไฟล์"),
    ("code", """from google.colab import drive
drive.mount('/content/drive')

import os
ROOT = '/content/drive/MyDrive/PIIRedact'   # แก้ถ้าใช้โฟลเดอร์อื่น
RUNS = f'{ROOT}/runs'
ZIP = f'{ROOT}/piiredact_colab.zip'
assert os.path.exists(ZIP), f'ไม่พบ {ZIP}  อัปโหลด dist/piiredact_colab.zip ขึ้น Drive ก่อน'
os.makedirs(RUNS, exist_ok=True)"""),
    ("code", """!rm -rf /content/work && mkdir -p /content/work && unzip -q -o "{ZIP}" -d /content/work
%cd /content/work
!ls ner data/synth && wc -l data/synth/*.jsonl"""),
    ("md", "## 3. ติดตั้งไลบรารี (รุ่นเดียวกับที่ทดสอบบนเครื่อง)"),
    ("code", """!pip install -q "transformers==5.22.2" "accelerate==1.15.0" sentencepiece protobuf
import torch, transformers
print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))"""),
    ("code", """# Hugging Face token (ไม่บังคับ: model ทั้งหมดเป็นแบบสาธารณะ แต่มี token แล้วดาวน์โหลดได้เร็วและไม่โดนจำกัด)
try:
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
    print('ใช้ HF_TOKEN จาก Secrets')
except Exception as e:
    print('ไม่ใช้ token:', type(e).__name__)"""),
    ("md", "## 4. ทดสอบสั้น (~3 นาที) ให้แน่ใจว่าทุกอย่างทำงานก่อนรันจริง"),
    ("code", """!python ner/train.py --model wangchanberta --out /content/smoke --limit 200 --epochs 1
!python ner/summarize.py /content/smoke --set dev"""),
    ("md", """## 5. การทดลองหลัก: 4 encoder × 3 seed (train 10,000 เอกสาร)

ประมาณ 20-40 นาทีต่อ run บน T4 (WangchanBERTa เร็วสุด, mDeBERTa ช้าสุด) รวม 12 run
เก็บ model ไว้เฉพาะ seed 1 (ต่อ model ประมาณ 0.4-1.1 GB บน Drive)"""),
    ("code", """MODELS = ['wangchanberta', 'phayathaibert', 'xlmr', 'mdeberta']
SEEDS = [1, 2, 3]
SAVE_MODELS = True

def run(model, seed, extra='', name=None, keep=True):
    name = name or model
    if os.path.exists(f'{RUNS}/{name}_s{seed}/metrics.json'):
        print('ข้าม (เสร็จแล้ว):', name, seed); return
    save = '--save-model' if (SAVE_MODELS and keep and seed == 1) else ''
    !python ner/train.py --model {model} --name {name} --seed {seed} --out "{RUNS}" {save} {extra}

for m in MODELS:
    for s in SEEDS:
        run(m, s)"""),
    ("code", """!python ner/summarize.py "{RUNS}" --set test
!python ner/summarize.py "{RUNS}" --set test --mode ner+prop
!python ner/summarize.py "{RUNS}" --set cases_it --mode ner+prop"""),
    ("md", """## 6. Learning curve: ข้อมูลเท่าไรถึงพอ

ใช้ encoder ที่ดีที่สุดจากข้อ 5 (แก้ `BEST`) train ด้วย 1,000 / 2,500 / 5,000 เอกสาร (10,000 = ผลข้อ 5)"""),
    ("code", """BEST = 'xlmr'   # แก้ตามผลข้อ 5
for n in [1000, 2500, 5000]:
    for s in SEEDS:
        run(BEST, s, extra=f'--train-limit {n}', name=f'{BEST}_n{n}', keep=False)"""),
    ("md", """## 7. Transfer learning แบบสองต่อ

เริ่มจาก model ที่ fine-tune NER ไทยมาแล้ว แทนการเริ่มจาก pretrained เปล่า
(เทียบกับ phayathaibert / wangchanberta ในข้อ 5)"""),
    ("code", """for m in ['phayathaibert-thainer', 'duckerpii']:
    for s in SEEDS:
        run(m, s, keep=False)"""),
    ("md", "## 8. สรุปผลทั้งหมด"),
    ("code", """for st in ['dev', 'test', 'cases_it']:
    !python ner/summarize.py "{RUNS}" --set {st} --mode ner+prop"""),
    ("md", """ผลอยู่ที่ `MyDrive/PIIRedact/runs/<model>_s<seed>/`
- `metrics.json` ตัววัดทั้งหมด (รวม o_bias_sweep และแยกตามสัดส่วนภาษาไทย)
- `preds_*.jsonl` ช่วงที่ทำนาย ใช้คำนวณ CI และ paired test
- `model/` model ที่ train แล้ว (seed 1)

ดาวน์โหลดโฟลเดอร์ `runs` กลับมาที่เครื่อง แล้ววิเคราะห์ต่อ / ทดสอบกับเอกสารจริงบนเครื่องเท่านั้น"""),
]


def write(cell_list, filename):
    cells = []
    for kind, src in cell_list:
        lines = src.split("\n")
        source = [x + "\n" for x in lines[:-1]] + [lines[-1]]
        c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": source}
        if kind.startswith("code"):
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}}}
    out = Path(__file__).resolve().parent / filename
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)


def main():
    write(CELLS, "colab_train.ipynb")


if __name__ == "__main__":
    main()
