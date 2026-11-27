"""สร้าง ner/colab_round2.ipynb: ablation รอบ 2 (XLM-R, PhayaThaiBERT × 4 config × 3 seed = 24 run)

โค้ด train อยู่ใน ner/ft.py (ทดสอบบนเครื่องได้) notebook แค่เรียกใช้ จึงสั้นและแก้ที่เดียว
ใช้:  .venv/Scripts/python ner/make_round2.py
"""
from make_notebook import write

CELLS = [
    ("md", """# PIIRedact รอบ 2: ablation เทคนิค

| config | สิ่งที่เปลี่ยน | แก้ปัญหาจากรอบ 1 |
|---|---|---|
| `base` | ไม่มี (train ใหม่บน `synth_v2`) | dev ใหม่มีแม่แบบของตัวเอง ไม่อิ่มตัวแล้ว เลือก epoch / o_bias ได้จริง |
| `cue` | ลบคำนำหน้าค่าแบบสุ่ม 50% ราย span ใน train | XLM-R recall SECRET ตกเหลือ 0.685 เมื่อไม่มีคำนำ |
| `pub` | แทรกบรรทัดรหัสสาธารณะ (CWE, KB, RFC, RHSA ...) เป็นตัวหลอกใน 50% ของเอกสาร train | ทุก model ปิด CVE เป็น DOC_ID (94–100%) |
| `cuepub` | ทั้งสองอย่าง | ดูว่ารวมกันแล้วเสริมหรือหักล้างกัน |

CVE ไม่อยู่ใน train ทุก config (ใช้วัดว่าเรียนรู้แล้วใช้กับรหัสแบบใหม่ได้ไหม) กฎตัดรหัสสาธารณะหลัง NER คำนวณตอนวิเคราะห์ ไม่ต้อง train

**ต้องอัปโหลด `piiredact_colab.zip` ชุดใหม่ (มี `ner/ft.py` และ `data/synth_v2`) ทับไฟล์เดิมใน `MyDrive/PIIRedact/` ก่อน** ไฟล์ชุดรอบ 1 ใช้ไม่ได้ เซลล์ 1 จะตรวจให้ ผลเขียนลง `MyDrive/PIIRedact/runs_v3/`

เวลาโดยประมาณบน T4: 20–25 นาทีต่อ run, 24 run ประมาณ 9–10 ชั่วโมง เรียงลำดับเป็น seed 1 ครบทุก config ก่อน
ถ้า Colab หลุด รันเซลล์เดิมซ้ำ run ที่เสร็จแล้วจะถูกข้าม (seed 1 ครบ 8 run ก็วิเคราะห์เบื้องต้นได้แล้ว)

**ห้ามอัปโหลดเอกสารจริงหรือป้ายที่ได้จากเอกสารจริงขึ้น Colab**"""),

    ("md", "## 1. เตรียมเครื่อง"),
    ("code-colab", """!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount('/content/drive')
import os, time
ROOT = '/content/drive/MyDrive/PIIRedact'
WORK = '/content/work'
ZIP = f'{ROOT}/piiredact_colab.zip'
assert os.path.exists(ZIP), f'ไม่พบ {ZIP}'
print('zip บน Drive แก้ไขล่าสุด', time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(ZIP))), '(UTC)')
!rm -rf /content/work && mkdir -p /content/work && unzip -q -o "{ZIP}" -d /content/work
NEED = ['ner/ft.py', 'ner/augment.py', 'ner/postprocess.py', 'ner/analyze_round2.py', 'data/synth_v2/train.jsonl']
miss = [p for p in NEED if not os.path.exists(f'{WORK}/{p}')]
assert not miss, (f'zip บน Drive เป็นชุดเก่า (ไม่มี {miss}) '
                  'อัปโหลด dist/piiredact_colab.zip จากเครื่องทับไฟล์เดิมใน MyDrive/PIIRedact แล้วรันเซลล์นี้ใหม่')
os.chdir(WORK)
!pip install -q "transformers==5.22.2" "accelerate==1.15.0" "pythainlp==5.4.0" sentencepiece protobuf
import pythainlp  # augment.py -> synth/pools.py ต้องใช้ (corpus ชื่อ/จังหวัดมากับ package ไม่ต้องดาวน์โหลด)
try:
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
except Exception:
    pass"""),

    ("code", """import os, sys, json
ROOT = '/content/drive/MyDrive/PIIRedact'   # ประกาศซ้ำ เผื่อ runtime ถูก restart หลังเซลล์ 1
WORK = '/content/work'
assert os.path.exists(f'{WORK}/ner/ft.py'), 'ไม่พบ /content/work/ner/ft.py: รันเซลล์ 1 ก่อน (ถ้ารันแล้ว เซลล์ 1 จะบอกว่า zip เป็นชุดเก่าหรือไม่)'
os.chdir(WORK)                              # restart แล้ว Colab กลับไปที่ /content ทำให้หา ner/ ไม่เจอ
if f'{WORK}/ner' not in sys.path:
    sys.path.insert(0, f'{WORK}/ner')
import ft
from ft import train_one, load_sets
print(ft.device, ft.CFG)

DATA = 'data/synth_v2'
RUNS = f'{ROOT}/runs_v3'
os.makedirs(RUNS, exist_ok=True)
TRAIN_ALL, SETS = load_sets(DATA)
print('train', len(TRAIN_ALL), {s: len(d) for s, d in SETS.items()})"""),

    ("md", """## 2. ตั้งค่า ablation

`SAVE` = run ที่จะเก็บ model ไว้ใช้ต่อ (ตัวละ ~1 GB) เก็บเฉพาะ seed 1 ของ config ที่น่าจะใช้งานจริง"""),
    ("code", """MODELS = ['xlmr', 'phayathaibert']
SEEDS = [1, 2, 3]
CONFIGS = {
    'base':   dict(aug_cue=0.0, aug_pub=0.0),
    'cue':    dict(aug_cue=0.5, aug_pub=0.0),
    'pub':    dict(aug_cue=0.0, aug_pub=0.5),
    'cuepub': dict(aug_cue=0.5, aug_pub=0.5),
}
SAVE = {('xlmr', 'cuepub', 1), ('phayathaibert', 'cuepub', 1), ('xlmr', 'base', 1)}

plan = [(m, c, s) for s in SEEDS for m in MODELS for c in CONFIGS]
done = [p for p in plan if os.path.exists(f'{RUNS}/ft2_{p[0]}_{p[1]}_s{p[2]}/metrics.json')]
print(f'{len(plan)} run, เสร็จแล้ว {len(done)}')"""),

    ("md", "## 3. ตัวอย่าง augmentation (ตรวจด้วยตาก่อน train)"),
    ("code", """import random
from augment import cue_drop, public_negs
d = TRAIN_ALL[3]
r = random.Random(0)
a = cue_drop(d, r, 1.0)
print('--- ก่อน ---'); print(d['text'][:600])
print('--- cue_drop p=1.0 ---'); print(a['text'][:600])
b = public_negs(d, random.Random(1), 1.0)
print('--- public_negs: บรรทัดที่แทรก ---')
lines = {b['text'][b['text'].rfind('\\n', 0, s) + 1:b['text'].find('\\n', e)]
         for s, e, k in b['negs'] if k == 'PUBLIC_ID'}
print('\\n'.join(sorted(lines)))"""),

    ("md", "## 4. Train ทั้งหมด (รันซ้ำได้ถ้าหลุด)"),
    ("code", """for m, c, s in plan:
    train_one(m, s, f'ft2_{m}_{c}', RUNS, TRAIN_ALL, SETS, save=(m, c, s) in SAVE, **CONFIGS[c])"""),

    ("md", """## 5. สรุปผล

`analyze_round2.py` วัดใหม่จาก preds ทุก run (ใส่กฎรหัสสาธารณะให้ด้วย) ถ้ามี `runs_v2` ของรอบ 1 บน Drive จะใส่เป็นแถวอ้างอิง"""),
    ("code", """!python ner/analyze_round2.py --runs "{RUNS}" --ref "{ROOT}/runs_v2" --out "{RUNS}/round2_results.md" --boot 1000
from IPython.display import Markdown, display
display(Markdown(open(f'{RUNS}/round2_results.md', encoding='utf-8').read()))"""),

    ("md", """ดาวน์โหลด `runs_v3/` กลับมาที่เครื่อง (ไม่ต้องเอา `model/` ถ้าไม่ใช้) แล้วรัน
`.venv/Scripts/python ner/analyze_round2.py --runs runs_v3 --ref runs_v2` อีกครั้งได้ผลเดียวกัน
model ที่ train แล้วทดสอบกับเอกสารจริงบนเครื่องเท่านั้น"""),
]


if __name__ == "__main__":
    write(CELLS, "colab_round2.ipynb")
