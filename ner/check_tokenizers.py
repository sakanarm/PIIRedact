"""ทดสอบ tokenizer ของแต่ละ model กับเอกสาร IT สมมติ (eval/cases_it.py)

วัด: token ต่อ 100 ตัวอักษร (แยกไทย/อังกฤษ), สัดส่วน <unk>, ขอบ entity ที่ตกกลาง token,
และป้ายเข้า-ออกครบรอบ (ช่วงที่ถอดกลับต้องตรงกับช่วงเดิม)

ใช้:  .venv/Scripts/python ner/check_tokenizers.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent / "eval")]
sys.stdout.reconfigure(encoding="utf-8")

from transformers import AutoTokenizer  # noqa: E402

from align import token_offsets, token_labels, decode_tokens, boundary_report  # noqa: E402
from cases_it import CASES  # noqa: E402

MODELS = {
    "WangchanBERTa": "airesearch/wangchanberta-base-att-spm-uncased",
    "PhayaThaiBERT": "clicknext/phayathaibert",
    "XLM-R": "FacebookAI/xlm-roberta-base",
    "mDeBERTa-v3": "microsoft/mdeberta-v3-base",
}


def gold_spans(case):
    spans = []
    for t, ty in case["gold"]:
        for m in re.finditer(re.escape(t), case["text"]):
            spans.append((m.start(), m.end(), ty))
    # ตัดช่วงซ้อน เก็บช่วงยาวกว่า
    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    out, end = [], -1
    for s in spans:
        if s[0] >= end:
            out.append(s)
            end = s[1]
    return out


def script_of(ch):
    if "฀" <= ch <= "๿":
        return "th"
    if ch.isascii() and ch.isalpha():
        return "en"
    return None


def main():
    print(f"{'model':14s} {'tok/100 ไทย':>11s} {'tok/100 อังกฤษ':>14s} {'unk':>6s} {'ขอบกลาง token':>14s} "
          f"{'ครบรอบตรง':>9s} {'ครอบคลุม':>9s}")
    for name, mid in MODELS.items():
        tok = AutoTokenizer.from_pretrained(mid)
        th_c = en_c = th_t = en_t = unk = ntok = bad = nb = ok = cover = total = 0
        for case in CASES:
            text = case["text"]
            spans = gold_spans(case)
            ids, offs = token_offsets(tok, text, mid)
            ntok += len(ids)
            unk += sum(1 for i in ids if i == tok.unk_token_id)
            for (a, b) in offs:
                sc = [script_of(c) for c in text[a:b]]
                if "th" in sc:
                    th_t += 1
                elif "en" in sc:
                    en_t += 1
            th_c += sum(1 for c in text if script_of(c) == "th")
            en_c += sum(1 for c in text if script_of(c) == "en")
            b_, n_ = boundary_report(text, spans, offs)
            bad += b_
            nb += n_
            back = decode_tokens(text, offs, token_labels(text, spans, offs))
            ok += len(set(back) & set(spans))
            cover += sum(1 for s, e, t in spans if any(a <= s and e <= b and t == u for a, b, u in back))
            total += len(spans)
        print(f"{name:14s} {100 * th_t / th_c:11.1f} {100 * en_t / en_c:14.1f} {unk / ntok:6.1%} "
              f"{bad:>6d}/{nb:<7d} {ok:>3d}/{total:<4d} {cover:>3d}/{total:<4d}")


if __name__ == "__main__":
    main()
