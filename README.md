# PIIRedact

Code and data for the paper *PIIRedact: Role-Aware Redaction of Personal, Business, and Technical Sensitive
Information in Thai–English IT Documents* (S. Punyanon, C. Khemapatapan, R. Ranokphanuwat and A. Jeamaon,
Dhurakij Pundit University; submitted to JICTRA).

PIIRedact finds sensitive spans in Thai–English IT documents such as proposals, specifications, meeting minutes
and terms of reference (TOR). It uses 15 span types in three groups:

- personal: PERSON, PHONE, EMAIL, ADDRESS, PERSON_ID
- business: CUSTOMER_ORG, PROVIDER_ORG, PROJECT, PRICE, DOC_ID, TAX_ID
- technical: IP, HOST, SECRET, ACCOUNT

An organisation is labelled by its role in the document (customer or provider). Vendors, regulators and past
clients are not redacted. The full rules are in `docs/annotation_guide.md` (in Thai).

## What is in this repository

| Folder | Contents |
|---|---|
| `ner/synth/` | Synthetic document generator (`generate.py`, `pools.py`), cue-word removal for `test_nocue` (`strip_cues.py`) and conversion of the hand-written cases (`from_cases.py`) |
| `data/synth/` | Round 1 synthetic data: train 10,000, dev 500 and test 1,000 documents. Made with an earlier version of the generator, in which dev shared the train templates |
| `data/synth_v2/` | Round 2 synthetic data, used for the main results. Dev and test have their own templates and names. `test` has the same texts as round 1 |
| `data/tor_pub_release/` | Public TOR test set as labels only (45 chunks, 385 spans, 18 documents). See below |
| `ner/` | Label alignment and the round-trip check (`align.py`, `check_tokenizers.py`), training (`ft.py`, round 2; `train.py`, round 1), augmentation (`augment.py`), document-level post-processing (`postprocess.py`), scoring (`score.py`), public benchmarks (`public_bench.py`), analysis and paper tables, and the Colab notebook builders (`make_*.py`, `pack_colab.py`) |
| `annotate/` | Text extraction with character offsets (`readers.py`, `extract.py`), chunk sampling (`sample.py`), draft labels from rules and the on-premise LLM stage (`prelabel.py`, `qwen_tor.py`), cloud LLM drafts for public data (`cloud_label.py`), the local labelling tool (`server.py`, `ui.html`), agreement, LLM adjudication, the error pass (`check_pass.py`), scoring on TOR and in-house sets (`eval_real.py`), and the TOR release scripts |
| `eval/` | Hand-written mixed Thai–English IT cases (`cases_it.py`) and the rule and LLM baselines (`run_eval.py`) |
| `reports/` | Result tables written by the analysis scripts (in Thai). Tables 2 and 3 of the paper come from `round2_colab.md` (all 33 runs, scored on Colab); `paper_tables.md` gives the Thai-share, per-type and deploy-mode numbers |
| `docs/` | Annotation guide and notes on the public benchmarks (in Thai) |

Comments and messages in the code are in Thai.

## Setup

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # Linux/macOS: .venv/bin/pip
```

Python 3.12 was used. On Windows, set `PYTHONIOENCODING=utf-8` so that Thai messages print correctly.

## Synthetic data

Regenerate round 2 (seed 13). On Windows the output is byte-identical to `data/synth_v2`; the released files
have Windows (CRLF) line endings, so on Linux or macOS only the line endings differ:

```
python ner/synth/generate.py --out data/synth_v2 --train 10000 --dev 500 --test 1000
python ner/synth/strip_cues.py --inp data/synth_v2/test.jsonl --out data/synth_v2/test_nocue.jsonl
```

Each line is one document: `{id, text, spans: [[start, end, TYPE, entity_id]], negs: [[start, end, KIND]], doc_type, lang, generator, split}`.
`spans` must be redacted; `negs` are traps that must not be redacted (for example CVE numbers and third-party
organisations).

## Training

`ner/ft.py` trains one encoder (XLM-R, PhayaThaiBERT or WangchanBERTa). The paper ran it on Colab through the
notebook made by `ner/make_round2.py`. A short CPU test run:

```
python ner/ft.py --model xlmr --data data/synth_v2 --runs runs_smoke --limit 16 --max-len 128 --epochs 1 --aug-cue 0.5 --aug-pub 0.5
```

`--aug-cue` is cue-word dropout and `--aug-pub` adds public-identifier negatives (Section 5.2 of the paper).

## Trained models

The two XLM-R models used for the TOR and in-house results (seed 1, about 1.1 GB each) are on the Hugging Face Hub:

- baseline: https://huggingface.co/sakan68140010/PIIRedact-XLMR-baseline
- + both (cue-word dropout and public-identifier negatives): https://huggingface.co/sakan68140010/PIIRedact-XLMR-both

Each model card has a short usage example. The models need the windowing and decoding code in `ner/`.

## Public TOR test set

The TOR documents belong to the agencies that published them and cannot be redistributed. `data/tor_pub_release`
holds only the span labels, the source URL and SHA-256 of each PDF, and a script that downloads the PDFs,
extracts the text the same way as in the paper and checks every chunk against its hash:

```
cd data/tor_pub_release
python rebuild_tor.py --pdf-dir pdfs --download --out tor_test.jsonl
```

See `data/tor_pub_release/README.md` for the file formats.

## Data that is not included

- The in-house project documents and their labels. They were used with the permission of the company's data
  custodian and may not be made public.
- The public benchmark data (Thai-PII-Synthetic and Thai NER 2.0). `ner/public_bench.py` reads them after you
  download them from their sources, listed in `docs/public_benchmarks.md`.

## LLM gateways

The LLM scripts call an OpenAI-compatible LiteLLM gateway. Keys and addresses are read from environment
variables only (`LITELLM_API_KEY`, `LITELLM_BASE_URL`, `PIIREDACT_QWEN36_API_KEY`, `PIIREDACT_CLOUD_API_KEY`,
`PIIREDACT_CLOUD_BASE_URL`). `annotate/prelabel.py` sends document text, so it accepts only `localhost` and the
hosts listed in `PIIREDACT_INTERNAL_HOSTS`. `annotate/cloud_label.py` refuses any work folder that holds real
documents.

## Licence

The code, the synthetic data and the TOR annotations are released under the Apache License 2.0 (`LICENSE`).
The TOR documents themselves are not covered.
