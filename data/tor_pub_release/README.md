# PIIRedact public TOR test set (annotations only)

45 chunks (385 spans) sampled from 18 public Thai government IT terms of reference (TOR).
The TOR documents belong to the agencies that published them and are **not** included here.
This folder holds only the labels, the public URL of each source PDF, and checksums.

Files
- `tor_test_spans.jsonl`: one chunk per line: `id`, `doc`, `start` and `end` (character offsets of the chunk
  in the extracted document text), `text_sha256` (SHA-256 of the chunk text, UTF-8), and
  `spans` = `[start, end, TYPE]` offsets into the chunk text.
- `sources.csv`: for each document, the source `url`, the SHA-256 of the PDF file and of its extracted text,
  the agency and the fiscal year (Buddhist Era).
- `rebuild_tor.py`: downloads or reads the PDFs, extracts the text the same way as in the paper and checks
  every chunk against its hash.

Rebuild the text
```
pip install pymupdf
python rebuild_tor.py --pdf-dir pdfs --download --out tor_test.jsonl
```
The paper used PyMuPDF 2.1 (MuPDF 1.28.6). Another version may extract slightly
different text; the script then reports which chunks do not match and leaves them out.
If an agency has changed or removed a file, its PDF hash will not match and the script reports it.

Labels (9 types used: ADDRESS, CUSTOMER_ORG, DOC_ID, EMAIL, HOST, PERSON, PHONE, PRICE, PROJECT): LLM drafts corrected independently by two domain experts,
disagreements settled by a panel of five LLMs, then an error pass by one expert (see the paper, Section 4.3).
The text is the original text, so scores on the rebuilt file are the same as in the paper.

Licence: the annotations, checksums and script are released under Apache-2.0. The TOR documents are not covered.
