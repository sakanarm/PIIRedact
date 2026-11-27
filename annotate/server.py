"""ขั้น 4: หน้าเว็บติดป้าย / ตรวจป้ายร่าง (เปิดเฉพาะในเครื่อง 127.0.0.1 ไม่เรียกอะไรนอกเครื่อง)

ใช้:  .venv/Scripts/python annotate/server.py --work data/real_work
แล้วเปิด http://127.0.0.1:8765  ใส่ชื่อผู้ติดป้าย (เช่น A, B)
- ผู้ติดป้ายแต่ละคนบันทึกแยกไฟล์ gold_<ชื่อ>.jsonl จึงวัดความเห็นตรงกันได้ (annotate/agreement.py)
- ป้ายร่าง: qwen (prelabels.jsonl) / rules (prelabels_rules.jsonl) / cloud (prelabels_cloud.jsonl จาก annotate/cloud_label.py
  มีเฉพาะ TOR และชุดสังเคราะห์) / none (ติดเองทั้งหมด ไม่ถูกชี้นำ)
- ชื่อ final = รอบตัดสิน: ท่อนที่ยังไม่บันทึกจะเริ่มจากป้ายของทุกคนรวมกัน (บอกที่มาว่าใครติด)
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ner"))
from labels import TYPES  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
NAME = re.compile(r"^[A-Za-z0-9_-]{1,20}$")
LOCK = threading.Lock()
CSP = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'"


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] if p.exists() else []


class Store:
    def __init__(self, work):
        self.work = work
        self.items = sorted(load_jsonl(work / "sample.jsonl"), key=lambda c: c["order"])
        self.by_id = {c["id"]: c for c in self.items}
        kinds = {d["id"]: d["kind"] for d in load_jsonl(work / "docs.jsonl")}
        for c in self.items:
            c["kind"] = kinds.get(c["doc"], "?")
        self.files = {}
        if (work / "files.tsv").exists():
            for line in open(work / "files.tsv", encoding="utf-8"):
                k, _, v = line.rstrip("\n").partition("\t")
                self.files[k] = v
        self.pre = {name: {r["id"]: r["spans"] for r in load_jsonl(work / fn)}
                    for name, fn in (("qwen", "prelabels.jsonl"), ("rules", "prelabels_rules.jsonl"),
                                     ("cloud", "prelabels_cloud.jsonl"), ("check", "prelabels_check.jsonl"))}

    def gold_path(self, ann):
        return self.work / f"gold_{ann}.jsonl"

    def gold(self, ann):
        return {r["id"]: r for r in load_jsonl(self.gold_path(ann))}

    def annotators(self):
        return sorted(p.stem[5:] for p in self.work.glob("gold_*.jsonl") if p.stem[5:] != "final")

    def save(self, ann, rec):
        with LOCK:
            g = self.gold(ann)
            g[rec["id"]] = rec
            tmp = self.gold_path(ann).with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for c in self.items:
                    if c["id"] in g:
                        f.write(json.dumps(g[c["id"]], ensure_ascii=False) + "\n")
            os.replace(tmp, self.gold_path(ann))

    def initial(self, ann, cid, pre):
        """ป้ายตั้งต้นของท่อนที่ยังไม่เคยบันทึก"""
        if ann == "final":
            votes = {}
            for a in self.annotators():
                r = self.gold(a).get(cid)
                if r and r.get("status") != "skip":
                    for s, e, t, *_ in r["spans"]:
                        votes.setdefault((s, e, t), []).append(a)
            return [[s, e, t, "+".join(v)] for (s, e, t), v in sorted(votes.items())]
        if pre == "qwen":
            return self.pre["qwen"].get(cid) or self.pre["rules"].get(cid, [])
        if pre == "rules":
            return self.pre["rules"].get(cid, [])
        if pre in ("cloud", "check"):
            return self.pre[pre].get(cid, [])
        return []


def valid_spans(spans, n):
    out = []
    for x in spans:
        s, e, t = int(x[0]), int(x[1]), str(x[2])
        src = str(x[3])[:40] if len(x) > 3 else "human"
        if 0 <= s < e <= n and t in TYPES:
            out.append([s, e, t, src])
    return sorted(out)


def make_handler(store):
    ui = (Path(__file__).parent / "ui.html").read_bytes()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def q(self):
            return {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}

        def ann_ok(self, ann):
            if not NAME.match(ann or ""):
                self.send(400, {"error": "ชื่อผู้ติดป้ายใช้ได้เฉพาะ A-Z a-z 0-9 _ - ไม่เกิน 20 ตัว"})
                return False
            return True

        def do_GET(self):
            path, q = urlparse(self.path).path, self.q()
            if path == "/":
                return self.send(200, ui, "text/html; charset=utf-8")
            if path == "/api/meta":
                return self.send(200, {"types": TYPES, "annotators": store.annotators(),
                                       "has_qwen": bool(store.pre["qwen"]), "n": len(store.items),
                                       "check_ids": sorted(store.pre["check"])})
            if path == "/api/items":
                if not self.ann_ok(q.get("ann")):
                    return
                g = store.gold(q["ann"])
                return self.send(200, [{"id": c["id"], "order": c["order"], "kind": c["kind"], "chars": len(c["text"]),
                                        "status": g.get(c["id"], {}).get("status", "")} for c in store.items])
            if path == "/api/item":
                ann, cid = q.get("ann"), q.get("id")
                if not self.ann_ok(ann):
                    return
                c = store.by_id.get(cid)
                if not c:
                    return self.send(404, {"error": "ไม่พบท่อน"})
                rec = store.gold(ann).get(cid)
                spans = rec["spans"] if rec else store.initial(ann, cid, q.get("pre", "qwen"))
                return self.send(200, {"id": cid, "text": c["text"], "kind": c["kind"], "locs": c.get("locs"),
                                       "order": c["order"], "spans": spans, "saved": bool(rec),
                                       "status": rec.get("status", "") if rec else "",
                                       "note": rec.get("note", "") if rec else "",
                                       "secs": rec.get("secs", 0) if rec else 0})
            self.send(404, {"error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return self.send(400, {"error": "JSON เสีย"})
            if path == "/api/save":
                ann, cid = data.get("ann"), data.get("id")
                if not self.ann_ok(ann):
                    return
                c = store.by_id.get(cid)
                if not c:
                    return self.send(404, {"error": "ไม่พบท่อน"})
                status = data.get("status") if data.get("status") in ("done", "unsure", "skip") else "done"
                rec = {"id": cid, "ann": ann, "status": status, "spans": valid_spans(data.get("spans", []), len(c["text"])),
                       "note": str(data.get("note", ""))[:2000], "secs": round(float(data.get("secs", 0)), 1),
                       "pre": data.get("pre") if data.get("pre") in ("qwen", "rules", "cloud", "check", "none", "final") else "?",
                       "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
                store.save(ann, rec)
                return self.send(200, {"ok": True, "n": len(rec["spans"])})
            if path == "/api/open":
                c = store.by_id.get(data.get("id"))
                f = store.files.get(c["doc"]) if c else None
                if not f or not Path(f).exists():
                    return self.send(404, {"error": "ไม่พบไฟล์ต้นฉบับ"})
                os.startfile(f)  # noqa: S606  เปิดด้วยโปรแกรมในเครื่อง (Word / Excel)
                return self.send(200, {"ok": True, "where": c.get("locs")})
            self.send(404, {"error": "not found"})

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/real_work")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    store = Store(Path(a.work))
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(store))
    print(f"{len(store.items)} ท่อน ป้ายร่าง qwen {len(store.pre['qwen'])} rules {len(store.pre['rules'])} cloud {len(store.pre['cloud'])}")
    print(f"เปิด http://127.0.0.1:{a.port}  (Ctrl+C เพื่อปิด)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
