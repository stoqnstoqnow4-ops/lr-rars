#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LR-RARS 演示服务（仅依赖 Python 标准库）。

启动：
    python serve.py --port 8000
浏览器打开 http://127.0.0.1:8000/

接口：
    GET  /api/info            数据集与系统概况
    POST /api/query           {"text": "...", "mode": "puct", "topk": 8}
    GET  /api/metrics         results/metrics.json
    GET  /api/annotate        待标注条目（来自 results/human_eval_sheet.csv）
    POST /api/annotate        {"qid": "...", "sem": 4, "flu": 5, "who": "..."}
"""
import argparse
import csv
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from lr_rars.search import SearchConfig  # noqa: E402
from lr_rars.system import FEATURE_NAMES, build_system  # noqa: E402
from lr_rars.textutil import tokenize_zh  # noqa: E402

WEB = os.path.join(ROOT, "web")
RESULTS = os.path.join(ROOT, "results")
ANNOT = os.path.join(RESULTS, "human_eval_annotations.csv")

STATE = {}


def load_artifacts():
    system = build_system(ROOT, verbose=False)
    model_path = os.path.join(RESULTS, "model.json")
    model = {}
    if os.path.exists(model_path):
        with open(model_path, encoding="utf-8") as f:
            model = json.load(f)
    cfg = SearchConfig(**model.get("search_cfg", {})) if model.get("search_cfg") \
        else SearchConfig(max_hops=2)
    system.searcher.cfg = cfg
    STATE["system"] = system
    STATE["model"] = model
    STATE["cfg"] = cfg
    print("[serve] 系统就绪")


def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def fuse_scores(cands, fusion):
    if fusion.get("类型") == "rrf":
        keys = fusion["参数"]
        acc = {c["did"]: 0.0 for c in cands}
        for key in keys:
            for r, c in enumerate(sorted(cands, key=lambda x: -x[key])):
                acc[c["did"]] += 1.0 / (60 + r + 1)
        return [acc[c["did"]] for c in cands]
    w = fusion.get("参数", {})
    return [sum(float(w.get(n, 0.0)) * c[n] for n in FEATURE_NAMES) for c in cands]


def confidence(cands, oov):
    cal = STATE["model"].get("calibrator")
    if not cal or not cands:
        return [0.0] * len(cands)
    X = np.array([[c[n] for n in cal["names"][:-1]] + [oov] for c in cands])
    Z = (X - np.array(cal["mu"])) / np.array(cal["sd"])
    return [float(x) for x in sigmoid(Z @ np.array(cal["w"]) + cal["b"])]


def do_query(payload):
    system = STATE["system"]
    text = (payload.get("text") or "").strip()
    mode = payload.get("mode", "puct")
    topk = int(payload.get("topk", 8))
    if not text:
        return {"error": "请输入中文查询"}
    res = system.query(text=text, mode=mode, topk=400, n_cand=1000)
    cands = res["cands"]
    if not cands:
        return {"query": text, "terms": res["terms"], "results": [],
                "stats": res["stats"]}
    vals = fuse_scores(cands, STATE["model"].get("fusion", {"类型": "rrf",
                                                            "参数": ["path_norm"]}))
    probs = confidence(cands, res["stats"].get("oov_ratio", 0.0))
    order = sorted(range(len(cands)), key=lambda i: -vals[i])[:topk]
    out = []
    for i in order:
        c = cands[i]
        out.append({
            "ug": c["ug"],
            "zh_ref": system.rows[c["did"]]["zh"],
            "score": round(float(vals[i]), 4),
            "confidence": round(probs[i], 4),
            "path": c["path_norm"],
            "bm25": c["bm25_norm"],
            "tm": c["tm_norm"],
            "prf": c["prf_norm"],
            "coverage": round(c["coverage"], 3),
            "hops": round(c["mean_hops"], 2),
            "paths": c["paths"],
        })
    return {"query": text, "terms": res["terms"], "results": out,
            "stats": res["stats"]}


def read_sheet():
    path = os.path.join(RESULTS, "human_eval_sheet.csv")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_annotations():
    if not os.path.exists(ANNOT):
        return {}
    with open(ANNOT, encoding="utf-8-sig") as f:
        return {r["qid"]: r for r in csv.DictReader(f)}


def save_annotation(rec):
    rows = read_annotations()
    rows[rec["qid"]] = rec
    fields = ["qid", "中文问题", "系统输出的维吾尔语句", "参考译文", "置信度",
              "语义正确性(1-5)", "翻译流畅度(1-5)", "标注人"]
    with open(ANNOT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows.values():
            w.writerow({k: r.get(k, "") for k in fields})
    return len(rows)


class Handler(BaseHTTPRequestHandler):
    def _send(self, obj, code=200, ctype="application/json; charset=utf-8"):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8") \
            if not isinstance(obj, bytes) else obj
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *a):  # 静音访问日志
        pass

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self._file(os.path.join(WEB, "index.html"), "text/html; charset=utf-8")
        if p.endswith(".js"):
            return self._file(os.path.join(WEB, p.lstrip("/")), "application/javascript")
        if p.endswith(".css"):
            return self._file(os.path.join(WEB, p.lstrip("/")), "text/css; charset=utf-8")
        if p == "/api/info":
            s = STATE["system"]
            return self._send({
                "语料句对": len(s.rows),
                "训练/开发/测试": {k: len(v) for k, v in s.splits.items()},
                "词级词典": len(s.lexicon),
                "字级词典": len(s.lexicon_char),
                "反向词典": len(s.lexicon_rev),
                "索引词项": len(s.index.inverted),
                "共现图词数": len(s.cooc.adj),
                "挖掘后缀": [x["suffix"] for x in s.stemmer.describe()[:12]],
                "融合方式": STATE["model"].get("fusion", {}),
            })
        if p == "/api/metrics":
            path = os.path.join(RESULTS, "metrics.json")
            if not os.path.exists(path):
                return self._send({"error": "尚未运行 experiments/run_all.py"}, 404)
            with open(path, encoding="utf-8") as f:
                return self._send(json.load(f))
        if p == "/api/annotate":
            sheet = read_sheet()
            done = read_annotations()
            out = []
            for r in sheet:
                d = done.get(r["qid"], {})
                out.append({**r,
                            "sem": d.get("语义正确性(1-5)", ""),
                            "flu": d.get("翻译流畅度(1-5)", ""),
                            "who": d.get("标注人", "")})
            return self._send({"items": out, "done": len(done)})
        return self._send({"error": "not found"}, 404)

    def _file(self, path, ctype):
        if not os.path.exists(path):
            return self._send({"error": "not found"}, 404)
        with open(path, "rb") as f:
            self._send(f.read(), 200, ctype)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            return self._send({"error": "bad json"}, 400)
        p = self.path.split("?")[0]
        if p == "/api/query":
            return self._send(do_query(payload))
        if p == "/api/annotate":
            n = save_annotation(payload)
            return self._send({"ok": True, "total": n})
        return self._send({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    load_artifacts()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[serve] http://{args.host}:{args.port}/")
    srv.serve_forever()


if __name__ == "__main__":
    main()
