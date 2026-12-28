#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 Tatoeba 导出文件构建维汉平行句对库。

数据来源：Tatoeba（https://tatoeba.org），许可协议 CC BY 2.0 FR。
原始文件已随仓库放在 data/raw/ 下，可直接离线复现；若缺失则自动下载。

用法：
    python tools/fetch_data.py            # 使用 data/raw/ 已有文件
    python tools/fetch_data.py --download # 强制重新下载
"""
import argparse
import bz2
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "corpus")

BASE = "https://downloads.tatoeba.org/exports/per_language"
FILES = {
    "uig_sentences.tsv.bz2": f"{BASE}/uig/uig_sentences.tsv.bz2",
    "cmn_sentences.tsv.bz2": f"{BASE}/cmn/cmn_sentences.tsv.bz2",
    "uig-cmn_links.tsv.bz2": f"{BASE}/uig/uig-cmn_links.tsv.bz2",
}


def ensure_raw(download=False):
    os.makedirs(RAW, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(RAW, name)
        if os.path.exists(path) and os.path.getsize(path) > 1024 and not download:
            continue
        print(f"[download] {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:
            f.write(r.read())


def read_sentences(name):
    path = os.path.join(RAW, name)
    table = {}
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                table[parts[0]] = parts[2].strip()
    return table


def read_links(name):
    path = os.path.join(RAW, name)
    pairs = []
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                pairs.append((parts[0], parts[1]))
    return pairs


def build():
    ensure_raw()
    ug = read_sentences("uig_sentences.tsv.bz2")
    zh = read_sentences("cmn_sentences.tsv.bz2")
    links = read_links("uig-cmn_links.tsv.bz2")

    seen, rows = set(), []
    for a, b in links:
        if a in ug and b in zh:
            key = (a, b)
            pair = (ug[a], zh[b])
        elif b in ug and a in zh:
            key = (b, a)
            pair = (ug[b], zh[a])
        else:
            continue
        if key in seen or not pair[0] or not pair[1]:
            continue
        seen.add(key)
        rows.append(pair)

    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "pairs.tsv")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for i, (u, c) in enumerate(rows):
            f.write(f"{i}\t{u}\t{c}\n")
    print(f"[build] 句对数 = {len(rows)}  ->  {out}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="强制重新下载原始文件")
    args = ap.parse_args()
    rows = build()
    if not rows:
        sys.exit("未构建出任何句对，请检查 data/raw/ 下的原始文件")
