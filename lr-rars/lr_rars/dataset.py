# -*- coding: utf-8 -*-
"""数据集：平行句对读取、训练/开发/测试划分、查询集构造。

查询集分两类：
* 短语查询（自动构造）：从测试句的中文侧按 IDF 抽取 2~4 个关键词，可完全复现；
* 自然语言问题（大模型生成）：由大语言模型把中文陈述句改写为疑问句，
  存放在 data/queries/queries_llm.jsonl，用于模拟真实用户输入并做数据增强。
"""
import json
import math
import os
import random
from collections import defaultdict

from .textutil import normalize_zh, tokenize_zh


def load_pairs(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                rows.append({"id": int(parts[0]), "ug": parts[1], "zh": parts[2]})
    return rows


def make_splits(rows, seed=42, ratio=(0.62, 0.18, 0.20)):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    n = len(idx)
    n_tr = int(n * ratio[0])
    n_dv = int(n * ratio[1])
    tr = [rows[i] for i in idx[:n_tr]]
    dv = [rows[i] for i in idx[n_tr : n_tr + n_dv]]
    te = [rows[i] for i in idx[n_tr + n_dv :]]
    return tr, dv, te


def zh_idf(rows):
    df = defaultdict(int)
    n = 0
    for r in rows:
        toks = set(tokenize_zh(r["zh"]))
        if not toks:
            continue
        n += 1
        for t in toks:
            df[t] += 1
    return {t: math.log((n - d + 0.5) / (d + 0.5) + 1.0) for t, d in df.items()}, n


def build_auto_queries(rows, idf, n_queries=400, seed=42, min_terms=2, max_terms=4):
    """从中文句抽取关键词短语作为查询（跨语言检索的标准评测构造方式）。"""
    rng = random.Random(seed)
    pool = []
    for r in rows:
        toks = tokenize_zh(r["zh"])
        if len(toks) < min_terms:
            continue
        scored = sorted(set(toks), key=lambda t: -idf.get(t, 0.0))
        k = min(max_terms, max(min_terms, len(scored) // 2))
        terms = scored[:k]
        if len(terms) < min_terms:
            continue
        pool.append({"qid": f"auto-{r['id']}", "did": r["id"], "terms": terms,
                     "query": "".join(terms), "src": "auto"})
    rng.shuffle(pool)
    return pool[:n_queries]


def load_queries(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def save_queries(items, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def build_llm_prompt(zh_sentence):
    """生成交给大模型的中文改写提示词（可复现的提示模板）。"""
    return (
        "请把下面这句中文陈述句改写成 2 个不同说法的问题，"
        "要求：保持原意、只输出问题本身、每行一个、不要编号。\n"
        f"原句：{zh_sentence}"
    )
