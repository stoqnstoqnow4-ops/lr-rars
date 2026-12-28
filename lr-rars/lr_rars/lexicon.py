# -*- coding: utf-8 -*-
"""词对齐词典：IBM Model 1（EM）。

低资源语言场景下没有可用的预训练跨语言编码器，词对齐概率只能从有限的平行句对中
统计得到。IBM Model 1 是该场景的经典基线：假设词与词之间条件独立，用 EM 估计
翻译概率。本文同时训练三个方向的词典：

* 词级正向  P(维吾尔语词 | 中文词)   —— 对齐边权重
* 词级反向  P(中文词 | 维吾尔语词)   —— 双向一致性校验
* 字级正向  P(维吾尔语词 | 中文单字) —— 未登录词的回退（中文以字为基本单位，
  词级 OOV 时按字拆分仍可获得部分对齐证据）
"""
import math
from collections import defaultdict

NULL = "<null>"


def train_ibm1(pairs, n_iter=12, verbose=False):
    """训练 IBM Model 1。

    pairs: [(src_tokens, tgt_tokens), ...]
    返回 t: dict[str, dict[str, float]]，t[src][tgt] = P(tgt | src)
    """
    t = defaultdict(lambda: defaultdict(float))
    src_vocab, tgt_vocab = set(), set()
    for src, tgt in pairs:
        src_vocab.update(src)
        tgt_vocab.update(tgt)
    tgt_list = sorted(tgt_vocab)
    base = 1.0 / max(len(tgt_list), 1)
    for s in src_vocab | {NULL}:
        for w in tgt_list:
            t[s][w] = base

    for it in range(n_iter):
        counts = defaultdict(lambda: defaultdict(float))
        totals = defaultdict(float)
        ll = 0.0
        for src, tgt in pairs:
            if not src or not tgt:
                continue
            srcs = [NULL] + list(src)
            for w in tgt:
                s = sum(t[c][w] for c in srcs)
                if s <= 0:
                    continue
                ll += math.log(s) - math.log(len(srcs))
                for c in srcs:
                    counts[c][w] += t[c][w] / s
                    totals[c] += t[c][w] / s
        for c, row in counts.items():
            denom = totals[c]
            if denom > 0:
                t[c] = {w: v / denom for w, v in row.items()}
        if verbose:
            print(f"  [IBM1] iter {it + 1}/{n_iter} loglik={ll:.2f}")

    return {c: dict(row) for c, row in t.items() if c != NULL}


def prune_lexicon(t, top_m=12, min_prob=1e-4):
    """剪枝并重新归一：每个源词只保留概率最高的 top_m 个目标词。"""
    out = {}
    for c, row in t.items():
        items = [(w, p) for w, p in row.items() if p >= min_prob]
        items.sort(key=lambda x: -x[1])
        items = items[:top_m]
        if not items:
            continue
        s = sum(p for _, p in items)
        out[c] = [(w, p / s) for w, p in items]
    return out


def save_lexicon(lexicon, path, header=("src", "tgt", "prob")):
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(header) + "\n")
        for c, items in sorted(lexicon.items()):
            for w, p in items:
                f.write(f"{c}\t{w}\t{p:.6f}\n")


def load_lexicon(path):
    lexicon = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                lexicon[parts[0]].append((parts[1], float(parts[2])))
    return dict(lexicon)


def align_direction(pairs, n_iter=12, top_m=12, min_prob=1e-4):
    t = train_ibm1(pairs, n_iter=n_iter)
    return prune_lexicon(t, top_m=top_m, min_prob=min_prob)
