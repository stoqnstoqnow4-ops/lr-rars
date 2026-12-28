# -*- coding: utf-8 -*-
"""系统主流程：建库、检索、路径搜索、特征抽取。

LR-RARS（Low-Resource Retrieval-Augmented Reasoning System）

检索侧有三条互补信号：
1. 词典直译 + BM25（经典基线）；
2. 翻译模型打分（IBM Model 1 句子级对数似然）；
3. 多跳对齐路径搜索（A* / MCTS / PUCT）——本文核心。

三者与路径结构特征一起送入融合与校准层。
"""
import math
import os
from collections import defaultdict

import numpy as np

from .dataset import load_pairs, make_splits, zh_idf
from .graph import CoocGraph, HeteroGraph, UgIndex
from .lexicon import align_direction, load_lexicon, save_lexicon
from .search import PathSearcher, SearchConfig
from .stemmer import SuffixStemmer
from .textutil import tokenize_zh, tokenize_ug, ug_features

EPS = 1e-9

FEATURE_NAMES = [
    "path_norm",   # 多跳路径概率加权的扩展查询 + BM25（归一化）
    "bm25_norm",   # 词典直译 BM25（归一化）
    "tm_norm",     # 翻译模型打分（归一化）
    "rev_norm",    # 反向对齐一致性（归一化）
    "prf_norm",    # 伪相关反馈（归一化）
    "coverage",    # 查询词被路径覆盖的比例
    "mean_hops",   # 平均路径跳数
    "mean_deg",    # 落点词的共现图度（log1p）
    "first_prob",  # 首跳对齐概率均值
]


class LRRARS:
    def __init__(self, rows, train_rows, lexicons, index, cooc, cfg=None, stemmer=None):
        self.rows = rows
        self.train_rows = train_rows
        self.lexicon = lexicons["word"]
        self.lexicon_char = lexicons["char"]
        self.lexicon_rev = lexicons["rev"]
        self.index = index
        self.cooc = cooc
        self.graph = HeteroGraph(self.lexicon, index, cooc,
                                 lexicon_char=self.lexicon_char,
                                 lexicon_rev=self.lexicon_rev)
        self.cfg = cfg or SearchConfig()
        self.searcher = PathSearcher(self.graph, self.cfg)
        self.stemmer = stemmer
        self.use_idf = True
        self._deg = {w: len(v) for w, v in cooc.adj.items()}

        # 词干级倒排（不含字符 n-gram），供翻译模型与反向一致性使用
        self.word_post = defaultdict(list)
        for did, r in enumerate(rows):
            toks = tokenize_ug(r["ug"])
            if stemmer is not None:
                toks = [stemmer.stem(t) for t in toks]
            tf = defaultdict(int)
            for t in toks:
                tf[t] += 1
            for t, c in tf.items():
                self.word_post[t].append((did, c))

        # 反向词典按中文词索引
        self.rev_by_zh = defaultdict(list)
        for u, lst in self.lexicon_rev.items():
            for c, p in lst:
                self.rev_by_zh[c].append((u, p))

    # ------------------------------------------------------------ 构建
    @classmethod
    def build(cls, rows, train_rows, lex_dir=None, cfg=None, verbose=True, force=False,
              use_stemmer=True):
        stemmer = None
        if use_stemmer:
            stemmer = SuffixStemmer().fit([tokenize_ug(r["ug"]) for r in rows])
            if verbose:
                print(f"[stemmer] 挖掘后缀 {len(stemmer.suffixes)} 个："
                      f"{[s for s, _, _ in stemmer.suffixes[:12]]}")
        index = UgIndex([r["ug"] for r in rows], stemmer=stemmer)
        cooc = CoocGraph([r["ug"] for r in rows], stemmer=stemmer)

        paths = {}
        if lex_dir:
            for name in ("word", "char", "rev"):
                paths[name] = os.path.join(lex_dir, f"lexicon_{name}.tsv")
        if lex_dir and not force and all(os.path.exists(p) for p in paths.values()):
            lexicons = {k: load_lexicon(p) for k, p in paths.items()}
            if verbose:
                print(f"[lexicon] 读取已有词典：{ {k: len(v) for k, v in lexicons.items()} }")
        else:
            word_pairs, char_pairs = [], []
            for r in train_rows:
                zh = tokenize_zh(r["zh"])
                ug = tokenize_ug(r["ug"])
                if stemmer is not None:
                    ug = [stemmer.stem(t) for t in ug]
                if not zh or not ug:
                    continue
                word_pairs.append((zh, ug))
                chars = [ch for ch in "".join(zh) if not ch.isspace()]
                char_pairs.append((chars, ug))
            lexicons = {
                "word": align_direction(word_pairs, n_iter=12, top_m=12),
                "char": align_direction(char_pairs, n_iter=10, top_m=10),
                "rev": align_direction([(ug, zh) for zh, ug in word_pairs],
                                       n_iter=12, top_m=12),
            }
            if lex_dir:
                for k, p in paths.items():
                    save_lexicon(lexicons[k], p)
            if verbose:
                print(f"[lexicon] 训练完成：{ {k: len(v) for k, v in lexicons.items()} }")
        return cls(rows, train_rows, lexicons, index, cooc, cfg, stemmer=stemmer)

    # ------------------------------------------------------------ 检索信号
    def term_weights(self, terms):
        """查询词权重：中文侧 IDF，查询内归一化到最大值 1。"""
        if not getattr(self, "idf", None):
            return {t: 1.0 for t in terms}
        raw = {t: max(self.idf.get(t, 1.0), 1e-6) for t in terms}
        mx = max(raw.values()) or 1.0
        return {t: v / mx for t, v in raw.items()}

    def translate_query(self, terms, weights=None):
        """词典直译：中文词 → 带权维吾尔语特征集合（词干 + 字符 n-gram）。"""
        weighted = defaultdict(float)
        for c in terms:
            wt = 1.0 if weights is None else weights.get(c, 1.0)
            for u, p in self.graph.aligned(c):
                for f in ug_features(u, stemmer=self.stemmer):
                    weighted[f] += wt * p
        return dict(weighted)

    def bm25_scores(self, terms, weights=None):
        return self.index.score(self.translate_query(terms, weights))

    def tm_scores(self, terms, top_m=20, weights=None):
        """翻译模型打分：Σ_c w_c·ln Σ_{u∈s} P(u|c)·(1+ln tf)。"""
        acc = np.zeros(self.index.n, dtype=np.float64)
        for c in terms:
            wt = 1.0 if weights is None else weights.get(c, 1.0)
            tmp = np.zeros(self.index.n, dtype=np.float64)
            for u, p in self.graph.aligned(c, top_m):
                for did, tf in self.word_post.get(u, ()):
                    tmp[did] += p * (1.0 + math.log(tf))
            acc += wt * np.log(tmp + 1e-6)
        return acc

    def rev_scores(self, terms, weights=None):
        """反向对齐一致性：Σ_c w_c·Σ_{u∈s} P(c|u)·(1+ln tf)。"""
        acc = np.zeros(self.index.n, dtype=np.float64)
        for c in terms:
            wt = 1.0 if weights is None else weights.get(c, 1.0)
            for u, p in self.rev_by_zh.get(c, ()):
                for did, tf in self.word_post.get(u, ()):
                    acc[did] += wt * p * (1.0 + math.log(tf))
        return acc

    # ------------------------------------------------------------ 查询
    def path_scores(self, terms, mode="puct", weights=None):
        """路径概率加权的扩展查询 + BM25 证据累加。"""
        exp_q, paths, stats = self.searcher.search(terms, mode=mode, term_weights=weights)
        feats = defaultdict(float)
        for u, w in exp_q.items():
            for f in ug_features(u, stemmer=self.stemmer):
                feats[f] += w
        scores = self.index.score(feats)
        # 每个句子由哪些扩展词贡献（用于证据链与结构特征）
        contrib = defaultdict(list)
        for u, w in exp_q.items():
            for did, _tf in self.word_post.get(u, ()):
                for c, pth in paths[u].items():
                    contrib[did].append((c, u, w, pth))
        return scores, contrib, paths, stats

    def _prf(self, terms, bm, tm, ps, top_k=10):
        """伪相关反馈：取首阶段（等权融合）top-k 句子的高 IDF 词干作为扩展查询。

        首阶段用等权融合，保证该特征与待学习的融合权重无关、可复现。
        """
        first = (bm / (bm.max() or 1.0)) + (tm / (abs(tm).max() or 1.0)) + \
                (ps / (ps.max() or 1.0))
        top = np.argsort(-first)[:top_k]
        exp = defaultdict(float)
        for did in top:
            for f in ug_features(self.rows[int(did)]["ug"], stemmer=self.stemmer):
                idf = self.index.idf.get(f, 0.0)
                if idf > 0:
                    exp[f] += idf
        if not exp:
            return np.zeros(self.index.n)
        mx = max(exp.values()) or 1.0
        return self.index.score({f: v / mx for f, v in exp.items()})

    def query(self, text=None, terms=None, mode="puct", topk=50, n_cand=200):
        if terms is None:
            terms = tokenize_zh(text or "")
        terms = [t for t in terms if t]
        if not terms:
            return {"query": text, "terms": [], "cands": [], "stats": {}}

        tw = self.term_weights(terms) if self.use_idf else None
        bm = self.bm25_scores(terms, tw)
        tm = self.tm_scores(terms, weights=tw)
        rv = self.rev_scores(terms, weights=tw)
        ps, contrib, paths, stats = self.path_scores(terms, mode=mode, weights=tw)

        cand_ids = set(contrib.keys())
        for arr in (bm, tm, ps):
            top = np.argsort(-arr)[:n_cand]
            cand_ids.update(int(i) for i in top if arr[i] > 0)

        def norm_map(vals):
            if not vals:
                return {}
            vs = list(vals.values())
            mx, mn = max(vs), min(vs)
            if mx <= mn:
                return {k: 1.0 for k in vals}
            return {k: (v - mn) / (mx - mn) for k, v in vals.items()}

        bm_d = norm_map({int(i): float(bm[i]) for i in np.nonzero(bm)[0]})
        tm_d = norm_map({int(i): float(tm[i]) for i in np.nonzero(tm)[0]})
        rv_d = norm_map({int(i): float(rv[i]) for i in np.nonzero(rv)[0]})
        ps_d = norm_map({int(i): float(ps[i]) for i in np.nonzero(ps)[0]})
        prf = self._prf(terms, bm, tm, ps)
        prf_d = norm_map({int(i): float(prf[i]) for i in np.nonzero(prf)[0]})

        cands = []
        for did in cand_ids:
            cs = contrib.get(did, [])
            covered = len({c for c, _, _, _ in cs})
            hops = [len(pth) for _, _, _, pth in cs] or [0]
            degs = [self._deg.get(u, 0) for _, u, _, _ in cs] or [0]
            firstp = [self.graph.best_align_prob(c, pth[0]) for c, _, _, pth in cs
                      if pth] or [0.0]
            best_path = {}
            for c, u, w, pth in cs:
                if c not in best_path or w > best_path[c][1]:
                    best_path[c] = (pth, w)
            cands.append(
                {
                    "did": did,
                    "ug": self.rows[did]["ug"],
                    "path_norm": ps_d.get(did, 0.0),
                    "bm25_norm": bm_d.get(did, 0.0),
                    "tm_norm": tm_d.get(did, 0.0),
                    "rev_norm": rv_d.get(did, 0.0),
                    "prf_norm": prf_d.get(did, 0.0),
                    "coverage": covered / max(len(terms), 1),
                    "mean_hops": sum(hops) / len(hops),
                    "mean_deg": sum(math.log1p(d) for d in degs) / len(degs),
                    "first_prob": sum(firstp) / len(firstp),
                    "paths": {c: list(pth) for c, (pth, _w) in best_path.items()},
                }
            )
        oov = sum(1 for t in terms if self.graph.is_oov(t)) / max(len(terms), 1)
        return {
            "query": text,
            "terms": terms,
            "cands": cands[:topk],
            "stats": {"mode": mode, "expanded": stats.get("expanded", 0),
                      "n_cand": len(cand_ids), "oov_ratio": oov},
        }


def build_system(root, cfg=None, verbose=True, force=False, use_stemmer=True):
    """一键构建：读语料 → 划分 → 学三本词典 → 建索引与图。"""
    pairs_path = os.path.join(root, "data", "corpus", "pairs.tsv")
    rows = load_pairs(pairs_path)
    tr, dv, te = make_splits(rows)
    lex_dir = os.path.join(root, "data", "corpus")
    sysm = LRRARS.build(rows, tr, lex_dir=lex_dir, cfg=cfg, verbose=verbose,
                        force=force, use_stemmer=use_stemmer)
    idf, _ = zh_idf(rows)
    sysm.splits = {"train": tr, "dev": dv, "test": te}
    sysm.idf = idf
    return sysm
