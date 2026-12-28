# -*- coding: utf-8 -*-
"""检索索引与双语异构图。

节点：中文词 C、维吾尔语词 U、维吾尔语句 S
边  ：C—U 对齐边（IBM Model 1 概率）、U—U 共现边（PMI）、U—S 包含边（BM25 词权重）

索引只包含维吾尔语句子；查询是中文，因此检索必须跨越语言边界，
这正是低资源跨语言检索的核心难点。
"""
import math
from collections import defaultdict

import numpy as np

from .textutil import tokenize_ug, ug_features


class UgIndex:
    """维吾尔语句子索引（BM25，词 + 字符 n-gram 双粒度）。"""

    def __init__(self, sentences, k1=1.2, b=0.75, stemmer=None):
        self.sentences = list(sentences)
        self.k1, self.b = k1, b
        self.stemmer = stemmer
        self.docs = [ug_features(s, stemmer=stemmer) for s in self.sentences]
        self.n = len(self.docs)
        self.doc_len = np.array([max(len(d), 1) for d in self.docs], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.n else 1.0
        self.inverted = defaultdict(list)
        df = defaultdict(int)
        for did, toks in enumerate(self.docs):
            tf = defaultdict(int)
            for t in toks:
                tf[t] += 1
            for t, c in tf.items():
                self.inverted[t].append((did, c))
                df[t] += 1
        self.df = dict(df)
        self.idf = {
            t: math.log((self.n - d + 0.5) / (d + 0.5) + 1.0) for t, d in self.df.items()
        }
        # 归一化落点分布 P(s | term) = BM25 权重 / 该词所有落点权重之和
        self.post_sum = {t: sum(w for _, w in v) or 1.0 for t, v in self.inverted.items()}

    def term_weight(self, term, did, tf):
        """BM25 中单个词项对文档 did 的贡献（不含查询侧权重）。"""
        idf = self.idf.get(term)
        if idf is None:
            return 0.0
        denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[did] / self.avgdl)
        return idf * tf * (self.k1 + 1) / denom

    def postings(self, term):
        """返回 term 的倒排记录 [(did, weight)]。"""
        out = []
        for did, tf in self.inverted.get(term, ()):
            w = self.term_weight(term, did, tf)
            if w > 0:
                out.append((did, w))
        return out

    def norm_postings(self, term):
        """返回归一化落点分布 [(did, P(s|term))]。"""
        s = self.post_sum.get(term)
        if not s:
            return []
        return [(did, w / s) for did, w in self.postings(term)]

    def max_land_prob(self, term):
        s = self.post_sum.get(term)
        if not s:
            return 0.0
        best = 0.0
        for did, tf in self.inverted.get(term, ()):
            w = self.term_weight(term, did, tf)
            if w > best:
                best = w
        return best / s

    def score(self, weighted_terms, weights=None):
        """按带权词项集合打分。weighted_terms: {term: weight}。"""
        scores = np.zeros(self.n, dtype=np.float64)
        for term, w in weighted_terms.items():
            if weights is not None:
                w = w * weights.get(term, 0.0)
            if w <= 0:
                continue
            for did, tw in self.postings(term):
                scores[did] += w * tw
        return scores

    def max_term_weight(self, term):
        best = 0.0
        for did, tf in self.inverted.get(term, ()):
            best = max(best, self.term_weight(term, did, tf))
        return best

    def has(self, term):
        return term in self.inverted


class CoocGraph:
    """维吾尔语词共现图（无监督，可利用全部目标语单语句料）。"""

    def __init__(self, sentences, top_k=10, min_cooc=2, stemmer=None,
                 max_df_ratio=0.08):
        self.top_k = top_k
        toks_per_sent = [tokenize_ug(s) for s in sentences]
        if stemmer is not None:
            toks_per_sent = [[stemmer.stem(t) for t in toks] for toks in toks_per_sent]
        n_sent = max(len(toks_per_sent), 1)
        # 高频功能词（如连接词、语气词）不参与扩展，避免噪声路径
        freq = defaultdict(int)
        for toks in toks_per_sent:
            for t in set(toks):
                freq[t] += 1
        stop = {t for t, c in freq.items() if c > max_df_ratio * n_sent}
        unigram = defaultdict(int)
        pair = defaultdict(int)
        for toks in toks_per_sent:
            uniq = sorted(set(toks) - stop)
            for t in uniq:
                unigram[t] += 1
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    pair[(uniq[i], uniq[j])] += 1
        self.adj = defaultdict(list)
        self.pmi = {}
        for (a, b), c in pair.items():
            if c < min_cooc:
                continue
            p_ab = c / n_sent
            p_a = unigram[a] / n_sent
            p_b = unigram[b] / n_sent
            if p_a <= 0 or p_b <= 0:
                continue
            pmi = math.log(p_ab / (p_a * p_b) + 1e-12)
            if pmi <= 0:
                continue
            self.pmi[(a, b)] = pmi
            self.pmi[(b, a)] = pmi
            self.adj[a].append((b, pmi))
            self.adj[b].append((a, pmi))
        for k in list(self.adj):
            self.adj[k].sort(key=lambda x: -x[1])
            self.adj[k] = self.adj[k][:top_k]
        self.adj = dict(self.adj)

        # 归一化转移分布 P(u_j | u_{j-1}) = softmax(PMI)
        self.trans = {}
        for k, lst in self.adj.items():
            ws = [math.exp(min(p, 12.0)) for _, p in lst]
            tot = sum(ws) or 1.0
            self.trans[k] = [(nb, w / tot) for (nb, _), w in zip(lst, ws)]
        self.max_trans = max(
            (p for lst in self.trans.values() for _, p in lst), default=1.0
        )

    def neighbors(self, word):
        return self.adj.get(word, ())

    def transitions(self, word):
        return self.trans.get(word, ())

    def trans_prob(self, src, dst):
        for nb, p in self.trans.get(src, ()):
            if nb == dst:
                return p
        return 0.0

    def max_pmi(self, word):
        nb = self.adj.get(word)
        return nb[0][1] if nb else 0.0


class HeteroGraph:
    """把词典、索引、共现图拼成一个可搜索的双语异构图。

    对齐边 P(u|c) 由三路证据合并后归一化得到：
    1. 词级正向 P(u|c)（IBM Model 1，权重 1.0）；
    2. 词级反向 P(c|u) 折返（权重 beta，默认 0.5）——中文词在正向词典中
       未登录时，反向词典仍能给出对齐候选；
    3. 字级回退（仅当词级正向缺失时启用，权重 gamma_char，默认 0.7）。
    """

    def __init__(self, lexicon, index, cooc, lexicon_char=None, lexicon_rev=None,
                 beta=0.5, gamma_char=0.7):
        self.lexicon = lexicon  # zh词 -> [(ug词, P(ug|zh))]
        self.index = index
        self.cooc = cooc
        self.lexicon_char = lexicon_char or {}  # zh单字 -> [(ug词, P)]
        self.lexicon_rev = lexicon_rev or {}  # ug词 -> [(zh词, P(zh|ug))]
        self.beta = beta
        self.gamma_char = gamma_char
        self._cache = {}
        self.rev_by_zh = {}
        for u, lst in self.lexicon_rev.items():
            for c, p in lst:
                self.rev_by_zh.setdefault(c, []).append((u, p))

    # --- 节点访问 ---
    def aligned(self, zh_word, top_m=None):
        """对齐边：合并正向、反向折返、字级回退三路证据后归一化。"""
        hit = self._cache.get(zh_word)
        if hit is None:
            acc = {}
            fwd = self.lexicon.get(zh_word)
            for u, p in fwd or ():
                acc[u] = acc.get(u, 0.0) + p
            if self.beta > 0:
                for u, p in self.rev_by_zh.get(zh_word, ()):
                    acc[u] = acc.get(u, 0.0) + self.beta * p
            if not fwd and self.gamma_char > 0:
                chars = [c for c in zh_word if not c.isspace()]
                for ch in chars:
                    for u, p in self.lexicon_char.get(ch, ()):
                        acc[u] = acc.get(u, 0.0) + self.gamma_char * p / max(len(chars), 1)
            if acc:
                s = sum(acc.values())
                hit = sorted(((u, v / s) for u, v in acc.items()), key=lambda x: -x[1])
            else:
                hit = []
            self._cache[zh_word] = hit
        return hit[:top_m] if top_m else hit

    def is_oov(self, zh_word):
        return zh_word not in self.lexicon

    def best_align(self, zh_word):
        items = self.aligned(zh_word)
        return items[0] if items else (None, 0.0)

    def best_align_prob(self, zh_word, ug_word):
        for u, p in self.aligned(zh_word):
            if u == ug_word:
                return p
        return 0.0

    def reverse_prob(self, ug_word, zh_word):
        for c, p in self.lexicon_rev.get(ug_word, ()):
            if c == zh_word:
                return p
        return 0.0
