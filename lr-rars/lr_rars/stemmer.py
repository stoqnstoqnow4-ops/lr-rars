# -*- coding: utf-8 -*-
"""维吾尔语轻量词干器：基于分布证据的无监督后缀挖掘。

维吾尔语是黏着语，词干后常接多层附加成分（复数、格位、人称等），
导致词表稀疏、词对齐质量下降。低资源场景下没有可用的形态分析器，
因此本文直接从语料中挖掘后缀：

对候选后缀 s，统计「去掉 s 之后的词干是否也独立出现在语料中」。
若一个词干既以带 s 的形式出现、又以不带 s 的形式出现，
说明 s 是真正的屈折后缀而非词干的一部分。得分

    score(s) = |{词干 w : w 与 w+s 都在语料中出现}| / |{词干 w : w+s 出现}|

得分高且覆盖词干多的后缀被收为后缀表；切词时按最长匹配剥离，
并要求剩余词干长度不小于 min_stem。
"""
from collections import Counter, defaultdict


class SuffixStemmer:
    def __init__(self, min_count=4, max_len=4, min_stem=3, min_score=0.35,
                 min_bases=3, top_n=40):
        self.min_count = min_count
        self.max_len = max_len
        self.min_stem = min_stem
        self.min_score = min_score
        self.min_bases = min_bases
        self.top_n = top_n
        self.suffixes = []
        self.vocab = set()

    def fit(self, token_lists):
        """token_lists: 可迭代的词序列列表（每个元素是一句话的词表）。"""
        words = Counter()
        for toks in token_lists:
            words.update(toks)
        self.vocab = set(words)
        cand = Counter()
        for w in words:
            for L in range(1, self.max_len + 1):
                if len(w) > L + self.min_stem - 1:
                    cand[w[-L:]] += words[w]
        scored = []
        for s, c in cand.items():
            if c < self.min_count:
                continue
            bases = {w[: -len(s)] for w in words
                     if w.endswith(s) and len(w) - len(s) >= self.min_stem}
            if len(bases) < self.min_bases:
                continue
            hit = sum(1 for b in bases if b in self.vocab)
            score = hit / len(bases)
            if score >= self.min_score:
                scored.append((score * len(bases) ** 0.5, s, score, len(bases)))
        scored.sort(reverse=True)
        self.suffixes = [(s, sc, nb) for _, s, sc, nb in scored[: self.top_n]]
        return self

    def stem(self, word):
        if not self.suffixes:
            return word
        for s, _sc, _nb in self.suffixes:  # 已按长度优先排序
            if len(word) - len(s) >= self.min_stem and word.endswith(s):
                base = word[: -len(s)]
                if base in self.vocab:
                    return base
        return word

    def stem_all(self, tokens):
        return [self.stem(t) for t in tokens]

    def describe(self):
        return [{"suffix": s, "score": round(sc, 3), "bases": nb}
                for s, sc, nb in self.suffixes]
