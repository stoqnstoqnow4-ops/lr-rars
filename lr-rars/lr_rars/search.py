# -*- coding: utf-8 -*-
"""多跳对齐路径搜索：A* / MCTS / PUCT 混合。

问题定义
--------
查询 Q = {c_1, ..., c_n}（中文词）。图上的一条路径

    π = (c → u_1 → u_2 → ... → u_k)

从中文词出发，先经词对齐边跳到维吾尔语词 u_1，再沿目标语共现图扩展 k-1 跳。
路径概率

    P(π) = P(u_1|c) · Π_{j=2..k} P(u_j|u_{j-1})

其中 P(u_1|c) 来自 IBM Model 1（正向、反向折返、字级回退三路合并），
P(u_j|u_{j-1}) 是共现图上的 softmax(PMI) 转移概率。两项都是真概率，
因此跳数越多路径概率必然越小——多跳扩展只在直译不可靠时起作用，
这与低资源场景「词表稀疏、需要靠上下文补证据」的直觉一致。

搜索目标：对每个查询词 c，找出路径概率最高的 top-N 个维吾尔语词及其最优路径，
构成「路径概率加权的扩展查询」，再按 BM25 做证据累加：

    Score(s) = Σ_c Σ_{u ∈ TopN(c)} P(c ⇝ u) · BM25(u, s)

当 max_hops = 1 且不扩展时，该式退化为「词典直译 + BM25」基线，
因此路径搜索是基线的严格推广。

搜索器
------
A*   概率单调递减，按 f = g 展开（g 为对数路径概率），
     并用「当前第 N 优概率」作为剪枝界：堆顶概率低于该界即停止展开。
MCTS 以 UCT 平衡探索与利用；rollout 为按转移概率的随机游走。
PUCT 混合策略：用对齐概率/转移概率作先验 P(a)（A* 式先验引导），
     用访问计数做探索，是本文默认搜索器。
"""
import heapq
import math
import random
from collections import defaultdict

EPS = 1e-12


class SearchConfig:
    def __init__(
        self,
        w_align=1.0,
        w_expand=1.0,
        gamma=1.0,
        max_hops=2,
        top_m=8,
        top_n=24,
        budget=200,
        c_puct=1.0,
        n_sim=100,
        seed=42,
    ):
        self.w_align = w_align
        self.w_expand = w_expand
        self.gamma = gamma
        self.max_hops = max_hops
        self.top_m = top_m
        self.top_n = top_n
        self.budget = budget
        self.c_puct = c_puct
        self.n_sim = n_sim
        self.seed = seed

    def as_dict(self):
        return dict(self.__dict__)


class PathSearcher:
    """在双语异构图上搜索最优对齐路径，产出路径概率加权的扩展查询。"""

    def __init__(self, graph, config=None):
        self.g = graph
        self.cfg = config or SearchConfig()
        self.rng = random.Random(self.cfg.seed)

    # ------------------------------------------------------------ 基础量
    def _roots(self, zh_word):
        return [(u, p) for u, p in self.g.aligned(zh_word, self.cfg.top_m) if p > 0]

    def _step_logp(self, depth):
        """第 depth 跳的扩展对数概率权重（含衰减）。"""
        return self.cfg.w_expand * (self.cfg.gamma ** (depth - 1))

    # ------------------------------------------------------------ A*
    def astar(self, zh_word):
        cfg = self.cfg
        best = {}
        expanded = 0
        heap = []
        counter = 0
        for u, p in self._roots(zh_word):
            heapq.heappush(heap, (-(cfg.w_align * math.log(p + EPS)), counter, 1, u, (u,)))
            counter += 1

        while heap and expanded < cfg.budget:
            neg_g, _, depth, word, path = heapq.heappop(heap)
            g = -neg_g
            # 剪枝界：已有 top_n 个词且堆顶概率低于第 top_n 名
            if len(best) >= cfg.top_n:
                kth = sorted((v[0] for v in best.values()), reverse=True)[cfg.top_n - 1]
                if math.exp(g) < kth:
                    break
            cur = best.get(word)
            if cur is not None and cur[0] >= math.exp(g):
                continue
            best[word] = (math.exp(g), path)
            expanded += 1

            if depth >= cfg.max_hops:
                continue
            step = self._step_logp(depth)
            for nb, tp in self.g.cooc.transitions(word):
                g2 = g + step * math.log(tp + EPS)
                heapq.heappush(heap, (-g2, counter, depth + 1, nb, path + (nb,)))
                counter += 1

        return self._topn(best), expanded

    # ------------------------------------------------------------ MCTS / PUCT
    def _mcts(self, zh_word, mode="puct"):
        cfg = self.cfg
        roots = self._roots(zh_word)
        if not roots:
            return {}, 0
        best = {}
        expanded = 0
        ref = max(p for _, p in roots)

        root = ("<root>", 0)
        N = defaultdict(int)
        W = defaultdict(float)
        kids = {root: {}}
        tot = sum(p for _, p in roots) or 1.0
        for u, p in roots:
            kids[root][u] = p / tot

        def expand(key, word, depth):
            if depth >= cfg.max_hops:
                return
            trans = self.g.cooc.transitions(word)
            if trans:
                kids[key] = {nb: p for nb, p in trans}

        def select(key):
            acts = kids.get(key)
            if not acts:
                return None
            best_a, best_v = None, -1e18
            logN = math.log(N[key] + 1)
            for a, prior in acts.items():
                n = N[(key, a)]
                q = W[(key, a)] / n if n > 0 else 0.0
                if mode == "puct":
                    v = q + cfg.c_puct * prior * math.sqrt(N[key] + 1) / (1 + n)
                else:
                    v = q + cfg.c_puct * math.sqrt(logN / (1 + n))
                if v > best_v:
                    best_a, best_v = a, v
            return best_a

        for _ in range(cfg.n_sim):
            key, depth, logp, path = root, 0, 0.0, ()
            trail = []
            while True:
                a = select(key)
                if a is None:
                    break
                trail.append((key, a))
                if key == root:
                    p = self.g.best_align_prob(zh_word, a)
                    logp = cfg.w_align * math.log(p + EPS)
                    path, depth = (a,), 1
                else:
                    tp = self.g.cooc.trans_prob(key[0], a)
                    logp += self._step_logp(depth) * math.log(tp + EPS)
                    path, depth = path + (a,), depth + 1
                key = (a, depth)
                expanded += 1
                prob = math.exp(logp)
                cur = best.get(a)
                if cur is None or prob > cur[0]:
                    best[a] = (prob, path)
                if key not in kids:
                    expand(key, a, depth)
                if depth >= cfg.max_hops:
                    break
            reward = min(1.0, math.exp(max(logp - math.log(ref + EPS), -20.0)))
            for k, a in trail:
                N[(k, a)] += 1
                W[(k, a)] += reward
                N[k] += 1
        return self._topn(best), expanded

    # ------------------------------------------------------------ 汇总
    def _topn(self, best):
        items = sorted(best.items(), key=lambda x: -x[1][0])[: self.cfg.top_n]
        return {u: (p, pth) for u, (p, pth) in items}

    def search_term(self, zh_word, mode="puct"):
        if mode == "astar":
            return self.astar(zh_word)
        if mode in ("mcts", "puct"):
            return self._mcts(zh_word, mode)
        raise ValueError(f"unknown mode {mode}")

    def search(self, query_terms, mode="puct", term_weights=None):
        """返回 (expanded_query, per_term_paths, stats)。

        expanded_query: {维吾尔语词: 路径概率}，作为 BM25 的查询侧权重。
        term_weights: 可选的查询词权重（如中文 IDF），用于区分不同查询词的判别力。
        """
        agg = defaultdict(float)
        paths = defaultdict(dict)
        total_exp = 0
        for c in query_terms:
            found, exp = self.search_term(c, mode)
            total_exp += exp
            wt = 1.0 if term_weights is None else term_weights.get(c, 1.0)
            for u, (p, pth) in found.items():
                agg[u] += wt * p
                paths[u][c] = pth
        return dict(agg), paths, {"expanded": total_exp}
