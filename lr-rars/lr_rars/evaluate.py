# -*- coding: utf-8 -*-
"""评测指标、特征融合与置信度校准。

* 排序指标：Recall@k、MRR、mAP
* 融合：线性加权（权重由遗传算法在开发集上搜索）
* 校准：逻辑回归（Platt 扩展）+ 温度缩放对照，指标为 ECE、Brier、AUC
"""
import math
import random

import numpy as np


# ------------------------------------------------------------------ 排序指标
def rank_of(cands, did, key=None, weights=None, names=None):
    if weights is not None:
        order = sorted(cands, key=lambda c: -sum(w * c[n] for w, n in zip(weights, names)))
    else:
        order = sorted(cands, key=lambda c: -c[key])
    for i, c in enumerate(order):
        if c["did"] == did:
            return i
    return None


def rank_metrics(ranks, ks=(1, 5, 10, 50)):
    n = max(len(ranks), 1)
    out = {}
    for k in ks:
        out[f"R@{k}"] = sum(1 for r in ranks if r is not None and r < k) / n
    out["MRR"] = sum(1.0 / (r + 1) for r in ranks if r is not None) / n
    out["mAP"] = out["MRR"]  # 单正例场景下 mAP 与 MRR 等价
    out["无候选"] = sum(1 for r in ranks if r is None) / n
    return out


# ------------------------------------------------------------------ 融合
def fuse(cands, weights, names):
    for c in cands:
        c["fused"] = sum(w * c[n] for w, n in zip(weights, names))
    return cands


def eval_fusion(packs, weights, names, ks=(1, 5, 10, 50)):
    ranks = []
    for q, res in packs:
        cands = res["cands"]
        order = sorted(cands, key=lambda c: -sum(w * c[n] for w, n in zip(weights, names)))
        r = next((i for i, c in enumerate(order) if c["did"] == q["did"]), None)
        ranks.append(r)
    return rank_metrics(ranks, ks)


# ------------------------------------------------------------------ 遗传算法
def ga_optimize(obj, dim, pop=24, gens=20, seed=0, lo=0.0, hi=2.0, elite=2):
    """最大化 obj(w)。返回 (best_w, best_score)。"""
    rng = random.Random(seed)
    population = [[rng.uniform(lo, hi) for _ in range(dim)] for _ in range(pop)]
    scored = [(obj(w), w) for w in population]
    for g in range(gens):
        scored.sort(key=lambda x: -x[0])
        nxt = [w for _, w in scored[:elite]]
        while len(nxt) < pop:
            a = min(rng.sample(scored, 3), key=lambda x: -x[0])[1]
            b = min(rng.sample(scored, 3), key=lambda x: -x[0])[1]
            child = [a[i] if rng.random() < 0.5 else b[i] for i in range(dim)]
            for i in range(dim):
                if rng.random() < 0.25:
                    child[i] = min(hi, max(lo, child[i] + rng.gauss(0, 0.25)))
            nxt.append(child)
        scored = [(obj(w), w) for w in nxt]
    scored.sort(key=lambda x: -x[0])
    return scored[0][1], scored[0][0]


# ------------------------------------------------------------------ 校准
def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


class LogisticCalibrator:
    """L2 正则逻辑回归（梯度下降），用于把融合分映射为置信度。"""

    def __init__(self, l2=1e-3, lr=0.5, iters=800, seed=0):
        self.l2, self.lr, self.iters, self.seed = l2, lr, iters, seed
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-8
        Z = (X - self.mu) / self.sd
        w = np.zeros(d)
        b = 0.0
        idx = np.arange(n)
        for _ in range(self.iters):
            p = sigmoid(Z @ w + b)
            grad = Z.T @ (p - y) / n + self.l2 * w
            gb = float((p - y).mean())
            w -= self.lr * grad
            b -= self.lr * gb
        self.w, self.b = w, b
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        Z = (X - self.mu) / self.sd
        return sigmoid(Z @ self.w + self.b)


class TemperatureScaling:
    """只学一个温度参数 T，把分数 s 映射为 σ(s/T)。"""

    def __init__(self, iters=400, lr=0.05):
        self.iters, self.lr = iters, lr
        self.T = 1.0

    def fit(self, s, y):
        """最小化交叉熵。dL/dT = -(1/T^2)·mean((p-y)·s)，故 T ← T + lr·mean((p-y)·s)/T^2。"""
        s = np.asarray(s, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        T = 1.0
        for _ in range(self.iters):
            p = sigmoid(s / T)
            grad = float(np.mean((p - y) * s) / (T * T))
            T = min(50.0, max(1e-3, T + self.lr * grad))
        self.T = T
        return self

    def predict(self, s):
        return sigmoid(np.asarray(s, dtype=np.float64) / self.T)


class PlattScaling:
    """Platt 缩放：p = σ(a·s + b)。相比纯温度缩放多一个偏置项，
    可修正「候选集内正例率极低」造成的基率偏移。"""

    def __init__(self, iters=600, lr=0.1):
        self.iters, self.lr = iters, lr
        self.a, self.b = 1.0, 0.0

    def fit(self, s, y):
        s = np.asarray(s, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        a, b = 1.0, 0.0
        for _ in range(self.iters):
            p = sigmoid(a * s + b)
            ga = float(np.mean((p - y) * s))
            gb = float(np.mean(p - y))
            a -= self.lr * ga
            b -= self.lr * gb
        self.a, self.b = a, b
        return self

    def predict(self, s):
        return sigmoid(self.a * np.asarray(s, dtype=np.float64) + self.b)


def ece(probs, labels, n_bins=10):
    """期望校准误差（等宽分箱）。"""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    n = len(probs)
    if n == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    err = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs < hi if i < n_bins - 1 else probs <= hi)
        if not mask.any():
            continue
        err += mask.sum() / n * abs(probs[mask].mean() - labels[mask].mean())
    return float(err)


def brier(probs, labels):
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    return float(np.mean((probs - labels) ** 2))


def roc_auc(probs, labels):
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    order = np.argsort(probs)
    ranks = np.empty(len(probs), dtype=np.float64)
    ranks[order] = np.arange(1, len(probs) + 1)
    # 处理并列
    _, inv, cnt = np.unique(probs, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(cnt))
        np.add.at(sums, inv, ranks)
        ranks = (sums / cnt)[inv]
    n_pos = float((labels == 1).sum())
    n_neg = float((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def reliability_curve(probs, labels, n_bins=10):
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys, ns = [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs < hi if i < n_bins - 1 else probs <= hi)
        if not mask.any():
            continue
        xs.append(float(probs[mask].mean()))
        ys.append(float(labels[mask].mean()))
        ns.append(int(mask.sum()))
    return xs, ys, ns
