#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成论文插图（矢量 SVG + PDF，同时输出 PNG 供 Word 内嵌）。

用法：
    python experiments/make_figs.py
输出：results/fig1_framework.svg/pdf/png ... results/fig5_abstention.svg/pdf/png
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 8

OUT = os.path.join(ROOT, "results")
CM = 1 / 2.54
W = 8.0 * CM  # 期刊要求图宽不超过 8 cm


def save(fig, name):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight",
                    dpi=300)
    plt.close(fig)
    print(f"[fig] {name}")


# ------------------------------------------------------------ 图1 系统框架
def fig_framework():
    fig, ax = plt.subplots(figsize=(W * 2.0, W * 1.15))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", ec="#333333"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                    linewidth=0.8, edgecolor=ec, facecolor=fc))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.2)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=7, linewidth=0.8,
                                     color="#444444"))

    box(0.2, 4.7, 1.9, 0.8, "中文查询")
    box(0.2, 3.4, 1.9, 0.8, "维汉平行语料\n(Tatoeba)")
    box(2.5, 3.4, 2.2, 0.8, "无监督后缀挖掘\n+ 轻量词干器", fc="#f2f6fb")
    box(2.5, 2.1, 2.2, 0.8, "IBM Model 1\n词/字/反向词典", fc="#f2f6fb")
    box(5.1, 3.4, 2.4, 0.8, "双语异构图\nC—U—U—S", fc="#f2f6fb")
    box(7.9, 3.4, 2.4, 0.8, "路径搜索\nA* / MCTS / PUCT", fc="#eaf3ea")
    box(4.9, 1.9, 2.8, 0.8, "五路检索信号\nBM25·TM·反向·PRF·路径", fc="#f2f6fb")
    box(7.9, 1.9, 2.4, 0.8, "RRF 融合", fc="#eaf3ea")
    box(4.9, 0.4, 2.8, 0.8, "逻辑回归校准", fc="#fdf3e3")
    box(7.9, 0.4, 2.4, 0.8, "Top-K 结果\n证据链·置信度", fc="#ffffff")

    arrow(2.1, 5.1, 5.1, 4.2)
    arrow(2.1, 3.8, 2.5, 3.8)
    arrow(2.1, 3.6, 2.5, 2.5)
    arrow(4.7, 3.8, 5.1, 3.8)
    arrow(4.7, 2.5, 4.9, 2.4)
    arrow(7.5, 3.8, 7.9, 3.8)
    arrow(6.3, 3.4, 6.3, 2.7)
    arrow(9.1, 3.4, 9.1, 2.7)
    arrow(7.7, 2.3, 7.9, 2.3)
    arrow(6.3, 1.9, 6.3, 1.2)
    arrow(7.7, 0.8, 7.9, 0.8)
    save(fig, "fig1_framework")


# ------------------------------------------------------------ 图2 主结果
def fig_main(m):
    names = ["词典直译+BM25", "翻译模型(IBM-1)", "反向对齐一致性",
             "伪相关反馈", "多跳路径搜索(PUCT)", "LR-RARS(本文)"]
    short = ["词典直译\n+BM25", "翻译模型\nIBM-1", "反向对齐\n一致性",
             "伪相关\n反馈", "多跳路径\n搜索PUCT", "LR-RARS\n(本文)"]
    r1 = [m["main"][n]["R@1"] for n in names]
    mrr = [m["main"][n]["MRR"] for n in names]
    fig, ax = plt.subplots(figsize=(W, W * 0.85))
    x = range(len(names))
    ax.bar([i - 0.2 for i in x], r1, width=0.4, label="R@1",
           color="#4c72b0", edgecolor="black", linewidth=0.4)
    ax.bar([i + 0.2 for i in x], mrr, width=0.4, label="MRR",
           color="#dd8452", edgecolor="black", linewidth=0.4)
    ax.set_xticks(list(x))
    ax.set_xticklabels(short, fontsize=6.0)
    ax.set_ylabel("指标值")
    ax.set_ylim(0, max(mrr) * 1.32)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper left")
    ax.grid(axis="y", ls=":", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    save(fig, "fig2_main")


# ------------------------------------------------------------ 图3 搜索器效率
def fig_search(m):
    fig, ax = plt.subplots(figsize=(W, W * 0.72))
    for mode, marker in (("astar", "o"), ("mcts", "s"), ("puct", "^")):
        p = m["search"][mode]["路径单信号"]
        ax.scatter(p["avg_expanded"], p["MRR"], marker=marker, s=42,
                   label=mode.upper(), edgecolor="black", linewidth=0.5)
        ax.annotate(mode.upper(), (p["avg_expanded"], p["MRR"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("平均展开节点数")
    ax.set_ylabel("MRR")
    ax.grid(ls=":", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    save(fig, "fig3_search")


# ------------------------------------------------------------ 图4 校准
def fig_calibration(m):
    cal = m["calibration"]
    fig, ax = plt.subplots(figsize=(W, W * 0.78))
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="gray", label="理想校准")
    for key, name, style in (("raw", "未校准", "o-"), ("lr", "逻辑回归校准", "s-")):
        xs, ys, _ = cal["reliability"][key]
        if xs:
            ax.plot(xs, ys, style, markersize=3.5, lw=1.0, label=name)
    ax.set_xlabel("预测置信度")
    ax.set_ylabel("实际正确率")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(ls=":", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    save(fig, "fig4_calibration")


# ------------------------------------------------------------ 图5 拒识
def fig_abstention(m):
    cov = m["calibration"]["拒识曲线"]
    fig, ax = plt.subplots(figsize=(W, W * 0.72))
    ax.plot([c["coverage"] * 100 for c in cov], [c["accuracy"] * 100 for c in cov],
            "o-", markersize=4, lw=1.0, color="#4c72b0")
    ax.set_xlabel("保留比例 / %")
    ax.set_ylabel("候选集内准确率 / %")
    ax.grid(ls=":", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    save(fig, "fig5_abstention")


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "metrics.json"), encoding="utf-8") as f:
        m = json.load(f)
    fig_framework()
    fig_main(m)
    fig_search(m)
    fig_calibration(m)
    fig_abstention(m)


if __name__ == "__main__":
    main()
