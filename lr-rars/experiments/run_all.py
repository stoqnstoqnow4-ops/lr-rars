#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键复现全部实验：基线对比、消融、搜索器对比、校准分析、人工评估准备。

用法：
    python experiments/run_all.py            # 全量（约 3~6 分钟）
    python experiments/run_all.py --quick    # 小规模快速验证
输出：results/metrics.json、results/tables.md、results/human_eval_sheet.csv
"""
import argparse
import csv
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from lr_rars.dataset import build_auto_queries, load_queries  # noqa: E402
from lr_rars.evaluate import (  # noqa: E402
    LogisticCalibrator, PlattScaling, TemperatureScaling, brier, ece, ga_optimize,
    rank_metrics, reliability_curve, roc_auc,
)
from lr_rars.search import SearchConfig  # noqa: E402
from lr_rars.system import FEATURE_NAMES, build_system  # noqa: E402
from lr_rars.textutil import tokenize_zh  # noqa: E402

RANK_KEYS = ("path_norm", "bm25_norm", "tm_norm", "rev_norm", "prf_norm")


# ------------------------------------------------------------------ 工具
def collect(system, queries, mode="puct", n_cand=1000):
    packs = []
    t0 = time.time()
    exp = 0
    for q in queries:
        if q.get("terms"):
            res = system.query(terms=q["terms"], mode=mode, topk=100000, n_cand=n_cand)
        else:
            res = system.query(text=q["query"], mode=mode, topk=100000, n_cand=n_cand)
        exp += res["stats"].get("expanded", 0)
        packs.append((q, res))
    dt = time.time() - t0
    return packs, {"time_s": round(dt, 2),
                   "avg_expanded": round(exp / max(len(queries), 1), 1)}


def ranks_of(packs, weights, names=FEATURE_NAMES):
    ranks = []
    for q, res in packs:
        cands = res["cands"]
        order = sorted(cands, key=lambda c: -sum(w * c[n] for w, n in zip(weights, names)))
        ranks.append(next((i for i, c in enumerate(order) if c["did"] == q["did"]), None))
    return ranks


def metrics_of(ranks, extra=None):
    m = rank_metrics(ranks)
    m = {k: round(float(v), 4) for k, v in m.items()}
    if extra:
        m.update(extra)
    return m


def onehot(name):
    return [1.0 if n == name else 0.0 for n in FEATURE_NAMES]


RRF_SUBSETS = [
    ["path_norm"],
    ["path_norm", "bm25_norm"],
    ["path_norm", "tm_norm"],
    ["path_norm", "prf_norm"],
    ["path_norm", "bm25_norm", "tm_norm"],
    ["path_norm", "bm25_norm", "prf_norm"],
    ["path_norm", "tm_norm", "prf_norm"],
    ["path_norm", "bm25_norm", "tm_norm", "rev_norm", "prf_norm"],
]


def ranks_of_rrf(packs, keys, k=60):
    """倒数秩融合（RRF）：score(s) = Σ_signal 1/(k + rank_signal(s))。"""
    ranks = []
    for q, res in packs:
        cands = res["cands"]
        acc = {c["did"]: 0.0 for c in cands}
        for key in keys:
            order = sorted(cands, key=lambda c: -c[key])
            for r, c in enumerate(order):
                acc[c["did"]] += 1.0 / (k + r + 1)
        order = sorted(acc.items(), key=lambda x: -x[1])
        ranks.append(next((i for i, (did, _) in enumerate(order) if did == q["did"]), None))
    return ranks


def obj_dev(packs, n_folds=2):
    """两折交叉目标：把开发集切成两半分别算分再取平均，
    抑制遗传算法在单一开发集上的过拟合。"""
    folds = [packs[i::n_folds] for i in range(n_folds)]

    def obj(w):
        vals = []
        for f in folds:
            if not f:
                continue
            m = rank_metrics(ranks_of(f, w))
            vals.append(m["MRR"] + 0.5 * m["R@10"] + 0.5 * m["R@1"])
        return sum(vals) / max(len(vals), 1)
    return obj


def grid_search(packs, fixed_first=1.0, levels=(0.0, 0.25, 0.5, 1.0), n_free=4):
    """穷举网格搜索：只调 4 个检索信号权重，结构特征不参与排序。"""
    import itertools

    best, best_w = -1.0, None
    fn = obj_dev(packs)
    for combo in itertools.product(levels, repeat=n_free):
        w = [fixed_first] + list(combo) + [0.0] * (len(FEATURE_NAMES) - 1 - n_free)
        v = fn(w)
        if v > best:
            best, best_w = v, w
    return best_w, best


def build_xy(packs, score_fn, topn=30, names=FEATURE_NAMES):
    """构造校准数据：每个查询取融合分最高的 topn 个候选，正例为金标句。"""
    X, y, raw = [], [], []
    for q, res in packs:
        cands = res["cands"]
        if not cands:
            continue
        vals = score_fn(cands)
        order = sorted(range(len(cands)), key=lambda i: -vals[i])
        oov = q.get("oov", 0.0)
        for i in order[:topn]:
            c = cands[i]
            X.append([c[n] for n in names] + [oov])
            y.append(1.0 if c["did"] == q["did"] else 0.0)
            raw.append(vals[i])
    return (np.array(X, dtype=np.float64), np.array(y, dtype=np.float64),
            np.array(raw, dtype=np.float64))


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-dev", type=int, default=250)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()
    if args.quick:
        args.n_dev, args.n_test = 60, 80
    os.makedirs(args.out, exist_ok=True)

    print("== 1. 构建系统 ==")
    system = build_system(ROOT, verbose=True)
    for name in ("dev", "test"):
        for r in system.splits[name]:
            pass

    def with_oov(qs):
        out = []
        for q in qs:
            q = dict(q)
            terms = q.get("terms") or tokenize_zh(q.get("query", ""))
            q["terms"] = terms
            q["oov"] = sum(1 for t in terms if system.graph.is_oov(t)) / max(len(terms), 1)
            out.append(q)
        return out

    dev_auto = with_oov(build_auto_queries(system.splits["dev"], system.idf,
                                           n_queries=args.n_dev, seed=7))
    test_auto = with_oov(build_auto_queries(system.splits["test"], system.idf,
                                            n_queries=args.n_test, seed=42))
    llm_path = os.path.join(ROOT, "data", "queries", "queries_llm.jsonl")
    llm_all = load_queries(llm_path) if os.path.exists(llm_path) else []
    dev_llm = with_oov([q for q in llm_all if q["split"] == "dev"])
    test_llm = with_oov([q for q in llm_all if q["split"] == "test"])
    # 数据增强：把 dev 侧大模型改写也加入校准训练集
    aug_extra = []
    for q in dev_llm:
        for i, alt in enumerate(q.get("aug", [])):
            aug_extra.append(with_oov([{"qid": f"{q['qid']}-aug{i}", "did": q["did"],
                                        "query": alt, "src": "llm-aug"}])[0])
    print(f"查询集：dev 自动 {len(dev_auto)}、dev 大模型 {len(dev_llm)}"
          f"（增强 +{len(aug_extra)}）、test 自动 {len(test_auto)}、"
          f"test 大模型 {len(test_llm)}")

    res = {
        "dataset": {
            "语料句对": len(system.rows),
            "训练/开发/测试": {k: len(v) for k, v in system.splits.items()},
            "词典规模": {"词级正向": len(system.lexicon),
                        "字级正向": len(system.lexicon_char),
                        "词级反向": len(system.lexicon_rev)},
            "索引词项": len(system.index.inverted),
            "共现图词数": len(system.cooc.adj),
            "挖掘后缀": system.stemmer.describe(),
            "查询集": {"dev_auto": len(dev_auto), "dev_llm": len(dev_llm),
                      "aug": len(aug_extra), "test_auto": len(test_auto),
                      "test_llm": len(test_llm)},
        },
        "main": {}, "search": {}, "ablation": {}, "calibration": {},
    }

    cfg = SearchConfig(max_hops=2)
    print("== 2. 搜索器对比 ==")
    packs_dev = None
    for mode in ("astar", "mcts", "puct"):
        packs, stats = collect(system, test_auto, mode=mode)
        res["search"][mode] = {
            "路径单信号": metrics_of(ranks_of(packs, onehot("path_norm")), stats)}
        print(f"[{mode}] 路径单信号 R@1={res['search'][mode]['路径单信号']['R@1']:.3f} "
              f"R@10={res['search'][mode]['路径单信号']['R@10']:.3f} "
              f"MRR={res['search'][mode]['路径单信号']['MRR']:.3f} "
              f"耗时={stats['time_s']}s 平均展开={stats['avg_expanded']}")
        if mode == "puct":
            packs_test = packs
    packs_dev, _ = collect(system, dev_auto, mode="puct")

    print("== 3. 融合方式选择（仅在自动短语查询的开发集上选，避免分布偏移） ==")
    t0 = time.time()
    grid_w, grid_s = grid_search(packs_dev, fixed_first=1.0)
    print(f"网格搜索用时 {time.time() - t0:.1f}s  目标值={grid_s:.4f}")
    t0 = time.time()
    ga_w, ga_s = ga_optimize(
        lambda w: obj_dev(packs_dev)([1.0] + list(w) + [0.0] * 4),
        4, pop=20, gens=14, seed=0, lo=0.0, hi=1.5)
    ga_w = [1.0] + list(ga_w) + [0.0] * 4
    print(f"遗传算法用时 {time.time() - t0:.1f}s  目标值={ga_s:.4f}")
    rrf_best, rrf_s = None, -1.0
    for keys in RRF_SUBSETS:
        m = rank_metrics(ranks_of_rrf(packs_dev, keys))
        v = m["MRR"] + 0.5 * m["R@10"] + 0.5 * m["R@1"]
        if v > rrf_s:
            rrf_s, rrf_best = v, keys
    print(f"RRF 最优信号子集={rrf_best}  目标值={rrf_s:.4f}")
    cands_fusion = {"网格搜索": (grid_s, "linear", grid_w),
                    "遗传算法": (ga_s, "linear", ga_w),
                    "RRF": (rrf_s, "rrf", rrf_best)}
    pick = max(cands_fusion.items(), key=lambda kv: kv[1][0])
    fuse_name, (fuse_s, fuse_kind, fuse_param) = pick
    best_w = fuse_param if fuse_kind == "linear" else onehot("path_norm")
    print(f"采用：{fuse_name}")
    if fuse_kind == "linear":
        print("权重：", {n: round(w, 3) for n, w in zip(FEATURE_NAMES, best_w)})
    res["fusion_weights"] = {n: round(float(w), 4) for n, w in zip(FEATURE_NAMES, best_w)}
    res["fusion_choice"] = {"方法": fuse_name, "类型": fuse_kind,
                            "参数": fuse_param if fuse_kind == "rrf"
                            else {n: round(float(w), 4) for n, w in zip(FEATURE_NAMES, best_w)},
                            "开发集目标值": {k: round(v[0], 4) for k, v in cands_fusion.items()}}

    def rank_all(packs):
        if fuse_kind == "rrf":
            return ranks_of_rrf(packs, fuse_param)
        return ranks_of(packs, best_w)

    def fused_value(cands):
        if fuse_kind == "rrf":
            acc = {c["did"]: 0.0 for c in cands}
            for key in fuse_param:
                order = sorted(cands, key=lambda c: -c[key])
                for r, c in enumerate(order):
                    acc[c["did"]] += 1.0 / (60 + r + 1)
            return [acc[c["did"]] for c in cands]
        return [sum(w * c[n] for w, n in zip(best_w, FEATURE_NAMES)) for c in cands]

    print("== 4. 主结果（测试集·自动短语查询） ==")
    for name, key in [("词典直译+BM25", "bm25_norm"),
                      ("翻译模型(IBM-1)", "tm_norm"),
                      ("反向对齐一致性", "rev_norm"),
                      ("伪相关反馈", "prf_norm"),
                      ("多跳路径搜索(PUCT)", "path_norm")]:
        m = metrics_of(ranks_of(packs_test, onehot(key)))
        res["main"][name] = m
        print(f"{name:18s} R@1={m['R@1']:.3f} R@5={m['R@5']:.3f} "
              f"R@10={m['R@10']:.3f} R@50={m['R@50']:.3f} MRR={m['MRR']:.3f}")
    ours = metrics_of(rank_all(packs_test))
    res["main"]["LR-RARS(本文)"] = ours
    print(f"{'LR-RARS(本文)':18s} R@1={ours['R@1']:.3f} R@5={ours['R@5']:.3f} "
          f"R@10={ours['R@10']:.3f} R@50={ours['R@50']:.3f} MRR={ours['MRR']:.3f}")

    print("== 5. 大模型自然语言问题集 ==")
    if test_llm:
        packs_llm, stats_llm = collect(system, test_llm, mode="puct")
        for name, key in [("词典直译+BM25", "bm25_norm"), ("多跳路径搜索(PUCT)", "path_norm")]:
            m = metrics_of(ranks_of(packs_llm, onehot(key)), stats_llm)
            res["main"][f"[大模型问题] {name}"] = m
            print(f"[大模型问题] {name:18s} R@1={m['R@1']:.3f} R@10={m['R@10']:.3f} MRR={m['MRR']:.3f}")
        m = metrics_of(rank_all(packs_llm), stats_llm)
        res["main"]["[大模型问题] LR-RARS(本文)"] = m
        print(f"[大模型问题] {'LR-RARS(本文)':18s} R@1={m['R@1']:.3f} R@10={m['R@10']:.3f} MRR={m['MRR']:.3f}")

    print("== 6. 消融实验（从全部 5 路信号的 RRF 中逐一去掉一路） ==")
    full_keys = list(RANK_KEYS)
    res["ablation"]["全部5路RRF"] = metrics_of(ranks_of_rrf(packs_test, full_keys))
    print(f"{'全部5路RRF':14s} R@1={res['ablation']['全部5路RRF']['R@1']:.3f} "
          f"R@10={res['ablation']['全部5路RRF']['R@10']:.3f} "
          f"MRR={res['ablation']['全部5路RRF']['MRR']:.3f}")
    for name, drop in [("去掉路径搜索", "path_norm"), ("去掉翻译模型", "tm_norm"),
                       ("去掉反向对齐", "rev_norm"), ("去掉伪相关反馈", "prf_norm"),
                       ("去掉 BM25", "bm25_norm")]:
        keys = [k for k in full_keys if k != drop]
        m = metrics_of(ranks_of_rrf(packs_test, keys))
        res["ablation"][name] = m
        print(f"{name:14s} R@1={m['R@1']:.3f} R@10={m['R@10']:.3f} MRR={m['MRR']:.3f}")
    for hops in (1, 2, 3):
        system.searcher.cfg = SearchConfig(max_hops=hops)
        p, st = collect(system, test_auto, mode="puct")
        system.searcher.cfg = cfg
        m = metrics_of(rank_all(p), st)
        res["ablation"][f"最大跳数={hops}"] = m
        print(f"最大跳数={hops}     R@1={m['R@1']:.3f} R@10={m['R@10']:.3f} "
              f"MRR={m['MRR']:.3f} 平均展开={st['avg_expanded']}")

    print("== 7. 词干器消融 ==")
    sys2 = build_system(ROOT, verbose=False, force=True, use_stemmer=False)
    sys2.searcher.cfg = cfg
    p2, st2 = collect(sys2, test_auto, mode="puct")
    m2 = metrics_of(rank_all(p2), st2)
    res["ablation"]["去掉词干器"] = m2
    print(f"去掉词干器     R@1={m2['R@1']:.3f} R@10={m2['R@10']:.3f} MRR={m2['MRR']:.3f}")

    print("== 8. 置信度校准 ==")
    packs_cal = packs_dev + (collect(system, dev_llm + aug_extra, mode="puct")[0]
                             if dev_llm else [])
    Xd, yd, raw_d = build_xy(packs_cal, fused_value)
    Xt, yt, raw_t = build_xy(packs_test, fused_value)
    cal = LogisticCalibrator(l2=1e-2).fit(Xd, yd)
    p_lr = cal.predict(Xt)
    ts = TemperatureScaling().fit(raw_d, yd)
    p_ts = ts.predict(raw_t)
    pl = PlattScaling().fit(raw_d, yd)
    p_pl = pl.predict(raw_t)
    lo, hi = float(raw_d.min()), float(raw_d.max())
    p_raw = np.clip((raw_t - lo) / (hi - lo + 1e-9), 0, 1)

    res["calibration"] = {
        "未校准(线性映射)": {"ECE": round(ece(p_raw, yt), 4), "Brier": round(brier(p_raw, yt), 4),
                          "AUC": round(roc_auc(p_raw, yt), 4)},
        "温度缩放": {"ECE": round(ece(p_ts, yt), 4), "Brier": round(brier(p_ts, yt), 4),
                    "AUC": round(roc_auc(p_ts, yt), 4), "T": round(ts.T, 4)},
        "Platt缩放": {"ECE": round(ece(p_pl, yt), 4), "Brier": round(brier(p_pl, yt), 4),
                     "AUC": round(roc_auc(p_pl, yt), 4),
                     "a": round(pl.a, 4), "b": round(pl.b, 4)},
        "逻辑回归校准": {"ECE": round(ece(p_lr, yt), 4), "Brier": round(brier(p_lr, yt), 4),
                       "AUC": round(roc_auc(p_lr, yt), 4)},
        "系数": {n: round(float(v), 4) for n, v in zip(FEATURE_NAMES + ["oov"], cal.w)},
        "reliability": {"raw": reliability_curve(p_raw, yt),
                        "platt": reliability_curve(p_pl, yt),
                        "lr": reliability_curve(p_lr, yt)},
    }
    for k in ("未校准(线性映射)", "温度缩放", "Platt缩放", "逻辑回归校准"):
        v = res["calibration"][k]
        print(f"{k:16s} ECE={v['ECE']:.4f} Brier={v['Brier']:.4f} AUC={v['AUC']:.4f}")

    order = np.argsort(-p_lr)
    cov = []
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        k = max(1, int(len(order) * frac))
        cov.append({"coverage": frac, "accuracy": round(float(yt[order[:k]].mean()), 4)})
    res["calibration"]["拒识曲线"] = cov
    print("拒识曲线：", [(c["coverage"], c["accuracy"]) for c in cov])

    print("== 9. 人工评估标注表 ==")
    sheet = os.path.join(args.out, "human_eval_sheet.csv")
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "中文问题", "系统输出的维吾尔语句", "参考译文", "置信度",
                    "语义正确性(1-5)", "翻译流畅度(1-5)", "标注人"])
        base = test_llm if test_llm else test_auto
        packs_h, _ = collect(system, base, mode="puct")
        for q, r in packs_h:
            cands = r["cands"]
            if not cands:
                continue
            vals = fused_value(cands)
            top = cands[int(np.argmax(vals))]
            p = float(cal.predict(np.array([[top[n] for n in FEATURE_NAMES] + [q.get("oov", 0.0)]]))[0])
            gold = next((row["zh"] for row in system.rows if row["id"] == q["did"]), "")
            w.writerow([q["qid"], q.get("query", ""), top["ug"], gold, round(p, 4), "", "", ""])
    print(f"标注表 -> {sheet}")

    # 落盘推理所需构件，供 web 服务直接加载
    model = {
        "fusion": res["fusion_choice"],
        "calibrator": {
            "mu": [float(x) for x in cal.mu], "sd": [float(x) for x in cal.sd],
            "w": [float(x) for x in cal.w], "b": float(cal.b),
            "names": FEATURE_NAMES + ["oov"],
        },
        "search_cfg": cfg.as_dict(),
    }
    with open(os.path.join(args.out, "model.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(model, f, ensure_ascii=False, indent=2)

    out = os.path.join(args.out, "metrics.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n结果已写入 {out}")
    return res


if __name__ == "__main__":
    main()
