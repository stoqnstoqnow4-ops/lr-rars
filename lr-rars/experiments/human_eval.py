#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""人工评估汇总：读取 results/human_eval_annotations.csv，输出统计与论文表格数据。

用法：
    python experiments/human_eval.py                 # 汇总并打印
    python experiments/human_eval.py --export-json   # 写出 results/human_eval.json
"""
import argparse
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHEET = os.path.join(ROOT, "results", "human_eval_sheet.csv")
ANNOT = os.path.join(ROOT, "results", "human_eval_annotations.csv")


def load(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def summarize(rows):
    sem = [float(r["语义正确性(1-5)"]) for r in rows if r.get("语义正确性(1-5)")]
    flu = [float(r["翻译流畅度(1-5)"]) for r in rows if r.get("翻译流畅度(1-5)")]
    conf = [float(r["置信度"]) for r in rows if r.get("置信度")]

    def mean(v):
        return round(sum(v) / len(v), 4) if v else None

    def rate(v, thr=4):
        return round(sum(1 for x in v if x >= thr) / len(v), 4) if v else None

    # 置信度与语义正确性的相关性（Spearman）
    rho = None
    paired = [(float(r["置信度"]), float(r["语义正确性(1-5)"]))
              for r in rows if r.get("置信度") and r.get("语义正确性(1-5)")]
    if len(paired) >= 5:
        def rank(vals):
            order = sorted(range(len(vals)), key=lambda i: vals[i])
            rk = [0.0] * len(vals)
            i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                    j += 1
                avg = (i + j) / 2 + 1
                for k in range(i, j + 1):
                    rk[order[k]] = avg
                i = j + 1
            return rk
        a = [p[0] for p in paired]
        b = [p[1] for p in paired]
        ra, rb = rank(a), rank(b)
        n = len(ra)
        ma, mb = sum(ra) / n, sum(rb) / n
        num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
        da = sum((x - ma) ** 2 for x in ra) ** 0.5
        db = sum((y - mb) ** 2 for y in rb) ** 0.5
        rho = round(num / (da * db), 4) if da and db else None

    return {
        "标注条数": len(rows),
        "语义正确性均值": mean(sem),
        "翻译流畅度均值": mean(flu),
        "语义正确性≥4占比": rate(sem),
        "翻译流畅度≥4占比": rate(flu),
        "系统平均置信度": mean(conf),
        "置信度与语义正确性的Spearman相关": rho,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-json", action="store_true")
    args = ap.parse_args()

    sheet = load(SHEET)
    rows = load(ANNOT)
    if not rows:
        print(f"尚无标注结果。请先启动 serve.py，在「人工评估」页完成标注，"
              f"或直接填写 {ANNOT}")
        print(f"待标注条目数：{len(sheet)}")
        return
    out = summarize(rows)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.export_json:
        with open(os.path.join(ROOT, "results", "human_eval.json"), "w",
                  encoding="utf-8", newline="\n") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print("已写出 results/human_eval.json")


if __name__ == "__main__":
    main()
