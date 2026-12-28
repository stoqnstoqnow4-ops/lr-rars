# LR-RARS：面向低资源语言的检索增强推理系统

面向维吾尔语 ⇄ 中文的跨语言检索增强推理系统。全部数据来自 Tatoeba 公开语料（CC BY 2.0 FR），
在 1935 条维汉平行句对上完成词干器挖掘、三源对齐词典训练、双语异构图构建、
多跳对齐路径搜索（A\* / MCTS / PUCT）、五路信号倒数秩融合与逻辑回归置信度校准。

课程论文：`output/202425220704_胡天博_面向低资源语言的检索增强推理系统.docx`

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 构建语料（data/raw/ 已有原始文件时离线可跑；加 --download 强制重新下载）
python tools/fetch_data.py

# 2. 跑全部实验（约 8 分钟，无 GPU）
python experiments/run_all.py

# 3. 生成论文插图
python experiments/make_figs.py

# 4. 启动演示服务
python serve.py --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

## 目录结构

```
lr_rars/
  textutil.py   中文 NFKC/繁简归一 + jieba 分词；维吾尔语字母异体归一、词级切分、字符 n-gram
  stemmer.py    无监督后缀挖掘 + 轻量词干器（分布证据）
  lexicon.py    IBM Model 1（EM）词对齐；词级正向 / 字级正向 / 词级反向三本词典
  graph.py      BM25 倒排索引、PMI 共现图、双语异构图 C—U—U—S
  search.py     路径概率模型 + A* / MCTS / PUCT 三种搜索器
  system.py     五路检索信号、候选生成、结构特征抽取
  evaluate.py   排序指标、RRF/网格/GA 融合、逻辑回归 / Platt / 温度缩放校准、ECE/Brier/AUC
  augment.py    大模型数据增强（OpenAI 兼容 / 缓存回放 / 规则回退三后端）
  dataset.py    语料加载、训练/开发/测试划分、中文 IDF
tools/fetch_data.py       从 Tatoeba 导出文件构建 data/corpus/pairs.tsv
experiments/run_all.py    9 步全流程实验，落盘 results/metrics.json 与 results/model.json
experiments/make_figs.py  生成 results/fig1~fig5 的 SVG / PDF / PNG
experiments/human_eval.py 汇总人工标注，输出均值、≥4 占比、置信度 Spearman 相关
serve.py + web/           演示服务与前端（检索演示 / 实验结果 / 人工评估 / 系统概况）
data/corpus/pairs.tsv     1935 条维汉句对
data/corpus/lexicon_*.tsv 三本对齐词典（word 1690 / char 1150 / rev 2487）
data/queries/queries_llm.jsonl  101 条大模型生成的自然语言问题（含同义改写）
results/                  指标、模型参数、插图、人工评估标注表
```

## 数据来源与许可

Tatoeba（https://tatoeba.org），许可协议 CC BY 2.0 FR。
按语言导出文件：`uig_sentences.tsv.bz2`、`cmn_sentences.tsv.bz2`、`uig-cmn_links.tsv.bz2`，
下载地址 `https://downloads.tatoeba.org/exports/per_language/`。
语料本身不随仓库分发，用 `tools/fetch_data.py` 重新获取即可复现。

## 演示服务接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/info` | 数据集与系统概况 |
| POST | `/api/query` | `{"text": "...", "mode": "puct", "topk": 8}` |
| GET | `/api/metrics` | `results/metrics.json` |
| GET | `/api/annotate` | 待标注条目 |
| POST | `/api/annotate` | `{"qid": "...", "sem": 4, "flu": 5, "who": "..."}` |

## 大模型数据增强

`lr_rars/augment.py` 提供三个后端：

- `openai`：真实调用路径，需 `--base-url` 与环境变量 `LRRARS_API_KEY`；
- `cache`：回放 `data/queries/queries_llm.jsonl` 中已落盘的结果，**仓库默认**，无密钥也能复现；
- `rule`：无大模型时的确定性模板回退，仅用于流程自检。

## 人工评估

`results/human_eval_sheet.csv` 是待标注表。可在演示服务「人工评估」页打分，
或直接填写 CSV 后运行：

```bash
python experiments/human_eval.py
```

## 主要实验结果（测试集 · 自动短语查询 300 条）

| 方法 | R@1 | R@5 | R@10 | R@50 | MRR |
|---|---|---|---|---|---|
| 词典直译 + BM25 | 0.063 | 0.360 | 0.487 | 0.700 | 0.193 |
| 翻译模型（IBM-1） | 0.097 | 0.220 | 0.263 | 0.407 | 0.156 |
| 反向对齐一致性 | 0.017 | 0.160 | 0.240 | 0.377 | 0.089 |
| 伪相关反馈 | 0.087 | 0.303 | 0.467 | 0.617 | 0.194 |
| 多跳路径搜索（PUCT） | 0.070 | 0.347 | 0.467 | 0.667 | 0.193 |
| **LR-RARS（本文）** | **0.103** | 0.297 | 0.423 | 0.630 | **0.200** |

置信度校准：未校准 ECE 0.4453 → 逻辑回归校准 ECE 0.0016，AUC 0.7486 → 0.8263。

完整指标见 `results/metrics.json`，运行日志见 `results/run_all.log`。

## 上传到 GitHub

```bash
cd lr-rars
git init
git add .
git commit -m "LR-RARS: retrieval-augmented reasoning system for low-resource languages"
git branch -M main
git remote add origin https://github.com/<你的用户名>/lr-rars.git
git push -u origin main
```

上传后把仓库地址填进论文第 5 节与封面的「Github 网址」两处 `【待填】`。
建议在仓库设置里补一份 `LICENSE`（代码 MIT、语料遵循 Tatoeba 的 CC BY 2.0 FR）。
