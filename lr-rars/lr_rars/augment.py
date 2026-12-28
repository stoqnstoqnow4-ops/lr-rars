# -*- coding: utf-8 -*-
"""大模型数据增强：把中文陈述句改写为自然语言问题与同义改写。

三个后端
--------
* ``openai``  OpenAI 兼容的 Chat Completions 接口（需 ``--base-url`` 与 ``--api-key``，
  可用环境变量 ``LRRARS_API_KEY``）；这是「集成大模型」的真实调用路径。
* ``cache``   回放 data/queries/queries_llm.jsonl 中已落盘的生成结果，
  仓库默认使用该后端，保证实验在无 API Key 的机器上也能复现。
* ``rule``    无大模型时的确定性规则回退（模板改写），仅用于流程自检。

生成结果统一落盘为 JSONL：{"qid","did","split","src","query","aug":[...]}
"""
import json
import os
import re
import urllib.request

PROMPT = (
    "请把下面这句中文陈述句改写成 1 个自然语言问题，并再给出 2 个不同说法的问题。"
    "要求：保持原意、问题应当能由原句回答、只输出问题本身、每行一个、不要编号。\n"
    "原句：{sent}"
)


# ------------------------------------------------------------ 后端
class OpenAIBackend:
    name = "openai"

    def __init__(self, base_url, api_key, model, timeout=60):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def generate(self, prompt):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


class CacheBackend:
    """回放已落盘的大模型生成结果。"""

    name = "cache"

    def __init__(self, path):
        self.items = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.items.append(json.loads(line))

    def by_did(self):
        return {it["did"]: it for it in self.items}

    def generate(self, prompt):  # pragma: no cover - 缓存后端不实际调用
        raise NotImplementedError("cache 后端只回放，不发起请求")


class RuleBackend:
    """无大模型时的规则回退：按句末标点与疑问词模板改写。"""

    name = "rule"

    TEMPLATES = [
        "关于「{core}」，这句话说了什么？",
        "{core}的情况是怎样的？",
        "这句话里提到的{core}是指什么？",
    ]

    def generate(self, prompt):
        sent = prompt.rsplit("原句：", 1)[-1].strip()
        core = re.sub(r"[。！？.!?]", "", sent)
        if len(core) > 12:
            core = core[:12]
        return "\n".join(t.format(core=core) for t in self.TEMPLATES)


def parse_lines(text):
    out = []
    for line in text.splitlines():
        line = line.strip()
        line = re.sub(r"^\s*[\d]+[.、)]\s*", "", line)
        line = re.sub(r"^[-*]\s*", "", line)
        if line:
            out.append(line)
    return out


# ------------------------------------------------------------ 主流程
def augment(rows, backend, split, out_path, max_items=None):
    """对给定句对生成问题与改写，落盘 JSONL。"""
    cache = backend.by_did() if isinstance(backend, CacheBackend) else {}
    items = []
    for i, r in enumerate(rows):
        if max_items and i >= max_items:
            break
        did = r["id"]
        if did in cache:
            items.append(cache[did])
            continue
        text = backend.generate(PROMPT.format(sent=r["zh"]))
        lines = parse_lines(text)
        if not lines:
            continue
        items.append({
            "qid": f"llm-{split}-{did}",
            "did": did,
            "split": split,
            "src": backend.name,
            "query": lines[0],
            "aug": lines[1:3],
        })
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return items


def _main():
    import argparse

    ap = argparse.ArgumentParser(description="大模型数据增强")
    ap.add_argument("--backend", default="cache", choices=["openai", "cache", "rule"])
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--base-url", default=os.environ.get("LRRARS_BASE_URL", ""))
    ap.add_argument("--model", default=os.environ.get("LRRARS_MODEL", "gpt-4o-mini"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    from .dataset import load_pairs, make_splits

    rows = load_pairs(os.path.join(root, "data", "corpus", "pairs.tsv"))
    tr, dv, te = make_splits(rows)
    target = {"train": tr, "dev": dv, "test": te}[args.split]
    out = args.out or os.path.join(root, "data", "queries", f"queries_{args.backend}.jsonl")

    if args.backend == "openai":
        key = os.environ.get("LRRARS_API_KEY", "")
        if not args.base_url or not key:
            raise SystemExit("需要 --base-url 与环境变量 LRRARS_API_KEY")
        backend = OpenAIBackend(args.base_url, key, args.model)
    elif args.backend == "cache":
        backend = CacheBackend(os.path.join(root, "data", "queries", "queries_llm.jsonl"))
    else:
        backend = RuleBackend()

    items = augment(target, backend, args.split, out, args.max_items)
    print(f"[augment] 后端={backend.name} 生成 {len(items)} 条 -> {out}")


if __name__ == "__main__":
    _main()
