# -*- coding: utf-8 -*-
"""文本规范化与切分。

维吾尔语（Uyghur, ISO 639-3: uig）在 Tatoeba 中使用阿拉伯字母书写，属黏着语，
词干后常接多层附加成分；本文统一用「词 + 字符 n-gram」双粒度表示来缓解形态变化。
中文侧使用 jieba 分词，并做繁简归一。
"""
import re
import unicodedata

try:
    import zhconv
except Exception:  # pragma: no cover
    zhconv = None

try:
    import jieba
    jieba.setLogLevel(60)
except Exception:  # pragma: no cover
    jieba = None

# ---------------------------------------------------------------- 中文

_ZH_PUNCT = re.compile(
    r"[\s\u3000\u3001-\u303f\uff00-\uffef!-/:-@\[-`{-~"
    r"“”‘’《》〈〉「」『』【】（）—…·～、。，；：？！“”]"
)

ZH_STOPWORDS = set(
    """的 了 和 是 在 我 有 你 他 她 它 我们 你们 他们 这 那 之 与 及 或 而 但 就 都 也 还 又
    很 更 最 被 把 让 给 向 从 到 对 于 为 以 因 由 是 也 都 就 而 却 并 且 或 呢 吗 吧 啊 哦 嗯
    一个 一些 什么 怎么 怎样 这 那 里 上 下 中 内 外 前 后 时 后 来 去 说 看 做 要 想 会 能 可以
    没有 不是 不要 不能 不会 就是 还是 或者 如果 因为 所以 但是 虽然 然后 已经 正在 将要""".split()
)


def normalize_zh(text):
    """繁简归一 + 全角转半角 + 去空白。"""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    if zhconv is not None:
        text = zhconv.convert(text, "zh-cn")
    return text.strip()


def tokenize_zh(text, keep_stopwords=False, min_len=1):
    text = normalize_zh(text)
    if not text:
        return []
    if jieba is not None:
        raw = jieba.lcut(text)
    else:  # 兜底：按字切
        raw = list(text)
    out = []
    for tok in raw:
        tok = tok.strip()
        if not tok or _ZH_PUNCT.search(tok):
            continue
        if len(tok) < min_len:
            continue
        if not keep_stopwords and tok in ZH_STOPWORDS:
            continue
        out.append(tok)
    return out


# ---------------------------------------------------------------- 维吾尔语

_UG_PUNCT = re.compile(
    r"[\s\u0600-\u0605\u060c\u061b\u061f\u0640\u066a-\u066d\u06d4"
    r"«»‹›\"'()\[\]{}.,;:!?\-–—/\\]+"
)

# 阿拉伯字母常见异体归一（维吾尔文用阿拉伯字母表的扩展形式）
_UG_MAP = {
    "\u064a": "\u0649",  # ي -> ى
    "\u0643": "\u0643",
    "\u0623": "\u0627",
    "\u0625": "\u0627",
    "\u0622": "\u0627",
    "\u0629": "\u0647",
    "\u06cc": "\u0649",
    "\u06a9": "\u0643",
}


def normalize_ug(text):
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    return "".join(_UG_MAP.get(ch, ch) for ch in text).strip()


def tokenize_ug(text):
    """词级切分：按空白切开后剥离标点与附着符号。"""
    text = normalize_ug(text)
    if not text:
        return []
    toks = []
    for tok in _UG_PUNCT.split(text):
        tok = tok.strip("\u0640")  # 去掉 tatweel
        if len(tok) >= 2:
            toks.append(tok)
    return toks


def char_ngrams(tokens, ns=(3, 4, 5)):
    """词内字符 n-gram，用于缓解黏着语形态变化导致的词表稀疏。"""
    out = []
    for tok in tokens:
        padded = f"<{tok}>"
        for n in ns:
            if len(padded) < n:
                continue
            for i in range(len(padded) - n + 1):
                out.append(padded[i : i + n])
    return out


def ug_features(text, use_ngrams=True, stemmer=None):
    """维吾尔语句子的检索特征集合（词干 + 字符 n-gram）。"""
    toks = tokenize_ug(text)
    if stemmer is not None:
        toks = [stemmer.stem(t) for t in toks]
    if use_ngrams:
        return toks + char_ngrams(toks)
    return toks
