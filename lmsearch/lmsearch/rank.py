"""チャンク分割と関連度ランキング。

日本語は形態素解析器を入れずに「CJK文字バイグラム + ASCII単語」でトークン化する。
MeCab/Sudachi 無しで実用的な BM25 が組めるので、依存を増やさずに済む。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_ASCII = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+#-]*")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]+")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    toks = _ASCII.findall(text)
    for run in _CJK.findall(text):
        if len(run) == 1:
            toks.append(run)
        else:
            toks.extend(run[i:i + 2] for i in range(len(run) - 1))  # 文字バイグラム
    return toks


@dataclass
class Chunk:
    doc_id: int
    text: str
    score: float = 0.0


def split_chunks(text: str, size: int, overlap: int) -> list[str]:
    """段落境界を尊重しつつ size 文字前後に切る。"""
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paras:
        if len(p) > size:  # 長すぎる段落は強制分割
            if buf:
                chunks.append(buf)
                buf = ""
            for i in range(0, len(p), size - overlap):
                chunks.append(p[i:i + size])
            continue
        if len(buf) + len(p) + 1 > size:
            chunks.append(buf)
            buf = buf[-overlap:] + "\n" + p if overlap else p
        else:
            buf = f"{buf}\n{p}" if buf else p
    if buf:
        chunks.append(buf)
    return [c for c in chunks if len(c) >= 40]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.n = len(docs)
        self.avgdl = sum(len(d) for d in docs) / self.n if self.n else 0.0
        self.tf = [Counter(d) for d in docs]
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {
            t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()
        }

    def score(self, query: list[str]) -> list[float]:
        out = []
        for i in range(self.n):
            tf, dl, s = self.tf[i], len(self.docs[i]), 0.0
            for t in query:
                f = tf.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            out.append(s)
        return out


def rank_chunks(query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
    if not chunks:
        return []
    corpus = [tokenize(c.text) for c in chunks]
    scores = BM25(corpus).score(tokenize(query))
    for c, sc in zip(chunks, scores):
        c.score = sc
    ranked = sorted(chunks, key=lambda c: c.score, reverse=True)
    return ranked[:top_k]


async def rerank_with_embeddings(query: str, chunks: list[Chunk], client, model: str) -> list[Chunk]:
    """LM Studio の /v1/embeddings で再ランクする(任意)。失敗したら素通し。"""
    try:
        texts = [query] + [c.text for c in chunks]
        r = await client.post("/embeddings", json={"model": model, "input": texts})
        r.raise_for_status()
        vecs = [d["embedding"] for d in r.json()["data"]]
        qv, dvs = vecs[0], vecs[1:]

        def cos(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a)) or 1.0
            nb = math.sqrt(sum(x * x for x in b)) or 1.0
            return dot / (na * nb)

        for c, v in zip(chunks, dvs):
            c.score = cos(qv, v)
        return sorted(chunks, key=lambda c: c.score, reverse=True)
    except Exception:
        return chunks
