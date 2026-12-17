"""検索プロバイダ層。すべて同じ SearchResult のリストを返す。

新しいプロバイダを足したいときは async 関数を1つ書いて PROVIDERS に登録するだけ。
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from .config import Settings

log = logging.getLogger("lmsearch.search")


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str = ""
    engine: str = ""

    @property
    def domain(self) -> str:
        try:
            return urlparse(self.url).netloc.lower().removeprefix("www.")
        except Exception:
            return ""


# ---------------------------------------------------------------------------
# 個別プロバイダ
# ---------------------------------------------------------------------------
async def _searxng(client: httpx.AsyncClient, q: str, k: int, s: Settings):
    r = await client.get(
        f"{s.searxng_url.rstrip('/')}/search",
        params={"q": q, "format": "json", "language": s.search_lang, "safesearch": 0},
        timeout=20,
    )
    r.raise_for_status()
    out = []
    for x in r.json().get("results", [])[:k]:
        if x.get("url"):
            out.append(SearchResult(x.get("title", ""), x["url"], x.get("content", ""), "searxng"))
    return out


async def _brave(client: httpx.AsyncClient, q: str, k: int, s: Settings):
    if not s.brave_api_key:
        raise RuntimeError("BRAVE_API_KEY が未設定です")
    r = await client.get(
        "https://api.search.brave.com/res/v1/web/search",
        headers={"X-Subscription-Token": s.brave_api_key, "Accept": "application/json"},
        params={"q": q, "count": k, "search_lang": s.search_lang},
        timeout=20,
    )
    r.raise_for_status()
    return [
        SearchResult(x.get("title", ""), x["url"], x.get("description", ""), "brave")
        for x in r.json().get("web", {}).get("results", [])[:k]
        if x.get("url")
    ]


async def _tavily(client: httpx.AsyncClient, q: str, k: int, s: Settings):
    if not s.tavily_api_key:
        raise RuntimeError("TAVILY_API_KEY が未設定です")
    r = await client.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {s.tavily_api_key}"},
        json={"query": q, "max_results": k, "search_depth": "basic"},
        timeout=30,
    )
    r.raise_for_status()
    return [
        SearchResult(x.get("title", ""), x["url"], x.get("content", ""), "tavily")
        for x in r.json().get("results", [])[:k]
        if x.get("url")
    ]


async def _ddg(client: httpx.AsyncClient, q: str, k: int, s: Settings):
    """ddgs は同期ライブラリなのでスレッドに逃がす。レート制限に注意。"""
    def _run():
        from ddgs import DDGS
        with DDGS() as d:
            return list(d.text(q, max_results=k))

    rows = await asyncio.to_thread(_run)
    return [
        SearchResult(x.get("title", ""), x.get("href", ""), x.get("body", ""), "ddg")
        for x in rows
        if x.get("href")
    ]


async def _stub(client: httpx.AsyncClient, q: str, k: int, s: Settings):
    """テスト用。LMSEARCH_STUB_BASE のローカルページを返す。"""
    import os
    base = os.getenv("LMSEARCH_STUB_BASE", "http://127.0.0.1:9101")
    return [SearchResult(f"stub {q} #{i}", f"{base}/page{i}", f"snippet for {q}", "stub")
            for i in range(1, min(k, 3) + 1)]


PROVIDERS = {
    "searxng": _searxng,
    "brave": _brave,
    "tavily": _tavily,
    "ddg": _ddg,
    "stub": _stub,
}


# ---------------------------------------------------------------------------
# 複数クエリの並列実行 + マージ
# ---------------------------------------------------------------------------
async def multi_search(queries: list[str], s: Settings, *, strict: bool = False) -> list[SearchResult]:
    """``strict`` なら、どのクエリも検索できなかったときに最初の例外を上げる。

    既定は警告だけ出して空のリストを返す（ゲートウェイは検索なしで回答を続ける）。
    呼び出し側が「結果が 0 件」と「検索基盤が落ちている」を区別したいときに ``strict`` を使う。
    """
    fn = PROVIDERS.get(s.provider)
    if fn is None:
        raise RuntimeError(f"未知の検索プロバイダ: {s.provider}")

    async with httpx.AsyncClient(follow_redirects=True) as client:
        tasks = [fn(client, q, s.results_per_query, s) for q in queries[: s.max_queries]]
        batches = await asyncio.gather(*tasks, return_exceptions=True)

    merged: list[SearchResult] = []
    seen_url: set[str] = set()
    per_domain: dict[str, int] = {}

    # ラウンドロビンで各クエリの上位を交互に採用する(1クエリに偏らせない)
    lists = []
    errors: list[BaseException] = []
    for b in batches:
        if isinstance(b, BaseException):
            log.warning("検索失敗: %s", b)
            errors.append(b)
        else:
            lists.append(b)
    if not lists:
        if strict and errors:
            raise errors[0]
        return []

    for rank in range(max(len(x) for x in lists)):
        for lst in lists:
            if rank >= len(lst):
                continue
            r = lst[rank]
            key = r.url.split("#")[0].rstrip("/")
            if key in seen_url:
                continue
            d = r.domain
            if per_domain.get(d, 0) >= s.max_per_domain:
                continue
            seen_url.add(key)
            per_domain[d] = per_domain.get(d, 0) + 1
            merged.append(r)
    return merged
