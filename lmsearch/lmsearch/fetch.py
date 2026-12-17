"""URL の本文取得。並列 + SQLite キャッシュ + サイズ/時間の上限つき。"""
from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import time
from dataclasses import dataclass

import httpx

from .config import Settings

log = logging.getLogger("lmsearch.fetch")

_ALLOWED_CT = ("text/html", "application/xhtml", "text/plain", "application/json", "text/markdown")


@dataclass
class Page:
    url: str
    ok: bool
    html: str = ""
    error: str = ""


class PageCache:
    """取得済み HTML を TTL 付きで保存する。同一セッション内の重複取得を潰す。"""

    def __init__(self, path: str, ttl: int):
        self.ttl = ttl
        self.enabled = bool(path)
        if not self.enabled:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS pages (url TEXT PRIMARY KEY, ts INTEGER, html TEXT)"
        )
        self.conn.commit()
        self._lock = asyncio.Lock()

    async def get(self, url: str) -> str | None:
        if not self.enabled:
            return None
        async with self._lock:
            row = self.conn.execute("SELECT ts, html FROM pages WHERE url=?", (url,)).fetchone()
        if not row:
            return None
        if time.time() - row[0] > self.ttl:
            return None
        return row[1]

    async def put(self, url: str, html: str) -> None:
        if not self.enabled:
            return
        async with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO pages VALUES (?,?,?)", (url, int(time.time()), html)
            )
            self.conn.commit()


class Fetcher:
    def __init__(self, s: Settings):
        self.s = s
        self.cache = PageCache(s.cache_path, s.cache_ttl)
        self.sem = asyncio.Semaphore(s.fetch_concurrency)

    async def _one(self, client: httpx.AsyncClient, url: str) -> Page:
        cached = await self.cache.get(url)
        if cached is not None:
            return Page(url, True, cached)

        async with self.sem:
            try:
                async with client.stream(
                    "GET", url,
                    headers={
                        "User-Agent": self.s.user_agent,
                        "Accept-Language": "ja,en;q=0.8",
                    },
                    timeout=self.s.fetch_timeout,
                    follow_redirects=True,
                ) as resp:
                    resp.raise_for_status()
                    ct = resp.headers.get("content-type", "").lower()
                    if not any(a in ct for a in _ALLOWED_CT):
                        return Page(url, False, error=f"非対応の content-type: {ct}")

                    buf, total = [], 0
                    async for chunk in resp.aiter_bytes():
                        total += len(chunk)
                        if total > self.s.max_bytes:
                            break
                        buf.append(chunk)
                    raw = b"".join(buf)

                enc = resp.charset_encoding or "utf-8"
                try:
                    html = raw.decode(enc, errors="replace")
                except LookupError:
                    html = raw.decode("utf-8", errors="replace")
                await self.cache.put(url, html)
                return Page(url, True, html)
            except Exception as e:
                log.info("取得失敗 %s: %s", url, e)
                return Page(url, False, error=f"{type(e).__name__}: {e}")

    async def fetch_many(self, urls: list[str]) -> list[Page]:
        async with httpx.AsyncClient(follow_redirects=True) as client:
            return list(await asyncio.gather(*(self._one(client, u) for u in urls)))
