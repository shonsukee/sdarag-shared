"""URL の本文取得。並列 + SQLite キャッシュ + サイズ/時間の上限つき。

無くなった仕様ページは Wayback Machine の固定スナップショットから取る（``SpecArchive``）。
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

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


WAYBACK = "https://web.archive.org/web/"
#: 取り直す HTTP の状態。Wayback は混むと 503・429 を返す
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
_WAYBACK_PAGE = re.compile(r"^https?://web\.archive\.org/web/\d+id_/(.+)$")


def _key(url: str) -> str:
    return url.split("#", 1)[0].rstrip("/")


class SpecArchive:
    """仕様ページの URL を、Wayback Machine の固定スナップショットに向ける。

    dev.fitbit.com の旧仕様ページは、2026-12-18 時点ですべて Google Health のトップに 301 で
    飛ぶ（取得は 200 で通ってしまう）。dsls の索引と同じ一覧（``spec_archive.json``）を読み、
    載っている URL は決めた時刻の版を、同じホストの載っていない URL（ページ内のリンクを辿った先や、
    検索で見つけた先）は一覧のいちばん新しい時刻に近い版を取る。``id_`` は Wayback の
    ツールバーを足さない元の HTML で、ページ内のリンクも元の URL のまま残る。
    """

    def __init__(self, snapshots: dict[str, str]):
        self._pinned = {_key(url): (url, ts) for url, ts in snapshots.items()}
        self.hosts = frozenset(urlsplit(url).hostname for url in snapshots)
        self._latest = max(snapshots.values(), default="")

    def __len__(self) -> int:
        return len(self._pinned)

    def urls(self) -> list[str]:
        """一覧に載っている元の URL。"""
        return sorted(original for original, _ in self._pinned.values())

    def target(self, url: str) -> str | None:
        """取りに行く Wayback の URL。一覧のホストでなければ ``None``（そのまま取る）。"""
        pinned = self._pinned.get(_key(url))
        if pinned is not None:
            original, ts = pinned
            return f"{WAYBACK}{ts}id_/{original}"
        if urlsplit(url).hostname in self.hosts:
            return f"{WAYBACK}{self._latest}id_/{url.split('#', 1)[0]}"
        return None


def same_page(final_url: str, url: str) -> bool:
    """Wayback が ``url`` と同じホストの版を返したか。

    取得時刻が近い版へは Wayback の中で転送される（これは構わない）。記録が 301 だった版は
    転送先（Google Health）の版に飛ぶので、それを弾く。
    """
    m = _WAYBACK_PAGE.match(final_url)
    return bool(m) and urlsplit(m.group(1)).hostname == urlsplit(url).hostname


@functools.lru_cache(maxsize=8)
def load_archive(path: str) -> SpecArchive:
    """``spec_archive.json`` を読む。空のパスなら何も向けない。"""
    if not path:
        return SpecArchive({})
    with open(path, encoding="utf-8") as f:
        return SpecArchive(json.load(f)["snapshots"])


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRY_STATUS
    return isinstance(exc, httpx.TransportError)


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
    def __init__(self, s: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self.s = s
        self.cache = PageCache(s.cache_path, s.cache_ttl)
        self.sem = asyncio.Semaphore(s.fetch_concurrency)
        self.archive = load_archive(s.archive_map)
        self.archive_sem = asyncio.Semaphore(max(1, s.archive_concurrency))
        self._archive_gate = asyncio.Lock()
        self._archive_next = 0.0
        self.transport = transport

    async def _one(self, client: httpx.AsyncClient, url: str) -> Page:
        # キャッシュは実際に取る URL で引く。Wayback に向ける前に取った元の URL の中身
        # （Google Health のトップ）が残っていても使わない
        target = self.archive.target(url)
        key = target or url
        cached = await self.cache.get(key)
        if cached is not None:
            return Page(url, True, cached)

        async with self.sem if target is None else self.archive_sem:
            try:
                if target is None:
                    _, html = await self._download(client, url, self.s.fetch_timeout)
                else:
                    html = await self._archived(client, url, target)
            except Exception as e:
                log.info("取得失敗 %s: %s", key, e)
                return Page(url, False, error=f"{type(e).__name__}: {e}")
        await self.cache.put(key, html)
        return Page(url, True, html)

    async def _archived(self, client: httpx.AsyncClient, url: str, target: str) -> str:
        attempts = max(1, self.s.archive_attempts)
        for attempt in range(1, attempts + 1):
            await self._space_out()
            try:
                final, html = await self._download(client, target, self.s.archive_timeout)
            except Exception as e:
                if attempt == attempts or not _retryable(e):
                    raise
                wait = self.s.archive_wait * 2 ** (attempt - 1)
                log.info("Wayback の取得に失敗、%.0f 秒後に取り直す %s: %s", wait, target, e)
                await asyncio.sleep(wait)
                continue
            if not same_page(final, url):
                raise ValueError(f"Wayback が別のページへ転送した: {final}")
            return html
        raise AssertionError("unreachable")

    async def _space_out(self) -> None:
        """Wayback への取り始めを ``archive_interval`` 秒ずつ空ける（取り直しも数える）。"""
        async with self._archive_gate:
            now = time.monotonic()
            start = max(now, self._archive_next)
            self._archive_next = start + self.s.archive_interval
        if start > now:
            await asyncio.sleep(start - now)

    async def _download(self, client: httpx.AsyncClient, url: str, timeout: float) -> tuple[str, str]:
        """``url`` を取り、(転送を辿った後の URL, 本文) を返す。"""
        async with client.stream(
            "GET", url,
            headers={
                "User-Agent": self.s.user_agent,
                "Accept-Language": "ja,en;q=0.8",
            },
            timeout=timeout,
            follow_redirects=True,
        ) as resp:
            resp.raise_for_status()
            ct = resp.headers.get("content-type", "").lower()
            if not any(a in ct for a in _ALLOWED_CT):
                raise ValueError(f"非対応の content-type: {ct}")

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
        return str(resp.url), html

    async def fetch_many(self, urls: list[str]) -> list[Page]:
        async with httpx.AsyncClient(follow_redirects=True, transport=self.transport) as client:
            return list(await asyncio.gather(*(self._one(client, u) for u in urls)))


async def warm(s: Settings) -> list[Page]:
    """一覧に載っている仕様ページをすべて取ってキャッシュに入れる。

    本番の前に一度回しておくと、bl_web・bl_agent の試行は Wayback を待たずにキャッシュから読む
    （1 回目の試行だけが取得の時間を払う、ということが無くなる）。``LMSEARCH_CACHE_TTL`` を
    実験の期間より長くしておくこと。
    """
    fetcher = Fetcher(s)
    return await fetcher.fetch_many(fetcher.archive.urls())


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if sys.argv[1:] != ["warm"]:
        sys.exit("usage: python -m lmsearch.fetch warm")
    settings = Settings()
    pages = asyncio.run(warm(settings))
    failed = [p for p in pages if not p.ok]
    for p in failed:
        print(f"取れなかった: {p.url}: {p.error}")
    print(f"Wayback の仕様ページ {len(pages) - len(failed)}/{len(pages)} 件をキャッシュに入れた"
          f"（{settings.cache_path}、TTL {settings.cache_ttl} 秒）")
    sys.exit(1 if failed or not pages else 0)
