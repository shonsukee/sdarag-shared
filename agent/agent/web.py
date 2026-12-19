"""bl_agent の検索・取得を lmsearch で行う。

検索（SearXNG）・取得・本文抽出は bl_web のゲートウェイと同じ実装を使い、二重に持たない。
取得した HTML は lmsearch の PageCache（SQLite）に入るので、同じ URL は試行間・手法間で
同じ本文になる（TTL は ``LMSEARCH_CACHE_TTL``）。無くなった仕様ページ（dev.fitbit.com）は、dsls の索引と
同じ Wayback Machine の固定スナップショットから取る（``lmsearch.fetch.SpecArchive``）。

lmsearch は sdarag の依存に入れていない（FastAPI などサーバ側の依存まで入るため）。
bl_agent を回す venv にだけ ``pip install -e ../lmsearch`` で入れる。無ければ作る時点で止める。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from agent.tools import FetchedPage, SearchHit


class WebUnavailable(RuntimeError):
    """lmsearch が import できない。"""


@dataclass
class LmsearchWeb:
    #: lmsearch の ``Settings``。既定は環境変数（``SEARXNG_URL``・``LMSEARCH_*``）から作る。
    settings: Any = None

    def __post_init__(self) -> None:
        try:
            from lmsearch.config import Settings
        except ImportError as exc:  # pragma: no cover - 環境の問題
            raise WebUnavailable("bl_agent needs lmsearch in this venv: pip install -e ../lmsearch") from exc
        if self.settings is None:
            self.settings = Settings()

    def search(self, query: str) -> list[SearchHit]:
        from lmsearch.search import multi_search

        # lmsearch は複数クエリをまとめて投げる作りなので、1 本だけ渡す。
        # strict: 検索基盤（SearXNG）が落ちているときは例外にする。既定だと空のリストになり、
        # 「結果が 0 件だった」と区別できない
        results = asyncio.run(multi_search([query], self.settings, strict=True))
        return [SearchHit(title=r.title, url=r.url, snippet=r.snippet) for r in results]

    def archive_size(self) -> int:
        """Wayback に向ける仕様ページの数。0 なら dev.fitbit.com を元のまま取る。"""
        from lmsearch.fetch import load_archive

        return len(load_archive(self.settings.archive_map))

    def fetch(self, url: str) -> FetchedPage:
        from lmsearch.extract import extract
        from lmsearch.fetch import Fetcher

        # Fetcher の Lock / Semaphore は作ったときのイベントループに縛られうる。
        # asyncio.run は呼ぶたびに新しいループを作るので、Fetcher も毎回作る
        page = asyncio.run(Fetcher(self.settings).fetch_many([url]))[0]
        if not page.ok:
            return FetchedPage(url=url, ok=False, error=page.error)
        title, text = extract(page.html, url)
        if not text:
            return FetchedPage(url=url, ok=False, error="no text could be extracted from the page")
        return FetchedPage(url=url, ok=True, title=title, text=text)
