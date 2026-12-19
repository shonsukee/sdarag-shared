"""環境変数ベースの設定。すべて .env / export で上書きできる。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _archive_map() -> str:
    """Wayback の固定スナップショットの一覧（``spec_archive.json``）の場所。

    ``LMSEARCH_ARCHIVE_MAP`` があればそれ（空にすると使わない）。無ければ、共有リポジトリでの置き場所
    （``lmsearch/spec_archive.json``）、元のリポジトリでの置き場所（``dsls/dataset/spec_archive.json``）の順に探す。
    """
    if "LMSEARCH_ARCHIVE_MAP" in os.environ:
        return os.environ["LMSEARCH_ARCHIVE_MAP"].strip()
    here = Path(__file__).resolve().parents[1]  # lmsearch/
    for candidate in (here / "spec_archive.json", here.parent / "dsls" / "dataset" / "spec_archive.json"):
        if candidate.is_file():
            return str(candidate)
    return ""


@dataclass
class Settings:
    # ---- LM Studio (上流) -------------------------------------------------
    lm_base_url: str = field(default_factory=lambda: _str("LM_BASE_URL", "http://127.0.0.1:1234/v1"))
    lm_api_key: str = field(default_factory=lambda: _str("LM_API_KEY", "lm-studio"))
    # 空ならクライアントが指定した model をそのまま上流に流す
    answer_model: str = field(default_factory=lambda: _str("LMSEARCH_ANSWER_MODEL", ""))
    # プランナーに別モデル(小さいの)を使いたい場合
    planner_model: str = field(default_factory=lambda: _str("LMSEARCH_PLANNER_MODEL", ""))
    # 埋め込み再ランクを使う場合のみ (例: text-embedding-bge-m3)。空なら BM25 のみ
    embed_model: str = field(default_factory=lambda: _str("LMSEARCH_EMBED_MODEL", ""))
    lm_timeout: int = field(default_factory=lambda: _int("LM_TIMEOUT", 600))

    # ---- ゲートウェイ -----------------------------------------------------
    host: str = field(default_factory=lambda: _str("LMSEARCH_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _int("LMSEARCH_PORT", 8000))
    # auto=プランナー判定 / always=常に検索 / off=素通し / tool=ツール呼び出し
    # links=検索せず、プロンプトに書かれた URL だけを取得
    default_mode: str = field(default_factory=lambda: _str("LMSEARCH_MODE", "auto"))
    # augment = 既定のシステムプロンプトで上書きし、質問を検索結果で包む
    # prepend = クライアントの system / user を保ち、検索結果を差し込むだけ
    inject_style: str = field(default_factory=lambda: _str("LMSEARCH_INJECT_STYLE", "augment"))
    stream_status: bool = field(default_factory=lambda: _bool("LMSEARCH_STREAM_STATUS", False))
    append_sources: bool = field(default_factory=lambda: _bool("LMSEARCH_APPEND_SOURCES", True))

    # ---- 検索 -------------------------------------------------------------
    # searxng | brave | tavily | ddg | stub
    provider: str = field(default_factory=lambda: _str("LMSEARCH_PROVIDER", "searxng"))
    searxng_url: str = field(default_factory=lambda: _str("SEARXNG_URL", "http://127.0.0.1:8080"))
    brave_api_key: str = field(default_factory=lambda: _str("BRAVE_API_KEY", ""))
    tavily_api_key: str = field(default_factory=lambda: _str("TAVILY_API_KEY", ""))
    search_lang: str = field(default_factory=lambda: _str("LMSEARCH_LANG", "ja"))
    max_queries: int = field(default_factory=lambda: _int("LMSEARCH_MAX_QUERIES", 3))
    results_per_query: int = field(default_factory=lambda: _int("LMSEARCH_RESULTS_PER_QUERY", 6))
    max_pages: int = field(default_factory=lambda: _int("LMSEARCH_MAX_PAGES", 6))
    max_per_domain: int = field(default_factory=lambda: _int("LMSEARCH_MAX_PER_DOMAIN", 2))

    # ---- links モード -----------------------------------------------------
    # 0 = プロンプトの URL だけ / 1 = そこから同一ドメインを1段だけ辿る
    link_depth: int = field(default_factory=lambda: _int("LMSEARCH_LINK_DEPTH", 1))
    link_max_pages: int = field(default_factory=lambda: _int("LMSEARCH_LINK_MAX_PAGES", 8))

    # ---- 取得 -------------------------------------------------------------
    fetch_concurrency: int = field(default_factory=lambda: _int("LMSEARCH_FETCH_CONCURRENCY", 6))
    fetch_timeout: int = field(default_factory=lambda: _int("LMSEARCH_FETCH_TIMEOUT", 15))
    max_bytes: int = field(default_factory=lambda: _int("LMSEARCH_MAX_BYTES", 2_000_000))
    user_agent: str = field(default_factory=lambda: _str(
        "LMSEARCH_UA",
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0 Safari/537.36",
    ))
    cache_path: str = field(default_factory=lambda: _str(
        "LMSEARCH_CACHE", os.path.expanduser("~/.cache/lmsearch/pages.sqlite")))
    cache_ttl: int = field(default_factory=lambda: _int("LMSEARCH_CACHE_TTL", 3600))
    # 無くなった仕様ページ（dev.fitbit.com は Google Health のトップへ転送される）を、
    # Wayback Machine の固定スナップショットから取る。一覧は dsls の索引と同じもの
    archive_map: str = field(default_factory=_archive_map)
    # Wayback は元のサイトより遅く、1 分に 15 件ほどを超えると 429 を返す。同時に取る数を絞り、
    # 取り始めの間を空け、503・429 は待って取り直す（待ちは 1 回ごとに倍）
    archive_concurrency: int = field(default_factory=lambda: _int("LMSEARCH_ARCHIVE_CONCURRENCY", 2))
    archive_interval: float = field(default_factory=lambda: float(_str("LMSEARCH_ARCHIVE_INTERVAL", "4")))
    archive_timeout: int = field(default_factory=lambda: _int("LMSEARCH_ARCHIVE_TIMEOUT", 60))
    archive_attempts: int = field(default_factory=lambda: _int("LMSEARCH_ARCHIVE_ATTEMPTS", 6))
    archive_wait: float = field(default_factory=lambda: float(_int("LMSEARCH_ARCHIVE_WAIT", 10)))

    # ---- ランキング / コンテキスト ---------------------------------------
    chunk_chars: int = field(default_factory=lambda: _int("LMSEARCH_CHUNK_CHARS", 900))
    chunk_overlap: int = field(default_factory=lambda: _int("LMSEARCH_CHUNK_OVERLAP", 150))
    top_chunks: int = field(default_factory=lambda: _int("LMSEARCH_TOP_CHUNKS", 12))
    #: 検索結果を詰める上限文字数。0 で無制限（既定）。sdarag の予算と同じく、
    #: 文脈の量では切らない（2026-11-17 第一著者の決定）。採用数は top_chunks で決まる。
    context_chars: int = field(default_factory=lambda: _int("LMSEARCH_CONTEXT_CHARS", 0))
    max_tool_loops: int = field(default_factory=lambda: _int("LMSEARCH_MAX_TOOL_LOOPS", 4))

    def resolve_answer_model(self, requested: str) -> str:
        return self.answer_model or requested

    def resolve_planner_model(self, requested: str) -> str:
        return self.planner_model or self.answer_model or requested


settings = Settings()
