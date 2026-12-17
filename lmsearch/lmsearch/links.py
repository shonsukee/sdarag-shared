"""links モードの部品。プロンプトに書かれた URL だけを取得対象にする。

検索エンジンを介さないので、SearXNG の不調やレート制限に影響されない。
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

#: ``` … ``` と ~~~ … ~~~ のフェンス。誤用コードはここに入っている。
_FENCE = re.compile(r"(?:^|\n)[ \t]*(`{3,}|~{3,})[^\n]*\n.*?(?:\n[ \t]*\1|\Z)", re.S)
#: `inline code`
_INLINE = re.compile(r"`[^`\n]*`")
_URL = re.compile(r"https?://[^\s<>\"'`\\]+")
#: URL の直後に付きやすい終端記号。Markdown の ) や 文末の 。 を巻き込まない。
_TRAILING = ")]}>,.;:!?'\"、。）】"


def extract_urls(message: str) -> list[str]:
    """user メッセージ中の URL を出現順に返す。コード内の URL は無視する。"""
    text = _INLINE.sub(" ", _FENCE.sub("\n", message or ""))
    out: list[str] = []
    seen: set[str] = set()
    for raw in _URL.findall(text):
        url = raw.rstrip(_TRAILING)
        if url and url not in seen:
            seen.add(url)
            out.append(url)
    return out


class _Anchors(HTMLParser):
    """<a href> と、その中のテキストを拾う。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        self._flush()
        self._href = dict(attrs).get("href")

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def _flush(self) -> None:
        if self._href is not None:
            self.found.append((self._href, " ".join("".join(self._text).split())))
        self._href, self._text = None, []

    def close(self) -> None:  # noqa: D102
        super().close()
        self._flush()


def same_domain_links(html: str, base_url: str) -> list[tuple[str, str]]:
    """``base_url`` と同じホストのリンクを (絶対URL, アンカーテキスト) で返す。

    フラグメントだけのリンク、mailto: などのスキームは落とす。
    重複は最初の1件だけ残す。
    """
    host = urlparse(base_url).netloc.lower()
    p = _Anchors()
    try:
        p.feed(html or "")
        p.close()
    except Exception:  # 壊れた HTML でも拾えたぶんは使う
        pass

    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for href, text in p.found:
        if not href or href.startswith("#"):
            continue
        absolute = urljoin(base_url, href)
        parts = urlparse(absolute)
        if parts.scheme not in ("http", "https") or parts.netloc.lower() != host:
            continue
        url = absolute.split("#")[0]
        if url in seen or url == base_url:
            continue
        seen.add(url)
        out.append((url, text))
    return out


#: コード内の文字列リテラル ("..." / '...')。API のパス・ヘッダ名はここに現れる。
_LITERAL = re.compile(r"\"([^\"\n]{1,200})\"|'([^'\n]{1,200})'")
#: v1.0 / v1.1 のようなバージョン語。仕様の版を当てる手がかりになる。
_VERSION = re.compile(r"\bv\d+(?:\.\d+)*\b", re.I)


def focus_terms(message: str) -> str:
    """BM25 のクエリに使う語を message から絞り出す。

    ``links`` モードには検索クエリが無いので、代わりにこれをランキングの
    手がかりにする。誤用コード全文をクエリにすると語が多すぎて BM25 が
    平坦化し、仕様のどの章が関係あるのか区別できなくなる。

    - コード外の地の文は残す(ただし URL は除く。リンク先は取得対象であって
      章を選ぶ手がかりではない)
    - コード内は文字列リテラルとバージョン語だけ拾う。型名や変数名は落とす。
    """
    message = message or ""
    prose = _URL.sub(" ", _INLINE.sub(" ", _FENCE.sub("\n", message)))

    code = "\n".join(m.group(0) for m in _FENCE.finditer(message))
    picked: list[str] = []
    for m in _LITERAL.finditer(code):
        value = (m.group(1) or m.group(2) or "").strip()
        if value:
            picked.append(value)
    picked.extend(_VERSION.findall(code))

    return " ".join((prose + " " + " ".join(picked)).split())


def link_text(url: str, anchor: str = "") -> str:
    """候補リンクを BM25 にかけるための文字列。

    本文を取得する前に候補を絞りたいので、URL のパスとアンカーテキストしか
    材料がない。パスは区切り文字で語に割る。ホスト名は候補が全て同一ドメイン
    である以上、区別に寄与しないので入れない。
    """
    words = [w for w in re.split(r"[/\-_.+]", urlparse(url).path) if w]
    if anchor:
        words.append(anchor)
    return " ".join(words)


def split_by_prefix(seed_url: str,
                    candidates: list[tuple[str, str]]) -> tuple[list[tuple[str, str]],
                                                                list[tuple[str, str]]]:
    """候補を「seed と同じパス配下」と「それ以外」に分ける。

    仕様サイトの目次ページは、API リファレンスへのリンクと法務・ナビへの
    リンクを同じだけ持っている。同一ドメインというだけで並べると後者が
    混ざるので、seed のパス接頭辞を手がかりに前者を優先する。
    """
    # 末尾スラッシュを落としてから親ディレクトリを取る。そうしないと
    # ".../web-api/nutrition/" の接頭辞が自分自身になり、兄弟ページを拾えない。
    prefix = urlparse(seed_url).path.rstrip("/").rsplit("/", 1)[0] + "/"
    near, far = [], []
    for item in candidates:
        (near if urlparse(item[0]).path.startswith(prefix) else far).append(item)
    return near, far


def dedupe_by_path(candidates: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """パスが同じ候補を最初の1件に潰す。

    ドキュメントサイトは同一ページを ``?hl=ja`` のような言語クエリ付きで
    何度もリンクする。別ページとして数えると取得枠を言語違いで食い潰す。
    """
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for url, anchor in candidates:
        parts = urlparse(url)
        key = (parts.netloc.lower(), parts.path.rstrip("/"))
        if key in seen:
            continue
        seen.add(key)
        out.append((url, anchor))
    return out
