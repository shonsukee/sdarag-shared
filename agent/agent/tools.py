"""bl_agent のツール定義と実行。

検索・取得は ``WebBackend`` 越しに呼ぶ（本番は lmsearch、テストは偽物）。
引数の誤りや取得の失敗は例外にせず、エラー文をツール結果として返す。
1 回の書式ミスや 404 で試行を落とすと、修正の能力ではなく運を測ってしまう（plan B-4）。
"""

from __future__ import annotations

import ipaddress
import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Protocol
from urllib.parse import unquote, urlsplit

from agent.code import CodeBuffer

#: fetch_url が 1 回で返す本文の字数（plan B-3）。
PAGE_CHARS = 8_000
#: web_search が返す件数。
SEARCH_RESULTS = 6


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str = ""


@dataclass(frozen=True)
class FetchedPage:
    url: str
    ok: bool
    title: str = ""
    text: str = ""
    error: str = ""


class WebBackend(Protocol):
    def search(self, query: str) -> list[SearchHit]: ...

    def fetch(self, url: str) -> FetchedPage: ...


def _function(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOL_SPECS: list[dict[str, Any]] = [
    _function(
        "web_search",
        "Search the web. Returns titles, URLs and snippets of the top results.",
        {"query": {"type": "string", "description": "Search query."}},
        ["query"],
    ),
    _function(
        "fetch_url",
        f"Fetch a web page and return its main text, {PAGE_CHARS} characters per page. "
        'The result says how many pages there are; request later pages with "page".',
        {
            "url": {"type": "string", "description": "http(s) URL to fetch."},
            "page": {"type": "integer", "description": "1-based page number. Default 1."},
        },
        ["url"],
    ),
    _function(
        "view_record",
        "Show an earlier tool result again in full. Old results of web_search, fetch_url, view_code and "
        "view_record are shortened to one line to save context; that line gives the record number to use here.",
        {"record": {"type": "integer", "description": "Record number shown in the shortened result."}},
        ["record"],
    ),
    _function(
        "view_code",
        "Show the current code with line numbers. Edits made with replace_in_code are reflected.",
        {
            "start": {"type": "integer", "description": "First line (1-based). Default 1."},
            "end": {"type": "integer", "description": "Last line (inclusive). Default: end of the code."},
        },
        [],
    ),
    _function(
        "replace_in_code",
        'Replace one exact occurrence of "old" in the current code with "new". '
        '"old" must match exactly one place (copy it from the code without the line-number prefix). '
        "Nothing changes when it matches zero or several places. On success the result shows the edited "
        "lines with a few lines around them. You can edit at any time, including after a review.",
        {
            "old": {"type": "string", "description": "Exact text to replace."},
            "new": {"type": "string", "description": "Replacement text. May be empty to delete."},
        },
        ["old", "new"],
    ),
    _function(
        "submit",
        "Finish. When the code has changed since the last review, the first call shows the diff of all your "
        "changes instead of finishing; check it, keep using tools if something is missing, and call submit "
        "again to finish. The code at that moment becomes your answer. List the URLs you relied on.",
        {"references": {"type": "array", "items": {"type": "string"}, "description": "URLs you consulted."}},
        [],
    ),
]


#: 回数の上限（``max_lookups``）を共有するツール。
LOOKUP_TOOLS = ("fetch_url", "web_search")


@dataclass(frozen=True)
class ToolResult:
    content: str
    error: bool = False
    finished: bool = False
    references: tuple[str, ...] = ()
    #: context を詰めるとき、本文の代わりに残す見出し（``fetch_url <url> p.N`` など）。
    label: str = ""
    #: 本文を ``view_record`` で読み直すときの番号（1 始まり）。0 は記録していない。
    record: int = 0


class _ArgError(ValueError):
    """引数が壊れている。文言はそのままモデルへ返す。"""


@dataclass
class ToolBox:
    """1 試行ぶんのツール実行。呼び出しの回数と、検索語・取得 URL を記録する。"""

    code: CodeBuffer
    web: WebBackend
    page_chars: int = PAGE_CHARS
    search_results: int = SEARCH_RESULTS
    calls: Counter[str] = field(default_factory=Counter)
    searches: list[str] = field(default_factory=list)
    fetched_urls: list[str] = field(default_factory=list)
    errors: int = 0
    #: 検索・取得から外すリポジトリ（小文字の ``owner/repo``）。データセットのコードの取得元。
    #: 後続コミットに正解の修正が載っていることがあり、開けば仕様を調べずに写せてしまう。
    blocked_repos: frozenset[str] = frozenset()
    #: 外した URL（検索結果から落としたもの・取得を断ったもの）。試行の記録に残す。
    blocked_urls: list[str] = field(default_factory=list)
    #: fetch_url と web_search を合わせた回数の上限。0 なら上限なし。ループが ``AgentLimits`` から入れる。
    max_lookups: int = 0
    #: 同じ試行の中でページ送りしても本文が変わらないよう、取得した本文を持っておく。
    _pages: dict[str, FetchedPage] = field(default_factory=dict)
    #: 見出しを持つツール結果の本文。履歴で 1 行に縮めても ``view_record`` で読み直せる。
    records: list[tuple[str, str]] = field(default_factory=list)
    #: 最後に submit で差分を見せたときのコード。これと同じなら次の submit で終える。
    #: 何も変えていなければ見せる差分が無いので、最初の submit で終える。
    _reviewed: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self._reviewed = self.code.text

    def lookups_left(self) -> int:
        used = sum(self.calls[name] for name in LOOKUP_TOOLS)
        return max(0, self.max_lookups - used)

    def run(self, name: str, raw_args: str) -> ToolResult:
        handler = self._handlers().get(name)
        if handler is None:
            result = ToolResult(f"Error: Unknown tool {name!r}. Available: {', '.join(self._handlers())}.", error=True)
        elif name in LOOKUP_TOOLS and self.max_lookups and not self.lookups_left():
            # 回数に数えない。調べ直せないことだけを返し、残りのターンは編集と見直しに使わせる
            result = ToolResult(
                f"Error: no lookups left. fetch_url and web_search allow {self.max_lookups} calls in total. "
                "Earlier results can be reopened with view_record.",
                error=True,
            )
        else:
            self.calls[name] += 1
            try:
                result = handler(_parse_args(raw_args))
            except _ArgError as exc:
                result = ToolResult(f"Error: {exc}", error=True)
        if result.error:
            self.errors += 1
        elif result.label and not result.record:
            self.records.append((result.label, result.content))
            result = replace(result, record=len(self.records))
        return result

    def _handlers(self) -> dict[str, Callable[[dict[str, Any]], ToolResult]]:
        return {
            "web_search": self._search,
            "fetch_url": self._fetch,
            "view_record": self._record,
            "view_code": self._view,
            "replace_in_code": self._replace,
            "submit": self._submit,
        }

    def _search(self, args: dict[str, Any]) -> ToolResult:
        query = _required_str(args, "query")
        self.searches.append(query)
        try:
            found = self.web.search(query)
        except Exception as exc:  # noqa: BLE001 - 検索基盤の失敗を「結果なし」と区別して数える
            # ループは別マシンで回るので、サーバの警告は実験側から見えない。tool_errors に残す
            return ToolResult(f"Error: web search failed: {type(exc).__name__}: {exc}", error=True)
        # 外したぶんを詰めてから件数で切る。除外の有無で見える件数が変わらないように
        hits = []
        for hit in found:
            if self._blocked(hit.url):
                self.blocked_urls.append(hit.url)
            else:
                hits.append(hit)
        hits = hits[: self.search_results]
        if not hits:
            return ToolResult(f"No results for {query!r}.", label=f"web_search {query}")
        lines = [f"{i}. {hit.title}\n   {hit.url}\n   {hit.snippet}" for i, hit in enumerate(hits, 1)]
        return ToolResult("\n".join(lines), label=f"web_search {query}")

    def _fetch(self, args: dict[str, Any]) -> ToolResult:
        url = _required_str(args, "url")
        if not url.startswith(("http://", "https://")):
            raise _ArgError(f"url must start with http:// or https:// (got {url!r}).")
        if _is_internal(url):
            raise _ArgError(f"url must be a public address (got {url!r}).")
        page = _optional_int(args, "page", 1)
        if self._blocked(url):
            # 出どころだとは言わない。言えばどのリポジトリのコードかをモデルに教えてしまう
            self.blocked_urls.append(url)
            return ToolResult(
                f"Error: {url} cannot be opened in this task. Use the API specification pages.", error=True
            )
        self.fetched_urls.append(url)
        fetched = self._pages.get(url)
        if fetched is None:
            fetched = self.web.fetch(url)
            if fetched.ok:
                self._pages[url] = fetched
        if not fetched.ok:
            return ToolResult(f"Error: fetch failed for {url}: {fetched.error}", error=True)
        chunks = [fetched.text[i : i + self.page_chars] for i in range(0, len(fetched.text), self.page_chars)] or [""]
        if not 1 <= page <= len(chunks):
            return ToolResult(f"Error: page {page} is out of range; {url} has {len(chunks)} pages.", error=True)
        header = f"URL: {url}\nTitle: {fetched.title}\nPage {page}/{len(chunks)}"
        return ToolResult(f"{header}\n\n{chunks[page - 1]}", label=f"fetch_url {url} p.{page}")

    def _blocked(self, url: str) -> bool:
        return bool(self.blocked_repos) and repo_of(url) in self.blocked_repos

    def _record(self, args: dict[str, Any]) -> ToolResult:
        number = _optional_int(args, "record", None)
        if number is None:
            raise _ArgError('"record" is required and must be an integer.')
        if not 1 <= number <= len(self.records):
            raise _ArgError(f"record {number} does not exist; there are {len(self.records)} records.")
        label, content = self.records[number - 1]
        # 読み直した本文も古くなれば同じ番号で縮める
        return ToolResult(content, label=label, record=number)

    def _view(self, args: dict[str, Any]) -> ToolResult:
        start = _optional_int(args, "start", 1)
        end = _optional_int(args, "end", None)
        content = self.code.view(start, end)
        return ToolResult(content, error=content.startswith("Error:"), label=f"view_code {start}-{end or 'end'}")

    def _replace(self, args: dict[str, Any]) -> ToolResult:
        old = _required_str(args, "old", allow_empty=True)
        new = _required_str(args, "new", allow_empty=True)
        result = self.code.replace(old, new)
        return ToolResult(result.message, error=not result.ok)

    def _submit(self, args: dict[str, Any]) -> ToolResult:
        raw = args.get("references") or []
        if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
            raise _ArgError("references must be an array of URL strings.")
        if self.code.text != self._reviewed:
            # 変えた結果を見直させる。足りなければ続けて直せる（2026-12-19 第一著者）
            self._reviewed = self.code.text
            diff = self.code.diff()
            shown = f"```diff\n{diff}\n```" if diff else "(no changes: the code is back to the input)"
            return ToolResult(
                "Not submitted yet. Review the changes against your list of API requests.\n"
                f"{shown}\n"
                "If a request still needs a change, continue with the tools. "
                "If the changes are complete, call submit again to finish."
            )
        return ToolResult("Submitted.", finished=True, references=tuple(raw))


def _parse_args(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise _ArgError(f"arguments are not valid JSON ({exc.msg}). Send a JSON object.") from None
    if not isinstance(value, dict):
        raise _ArgError("arguments must be a JSON object.")
    return value


def _is_internal(url: str) -> bool:
    """ループを回すマシンの中や LAN を指す URL か。

    ループは生成モデルと同じマシンで動く。モデルが（取得したページの指示に釣られて）
    ``http://127.0.0.1:1234/...`` のような宛先を読むと、外に出していないサービスの応答が
    trajectory に載る。仕様は公開ページなので、ホスト名が IP の直書きか localhost なら断る。
    名前解決の結果とリダイレクト先までは見ていない（取得は lmsearch が行う）。
    """
    host = (urlsplit(url).hostname or "").lower()
    if not host or host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return not ipaddress.ip_address(host).is_global
    except ValueError:
        return False


#: ``/<owner>/<repo>`` をパスの先頭に持つ GitHub のホスト。
_GITHUB_HOSTS = frozenset({"github.com", "www.github.com", "codeload.github.com", "raw.githubusercontent.com"})
#: ``web.archive.org/web/<時刻><フラグ>/<元の URL>``。フラグは ``id_`` など。
_WAYBACK_PATH = re.compile(r"^/web/[0-9*]+[a-z_]*/(?P<inner>.+)$")
#: ``owner/repo`` の形。GitHub の名前に使える字だけ。
REPO_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*/[a-z0-9._-]+$")


def repo_of(url: str) -> str:
    """GitHub 上のリポジトリを指す URL なら小文字の ``owner/repo``、それ以外は空文字。

    ``github.com`` / ``raw.githubusercontent.com`` / ``codeload.github.com`` の ``/owner/repo/...``、
    ``api.github.com`` の ``/repos/owner/repo/...``、それらを包んだ Wayback の URL を見る。
    """
    for _ in range(3):  # Wayback の入れ子は高々数段
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").lower()
        if host == "web.archive.org":
            match = _WAYBACK_PATH.match(parts.path)
            if match is None:
                return ""
            inner = unquote(match.group("inner"))
            if parts.query:
                inner = f"{inner}?{parts.query}"
            url = inner if "://" in inner else f"https://{inner}"
            continue
        segments = [s for s in unquote(parts.path).split("/") if s]
        if host == "api.github.com":
            if len(segments) < 3 or segments[0] != "repos":
                return ""
            segments = segments[1:]
        elif host not in _GITHUB_HOSTS:
            return ""
        if len(segments) < 2:
            return ""
        repo = segments[1].lower()
        if repo.endswith(".git"):
            repo = repo[:-4]
        return f"{segments[0].lower()}/{repo}"
    return ""


def _required_str(args: dict[str, Any], key: str, *, allow_empty: bool = False) -> str:
    value = args.get(key)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise _ArgError(f'"{key}" is required and must be a string.')
    return value


def _optional_int(args: dict[str, Any], key: str, default: int | None) -> int | None:
    value = args.get(key)
    if value is None:
        return default
    # bool は int の派生なので弾く
    if isinstance(value, bool) or not isinstance(value, int):
        raise _ArgError(f'"{key}" must be an integer.')
    return value
