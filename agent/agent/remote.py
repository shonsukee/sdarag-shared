"""bl_agent のループを別マシン（Mac Studio）で回すときの、やり取りの形とクライアント。

実験を回すマシン（lab-pc）はプロンプトと対象コードを送って待つだけ。生成・ツールの実行
（検索・ページ取得・コード編集）はすべてサーバ側（``agent.server``）で行う。

```
lab-pc: sdarag experiment ──POST /v1/agent/fix──▶ Mac Studio: sdarag agent-server
                          ◀──── 結果 + 全メッセージ ────   ├ ループ・ツール（SearXNG / lmsearch）
                                                          └ LM Studio (localhost:1234)
```

プロンプト（skill・仕様リンク・修正先）と生成条件（モデル・サンプリング）は lab-pc 側で組んで
送る。サーバの環境変数に生成条件を持たせると、手法間で条件がずれても気づけないため。
このモジュールは標準ライブラリだけで書く（lab-pc 側に FastAPI も lmsearch も要らない）。
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable

from agent.loop import AgentLimits, AgentResult, AgentTimeout
from agent.tools import REPO_PATTERN
from agent.config import ChatConfig
from agent.tokens import count_tokens, tokenizer_spec
from agent.models import Usage

FIX_PATH = "/v1/agent/fix"

#: lab-pc から送る生成条件。``None`` も送り、サーバの環境変数の値で上書きされないようにする。
GENERATION_KEYS = (
    "model", "temperature", "top_p", "top_k", "min_p", "presence_penalty",
    "repetition_penalty", "max_tokens", "reasoning_effort", "disable_thinking",
)


#: サーバが受ける上限の範囲 ``(型, 最小, 最大)``。試行は 1 件ずつ回すので、極端な値を通すと
#: その 1 件が占有し続け、後ろの試行が全部待たされる。
LIMIT_RANGES: dict[str, tuple[type, float, float]] = {
    "max_turns": (int, 1, 100),
    "max_lookups": (int, 0, 1000),
    "time_limit_sec": (float, 1.0, 3600.0),
    "context_chars": (int, 1_000, 2_000_000),
    "keep_recent": (int, 0, 100),
}


#: 一度に受ける除外リポジトリの数。データセットの取得元（110 件）より十分大きく取る。
MAX_BLOCKED_REPOS = 2_000


class RemoteAgentError(RuntimeError):
    """サーバへ届かない・サーバが失敗を返した。run は残さず、次の実行で回し直す。"""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def generation_payload(config: ChatConfig) -> dict[str, Any]:
    return {key: getattr(config, key) for key in GENERATION_KEYS}


def apply_generation(base: ChatConfig, payload: dict[str, Any]) -> ChatConfig:
    """サーバ側の接続先（``base``）に、送られてきた生成条件を重ねる。"""
    if not isinstance(payload, dict):
        raise ValueError("generation must be an object")
    unknown = sorted(set(payload) - set(GENERATION_KEYS))
    if unknown:
        raise ValueError(f"unknown generation settings: {unknown}")
    for key, value in payload.items():
        if key == "model":
            ok = isinstance(value, str) and bool(value)
        elif key == "disable_thinking":
            ok = isinstance(value, bool)
        elif key == "reasoning_effort":
            ok = value is None or isinstance(value, str)
        elif key == "max_tokens":
            ok = value is None or (_is_int(value) and 0 < value <= 1_000_000)
        else:
            ok = value is None or _is_number(value)
        if not ok:
            raise ValueError(f"invalid generation setting {key}={value!r}")
    return replace(base, **payload)


def limits_from_payload(payload: dict[str, Any]) -> AgentLimits:
    """型と範囲を確かめてから ``AgentLimits`` にする。外れていれば ``ValueError``。"""
    if not isinstance(payload, dict):
        raise ValueError("limits must be an object")
    unknown = sorted(set(payload) - set(LIMIT_RANGES))
    if unknown:
        raise ValueError(f"unknown limits: {unknown}")
    for key, value in payload.items():
        kind, low, high = LIMIT_RANGES[key]
        typed = _is_int(value) if kind is int else _is_number(value)
        if not typed or not low <= value <= high:
            raise ValueError(f"limits.{key} must be {kind.__name__} in [{low}, {high}] (got {value!r})")
    return AgentLimits(**payload)


def blocked_repos_from_payload(payload: Any) -> frozenset[str]:
    """除外リポジトリの一覧を確かめて小文字の集合にする。外れていれば ``ValueError``。"""
    if payload is None:
        return frozenset()
    if not isinstance(payload, list) or not all(isinstance(item, str) for item in payload):
        raise ValueError("blocked_repos must be an array of 'owner/repo' strings")
    if len(payload) > MAX_BLOCKED_REPOS:
        raise ValueError(f"blocked_repos has {len(payload)} entries (limit {MAX_BLOCKED_REPOS})")
    repos = frozenset(item.strip().lower() for item in payload)
    bad = sorted(repo for repo in repos if not REPO_PATTERN.match(repo))
    if bad:
        raise ValueError(f"blocked_repos must be 'owner/repo' (got {bad[:3]!r})")
    return repos


def result_to_payload(result: AgentResult) -> dict[str, Any]:
    return {
        "code": result.code,
        "finish": result.finish,
        "turns": result.turns,
        "references": list(result.references),
        "tool_counts": result.tool_counts,
        "searches": list(result.searches),
        "fetched_urls": list(result.fetched_urls),
        "blocked_urls": list(result.blocked_urls),
        "tool_errors": result.tool_errors,
        "edits": result.edits,
        "elided": result.elided,
        "usage": asdict(result.usage),
        "reasoning": result.reasoning,
        "answer_tokens": result.answer_tokens,
        "reasoning_tokens": result.reasoning_tokens,
        "loop_sec": result.elapsed_sec,
        "retry_wait_sec": result.retry_wait_sec,
        "llm_latency_sec": result.llm_latency_sec,
        "retries": result.retries,
        "model": result.model,
        "messages": list(result.messages),
    }


def _count_from_messages(messages: list[dict[str, Any]], key: str) -> int | None:
    """サーバに tokenizer が無いとき、返ってきた全メッセージから手元で数え直す。"""
    spec = tokenizer_spec()
    if not spec:
        return None
    return sum(count_tokens(m.get(key) or "", spec) or 0 for m in messages if m.get("role") == "assistant")


@dataclass(frozen=True)
class RemoteAgent:
    """サーバへ 1 試行を投げて結果を待つ。"""

    base_url: str
    #: 生成条件の出どころ。接続先（base_url）は使わない。サーバが自分の LM Studio を指す。
    generation: ChatConfig
    #: サーバ側の上限時間（``AgentLimits.time_limit_sec``）より長くする。上限はターンの合間に
    #: しか見ないので、最後の 1 ターンぶん余裕が要る。
    timeout_sec: float = 3600.0
    #: サーバと共有するトークン（``SDARAG_AGENT_TOKEN``）。サーバが求めていなければ空でよい。
    token: str = ""
    #: 検索・取得から外すリポジトリ（小文字の ``owner/repo``）。依頼ごとに送る。
    #: 公開の sdarag-shared には置かない（非公開のデータセットの出どころが分かってしまう）。
    blocked_repos: frozenset[str] = frozenset()
    clock: Callable[[], float] = field(default=time.monotonic)

    def run(self, system: str, user: str, code: str, limits: AgentLimits) -> AgentResult:
        url = self.base_url.rstrip("/") + FIX_PATH
        body = json.dumps({
            "system": system,
            "user": user,
            "code": code,
            "limits": asdict(limits),
            "generation": generation_payload(self.generation),
            "blocked_repos": sorted(self.blocked_repos),
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")

        # 測るのは「送ってから、結果を受け取り終えるまで」。生成・検索・ページ取得・通信をすべて含む。
        # サーバで先行の試行を待った時間と、失敗した生成のやり直しは、サーバの申告を引く（_result）
        started = self.clock()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise RemoteAgentError(f"agent server returned {exc.code} (url={url}): {detail}") from exc
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, ConnectionError) as exc:
            # 後ろの 2 つは応答を読んでいる途中の切断。urlopen は URLError に包まない
            raise RemoteAgentError(f"agent server unreachable (url={url}): {type(exc).__name__}: {exc}") from exc
        roundtrip = self.clock() - started

        try:
            data = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise RemoteAgentError(f"agent server returned non-JSON (url={url})") from exc
        status = data.get("status")
        if status == "timeout":
            raise AgentTimeout(str(data.get("error") or "agent server timed out"))
        if status != "ok":
            raise RemoteAgentError(f"agent server failed (url={url}): {data.get('error')!r}")
        applied = data.get("blocked_repos")
        if self.blocked_repos and applied != len(self.blocked_repos):
            # 古いサーバは知らない項目を黙って捨てる。除外せずに回した試行を残さない
            raise RemoteAgentError(
                f"agent server applied {applied!r} of {len(self.blocked_repos)} blocked repos (url={url}); "
                "update sdarag-shared on the server and restart agent-server"
            )
        try:
            return self._result(data, roundtrip, url)
        except (KeyError, TypeError, ValueError) as exc:
            # 必須の項目が無い・型が違う。原因がサーバの応答だと分かる形で失敗させる
            raise RemoteAgentError(
                f"malformed result from agent server (url={url}): {type(exc).__name__}: {exc}"
            ) from exc

    def _result(self, data: dict[str, Any], roundtrip: float, url: str) -> AgentResult:
        # この試行の処理ではない時間を往復から引く。順番待ちは、前の試行が依頼側のタイムアウト後も
        # サーバで回り続けたときなどに起きる。やり直しは、ほかの手法でも latency に入れていない
        queued = max(0.0, float(data.get("queued_sec") or 0.0))
        retry_wait = max(0.0, float(data.get("retry_wait_sec") or 0.0))
        usage = data.get("usage") or {}
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        if prompt <= 0 or completion <= 0:
            # 測れなかった試行は成功として残さない（ChatClient と同じ扱い）
            raise RemoteAgentError(f"no token usage in agent result (url={url}): {usage!r}")
        messages = list(data.get("messages") or [])
        answer = data.get("answer_tokens")
        reasoning = data.get("reasoning_tokens")
        return AgentResult(
            code=str(data["code"]),
            finish=str(data["finish"]),
            turns=int(data["turns"]),
            references=tuple(data.get("references") or ()),
            tool_counts=dict(data.get("tool_counts") or {}),
            searches=tuple(data.get("searches") or ()),
            fetched_urls=tuple(data.get("fetched_urls") or ()),
            blocked_urls=tuple(data.get("blocked_urls") or ()),
            tool_errors=int(data.get("tool_errors") or 0),
            edits=int(data.get("edits") or 0),
            elided=int(data.get("elided") or 0),
            usage=Usage(
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=int(usage.get("total_tokens") or 0) or prompt + completion,
            ),
            reasoning=str(data.get("reasoning") or ""),
            answer_tokens=answer if answer is not None else _count_from_messages(messages, "content"),
            reasoning_tokens=reasoning if reasoning is not None else _count_from_messages(messages, "reasoning"),
            # 比べるのは生成モデルを待った時間だけ。往復と内訳は remote と wall_sec に残す
            latency_sec=float(data.get("llm_latency_sec") or 0.0),
            llm_latency_sec=float(data.get("llm_latency_sec") or 0.0),
            retries=int(data.get("retries") or 0),
            model=str(data.get("model") or ""),
            messages=tuple(messages),
            remote={
                "url": url,
                # 依頼側で測った往復そのもの。wall_sec = 往復 − 順番待ち − やり直し
                "roundtrip_sec": round(roundtrip, 3),
                # サーバ内でループにかかった時間（やり直しを含む）。往復との差が通信と順番待ち
                "loop_sec": round(float(data.get("loop_sec") or 0.0), 3),
                "queued_sec": round(queued, 3),
                "retry_wait_sec": round(retry_wait, 3),
            },
            elapsed_sec=roundtrip,
            retry_wait_sec=retry_wait,
            wall_sec=max(0.0, roundtrip - queued - retry_wait),
        )
