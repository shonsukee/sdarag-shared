"""bl_agent のループ（plan B-2・B-4）。

生成 → ツール実行 → 結果を履歴へ、を submit まで繰り返す。終わり方は 3 通り:

- ``submit``: モデルが submit を呼んだ
- ``max_turns``: submit せず上限に達した。その時点のコードを出す（打ち切りも採点する、12-07）
- ``no_tool_call``: ツールを呼ばず本文だけを返し、1 回促しても同じだった

上限時間を超えたら ``AgentTimeout`` を投げる。通信の失敗と同じくやり直しに回すので、
コードは返さない。
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from agent.tools import TOOL_SPECS, ToolBox
from agent.chat import ChatTurn
from agent.errors import RunTimeout
from agent.models import Usage

#: ツールを呼ばずに本文だけ返したときに 1 回だけ送る催促。
NUDGE = (
    "You have not called a tool. Continue with the tools; edit the code with replace_in_code "
    "and call submit when the code is fixed."
)

#: 省略してよいツール結果。編集の成否と submit は短いので残す。省略しても ``view_record`` で読み直せる。
_ELIDABLE = ("fetch_url", "web_search", "view_code", "view_record")


class AgentTimeout(RunTimeout):
    """1 試行の上限時間を超えた。"""


class TurnClient(Protocol):
    def turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatTurn: ...


@dataclass(frozen=True)
class AgentLimits:
    #: 試走で 30 ターンを調べものに使い切ったので 50 にした（2026-12-21 第一著者）。
    max_turns: int = 50
    #: fetch_url と web_search を合わせた回数の上限。使い切ったら編集と見直しにターンを回させる。
    #: 0 なら上限なし（2026-12-21 第一著者: 30 = ターン上限の 6 割）。
    max_lookups: int = 30
    #: 他手法の実質の上限（scoring.md）にそろえる。
    time_limit_sec: float = 1200.0
    #: 送る履歴の字数がこれを超えたら古いツール結果を省略する。
    #: MAX_CONTEXT 131072 から出力 32768 を引いた約 98k トークン × 3.45 字/トークン ≈ 34 万字。
    #: 日本語や記号で字/トークンが下がる分の余裕を見て 25 万字にする。
    context_chars: int = 250_000
    #: 省略しない直近のツール結果の数。
    keep_recent: int = 2


@dataclass(frozen=True)
class AgentResult:
    code: str
    finish: str
    turns: int
    references: tuple[str, ...]
    tool_counts: dict[str, int]
    searches: tuple[str, ...]
    fetched_urls: tuple[str, ...]
    tool_errors: int
    edits: int
    #: 省略に置き換えたツール結果の数（延べ）。
    elided: int
    usage: Usage
    reasoning: str
    answer_tokens: int | None
    reasoning_tokens: int | None
    #: 比べる時間。全ターンで生成モデルの応答を待った時間の合計（成功した試行だけ）。
    #: 時間は LLM の生成だけを比べ、検索・ページ取得などの手法の時間は入れない（2026-12-19 第一著者）。
    latency_sec: float
    #: ``latency_sec`` と同じ値。古い記録と同じ名前で読めるように残す。
    llm_latency_sec: float
    retries: int
    model: str
    #: 省略前の全メッセージ。assistant には思考（``reasoning``）も入れる。trajectory に書く。
    messages: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    #: 別マシンで回したときの接続先と、サーバ内の内訳。手元で回したら空。
    remote: dict[str, Any] = field(default_factory=dict)
    #: 元リポジトリとして外した URL（検索結果から落としたもの・取得を断ったもの）。
    blocked_urls: tuple[str, ...] = ()
    #: 何も引かない経過時間。手元ならループの始めから終わり、別マシンなら依頼側で測った往復。
    elapsed_sec: float = 0.0
    #: 各ターンで、失敗した生成の試行とやり直しまでの待ちに使った時間の合計。
    retry_wait_sec: float = 0.0
    #: 問い合わせから回答までの時間（ツール・通信を含み、やり直しと順番待ちは引く）。参考に残す。
    #: ``wall_sec − latency_sec`` がツール（検索・ページ取得・コード編集）と通信の時間。
    wall_sec: float = 0.0


def run_agent(
    client: TurnClient,
    system: str,
    user: str,
    toolbox: ToolBox,
    limits: AgentLimits = AgentLimits(),
    *,
    clock: Callable[[], float] = time.monotonic,
) -> AgentResult:
    started = clock()
    sent: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    log: list[dict[str, Any]] = copy.deepcopy(sent)
    #: sent の添字 → (省略時の見出し, 読み直す番号)。省略済みは消す。
    labels: dict[int, tuple[str, int]] = {}
    totals = _Totals()
    finish = "max_turns"
    references: tuple[str, ...] = ()
    nudged = False
    turns = 0
    toolbox.max_lookups = limits.max_lookups

    while turns < limits.max_turns:
        if clock() - started > limits.time_limit_sec:
            raise AgentTimeout(f"exceeded {limits.time_limit_sec:.0f}s after {turns} turns")
        totals.elided += _elide(sent, labels, limits)
        turn = client.turn(sent, TOOL_SPECS)
        turns += 1
        totals.add(turn)

        message = turn.assistant_message()
        sent.append(message)
        log.append({**copy.deepcopy(message), "reasoning": turn.generation.reasoning})

        if not turn.tool_calls:
            if nudged:
                finish = "no_tool_call"
                break
            nudged = True
            nudge = {"role": "user", "content": NUDGE}
            sent.append(nudge)
            log.append(dict(nudge))
            continue

        done = False
        for position, call in enumerate(turn.tool_calls, 1):
            result = toolbox.run(call.name, call.arguments)
            content = result.content
            if position == len(turn.tool_calls):
                # 残りの手数を見せる。上限で打ち切られる前に見直しと submit を済ませられるように
                note = f"turn {turns} of {limits.max_turns}; {limits.max_turns - turns} left"
                if limits.max_lookups:
                    note += f"; {toolbox.lookups_left()} lookups left"
                content += f"\n\n[{note}]"
            reply = {"role": "tool", "tool_call_id": call.id, "content": content}
            if call.name in _ELIDABLE and result.label and not result.error:
                labels[len(sent)] = (result.label, result.record)
            sent.append(reply)
            log.append(dict(reply))
            if result.finished:
                finish, references, done = "submit", result.references, True
                # submit の後ろに並んだ呼び出しは実行しない（提出後にコードを変えない）
                break
        if done:
            break

    elapsed = clock() - started
    return AgentResult(
        code=toolbox.code.text,
        finish=finish,
        turns=turns,
        references=references,
        tool_counts=dict(toolbox.calls),
        searches=tuple(toolbox.searches),
        fetched_urls=tuple(toolbox.fetched_urls),
        blocked_urls=tuple(toolbox.blocked_urls),
        tool_errors=toolbox.errors,
        edits=toolbox.code.edits,
        elided=totals.elided,
        usage=Usage(
            prompt_tokens=totals.prompt,
            completion_tokens=totals.completion,
            total_tokens=totals.total,
        ),
        reasoning="\n\n".join(totals.reasoning),
        answer_tokens=totals.answer_tokens,
        reasoning_tokens=totals.reasoning_tokens,
        latency_sec=totals.latency,
        llm_latency_sec=totals.latency,
        retries=totals.retries,
        model=totals.model,
        messages=tuple(log),
        elapsed_sec=elapsed,
        retry_wait_sec=totals.retry_wait,
        wall_sec=max(0.0, elapsed - totals.retry_wait),
    )


def _size(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        total += len(message.get("content") or "")
        if message.get("tool_calls"):
            total += len(json.dumps(message["tool_calls"], ensure_ascii=False))
    return total


def _elide(sent: list[dict[str, Any]], labels: dict[int, tuple[str, int]], limits: AgentLimits) -> int:
    """履歴が大きすぎれば、古いツール結果から本文を見出しに置き換える。置き換えた数を返す。

    直近 ``keep_recent`` 件と、system・user（対象コード）は残す。
    置き換えても収まらなければそのまま送る（溢れたらサーバがエラーを返し、retry の対象になる）。
    """
    if _size(sent) <= limits.context_chars:
        return 0
    tool_indexes = [i for i, m in enumerate(sent) if m["role"] == "tool"]
    protected = set(tool_indexes[-limits.keep_recent :]) if limits.keep_recent > 0 else set()
    count = 0
    for index in sorted(labels):
        if _size(sent) <= limits.context_chars:
            break
        if index in protected:
            continue
        label, record = labels.pop(index)
        sent[index] = {
            **sent[index],
            "content": f"(record {record}, shortened to save context: {label}. "
            f"Call view_record with record={record} to see it again.)",
        }
        count += 1
    return count


@dataclass
class _Totals:
    prompt: int = 0
    completion: int = 0
    total: int = 0
    latency: float = 0.0
    #: 失敗した試行とバックオフ（各ターンの elapsed − latency）。
    retry_wait: float = 0.0
    retries: int = 0
    model: str = ""
    reasoning: list[str] = field(default_factory=list)
    answer_tokens: int | None = None
    reasoning_tokens: int | None = None
    elided: int = 0

    def add(self, turn: ChatTurn) -> None:
        g = turn.generation
        self.prompt += g.usage.prompt_tokens
        self.completion += g.usage.completion_tokens
        self.total += g.usage.total_tokens
        self.latency += g.latency_sec
        self.retry_wait += max(0.0, g.elapsed_sec - g.latency_sec)
        self.retries += g.retries
        self.model = g.model or self.model
        if g.reasoning:
            self.reasoning.append(g.reasoning)
        # tokenizer 未設定なら None のまま（0 と区別する）
        if g.answer_tokens is not None:
            self.answer_tokens = (self.answer_tokens or 0) + g.answer_tokens
        if g.reasoning_tokens is not None:
            self.reasoning_tokens = (self.reasoning_tokens or 0) + g.reasoning_tokens
