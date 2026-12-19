"""生成モデルのクライアント。

LAN 上の LM Studio を OpenAI 互換エンドポイントとして叩く。
``stream: false`` の単発リクエスト。多ターン（bl_agent）は ``turn`` に履歴ごと渡す。
``usage`` は RQ2 の主指標そのものなので必ず持ち帰る。返らなければ再試行する。
生成時間は成功した 1 回のリクエストだけを測る（``_post``）。

推論モデルの思考は ``content`` に混ざって返ることがある。LM Studio + Qwen3.8 では
開始タグがテンプレート側にあるため ``…思考…</think>`` の後に回答が続く形になり、
閉じタグしか現れない（2026-11-29 実測）。``split_reasoning`` で外し、
``text`` には回答だけを、``reasoning`` には外した思考を入れる。
"""

from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from agent.config import ChatConfig
from agent.tokens import count_tokens, tokenizer_spec
from agent.models import GenerationResult, Usage


class ChatError(RuntimeError):
    """生成に失敗した。provider / model / 試行回数を含めて投げる。"""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    #: JSON 文字列のまま持つ。壊れていてもここでは解釈せず、ツール側でエラーとして返す。
    arguments: str


@dataclass(frozen=True)
class ChatTurn:
    """ツールつき生成の 1 ターン。"""

    generation: GenerationResult
    tool_calls: tuple[ToolCall, ...] = ()

    def assistant_message(self) -> dict[str, Any]:
        """次のターンへ戻す assistant 発言。

        思考は入れない。Qwen のテンプレートも過去ターンの思考は落とすので、
        入れても context を食うだけ。思考は記録（trajectory）側に残す。
        """
        message: dict[str, Any] = {"role": "assistant", "content": self.generation.text}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}
                for call in self.tool_calls
            ]
        return message


@dataclass(frozen=True)
class ChatClient:
    config: ChatConfig
    #: エンドポイント固有の追加 body パラメータ。
    extra_payload: dict[str, Any] = field(default_factory=dict)
    #: エンドポイント固有の追加ヘッダ。lmsearch ゲートウェイの
    #: ``X-LMSearch-Mode`` などはヘッダでしか受け付けられない。body に
    #: 入れても無音で無視されるので、指定手段を取り違えないこと。
    extra_headers: dict[str, str] = field(default_factory=dict)
    #: 生成時間をゲートウェイ (lmsearch) の申告 ``lmsearch.answer_sec`` から取る（bl_web）。
    #: 往復にはページの取得が入るが、比べるのは LLM の生成だけ（2026-12-19 第一著者）。
    #: 申告の無い古いゲートウェイでは定義の違う時間が混ざるので、記録せずに止める。
    gateway_timing: bool = False

    def complete(self, system: str, user: str) -> GenerationResult:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return self._generate(messages, tools=None).generation

    def turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatTurn:
        """ツールつきで 1 ターン生成する（bl_agent 用）。会話の履歴は呼び出し側が持つ。"""
        return self._generate(messages, tools=tools)

    def _generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> ChatTurn:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "temperature": self.config.temperature,
        }
        if tools:
            payload["tools"] = tools
        payload.update(sampling_payload(self.config))
        payload.update(self.extra_payload)
        started = time.monotonic()
        data, retries, latency = self._post("/chat/completions", payload)
        elapsed = time.monotonic() - started

        try:
            choice = data["choices"][0]
            message = choice["message"]
            raw = message["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ChatError(f"Unexpected response shape from {self.config.base_url}: {data!r}") from exc

        if self.gateway_timing:
            latency = _gateway_answer_sec(data, self.config.base_url)

        text, inline_reasoning = split_reasoning(raw or "")
        # サーバが思考を別フィールドに分けた場合はそちらも記録する
        separate = message.get("reasoning_content") or message.get("reasoning") or ""
        reasoning = "\n".join(part for part in (separate, inline_reasoning) if part)
        spec = tokenizer_spec()

        generation = GenerationResult(
            text=text,
            reasoning=reasoning,
            finish_reason=str(choice.get("finish_reason") or ""),
            answer_tokens=count_tokens(text, spec),
            reasoning_tokens=count_tokens(reasoning, spec),
            usage=_parse_usage(data.get("usage")),
            latency_sec=latency,
            elapsed_sec=elapsed,
            retries=retries,
            model=str(data.get("model") or self.config.model),
        )
        return ChatTurn(generation=generation, tool_calls=_parse_tool_calls(message.get("tool_calls")))

    def _post(self, path: str, payload: dict) -> tuple[dict, int, float]:
        """``(応答, 失敗した試行の数, 成功した試行の所要時間)`` を返す。

        所要時間は**成功した 1 回**の、リクエスト送信から応答本文を読み終えるまで。
        失敗した試行とバックオフの待ちは含めない。失敗を統計から除いて件数だけ別に
        報告するのは llmperf などの計測と同じ扱い（``tools/cost_report.py`` の冒頭）。

        ``usage`` が無い・0 の応答は計測できないので失敗として投げ直す。
        """
        url = self.config.base_url.rstrip("/") + path
        body = json.dumps(payload).encode("utf-8")
        last_error: Exception | None = None

        for attempt in range(self.config.max_retries):
            request = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.config.api_key}",
                    **self.extra_headers,
                },
                method="POST",
            )
            try:
                started = time.monotonic()
                with urllib.request.urlopen(request, timeout=self.config.timeout_sec) as response:
                    raw = response.read()
                latency = time.monotonic() - started
                data = json.loads(raw.decode("utf-8"))
                if not has_usage(data):
                    # 200 で {"error": …} が返ることがある。本文の先頭を残さないと原因を追えない
                    head = raw[:300].decode("utf-8", "replace")
                    raise MissingUsageError(f"no token usage in response: {_usage_of(data)!r} (body starts: {head!r})")
                return data, attempt, latency
            except (
                urllib.error.URLError,
                TimeoutError,
                json.JSONDecodeError,
                MissingUsageError,
                # 応答を読んでいる途中の切断（IncompleteRead・接続リセット）。urlopen は URLError に包まない
                http.client.HTTPException,
                ConnectionError,
            ) as exc:
                last_error = exc
                if attempt + 1 < self.config.max_retries:
                    # 別マシン依存なのでネットワーク断がありうる。指数バックオフで待つ。
                    time.sleep(2 ** attempt)

        raise ChatError(
            f"Chat request failed after {self.config.max_retries} attempts "
            f"(url={url}, model={self.config.model}): {last_error}"
        ) from last_error


def sampling_payload(config: object) -> dict[str, Any]:
    """設定のうち値のあるサンプリング項目だけを body に載せる。

    ``ChatConfig`` と ``WebSearchChatConfig`` の両方を受ける。
    """
    payload: dict[str, Any] = {}
    for key in ("top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty", "max_tokens"):
        value = getattr(config, key, None)
        if value is not None:
            payload[key] = value
    effort = getattr(config, "reasoning_effort", None)
    if getattr(config, "disable_thinking", False):
        if effort:
            raise ValueError(f"思考を切る指定と reasoning_effort={effort!r} は同時に使えない")
        # Qwen3 系は enable_thinking、Qwen3.8-27B は reasoning_effort を読む。
        # テンプレートは知らない引数を無視するので両方入れる。LM Studio はどちらも無視する。
        payload["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "none"}
    elif effort:
        # LM Studio は chat_template_kwargs を無視することがあるので、OpenAI 互換の最上位にも載せる
        payload["reasoning_effort"] = effort
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": effort}
    return payload


_THINK_OPEN = re.compile(r"^\s*<think>", re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)


def split_reasoning(content: str) -> tuple[str, str]:
    """``(回答, 思考)`` に分ける。

    - ``</think>`` があれば、最後の閉じタグまでを思考とみなす。開始タグが
      テンプレート側に入る形式では閉じタグしか現れないため、開始タグは要求しない
    - 開始タグだけで閉じていなければ、上限で切れて回答に届かなかった。回答は空
    - タグが無ければ全体が回答
    """
    closes = list(_THINK_CLOSE.finditer(content))
    if closes:
        last = closes[-1]
        reasoning = _THINK_OPEN.sub("", content[: last.start()], count=1)
        return content[last.end():].strip(), reasoning.strip()
    if _THINK_OPEN.match(content):
        return "", _THINK_OPEN.sub("", content, count=1).strip()
    return content, ""


def _parse_tool_calls(raw: object) -> tuple[ToolCall, ...]:
    if not isinstance(raw, list):
        return ()
    calls: list[ToolCall] = []
    for index, item in enumerate(raw):
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict):
            continue
        arguments = function.get("arguments")
        # OpenAI 互換は文字列で返すが、dict で返すサーバもある。ツール側の解釈を 1 通りにする
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
        # tool の返答は id で対応づける。id を返さないサーバでも履歴が組めるよう順番で振る
        calls.append(ToolCall(id=str(item.get("id") or f"call_{index}"), name=str(function.get("name") or ""), arguments=arguments))
    return tuple(calls)


class MissingUsageError(RuntimeError):
    """応答に ``usage`` が無い、または 0。トークン数を測れないので再試行する。"""


def _usage_of(data: object) -> object:
    return data.get("usage") if isinstance(data, dict) else None


def has_usage(data: object) -> bool:
    """入力・出力のトークン数がどちらも 1 以上で返っているか。

    0 は「測れなかった」の印で、実際に 0 トークンだったわけではない（lmsearch は
    上流が ``usage`` を返さないと 0 を返す）。平均に混ぜると値が下がるので通さない。
    """
    raw = _usage_of(data)
    if not isinstance(raw, dict):
        return False
    try:
        return int(raw.get("prompt_tokens") or 0) > 0 and int(raw.get("completion_tokens") or 0) > 0
    except (TypeError, ValueError):
        return False


def _gateway_answer_sec(data: dict[str, Any], base_url: str) -> float:
    """lmsearch が申告した回答の生成時間。無ければ ``ChatError``（やり直しても変わらない）。"""
    timing = data.get("lmsearch")
    value = timing.get("answer_sec") if isinstance(timing, dict) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    raise ChatError(
        f"lmsearch が回答の生成時間（lmsearch.answer_sec）を返さない (url={base_url}, got={timing!r})。"
        " 共有リポジトリを pull して lmsearch を起動し直す"
    )


def _parse_usage(raw: object) -> Usage:
    if not isinstance(raw, dict):
        return Usage()
    return Usage(
        prompt_tokens=int(raw.get("prompt_tokens") or 0),
        completion_tokens=int(raw.get("completion_tokens") or 0),
        total_tokens=int(raw.get("total_tokens") or 0),
    )
