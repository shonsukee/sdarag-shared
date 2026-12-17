"""``sdarag/src/sdarag/models.py`` のうち、agent-server が使う部分（Usage, GenerationResult）だけを書き出したもの。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class GenerationResult:
    """1 回の生成。トークン数とレイテンシは主結果なので必ず持つ。"""

    text: str
    usage: Usage
    #: 成功した生成リクエストの、送信から応答を読み終えるまで。失敗した試行と待ちは含めない。
    #: bl_agent は問い合わせを投げてから回答が返るまで（全ターンの生成とツールの実行を含む）。
    #: ターンの中で失敗した生成のやり直しと、agent-server での順番待ちは含めない。
    latency_sec: float
    #: 失敗した試行とバックオフの待ちも含めた全体の経過時間。
    elapsed_sec: float = 0.0
    #: 成功までに失敗した試行の数。
    retries: int = 0
    model: str = ""
    #: 出力から外した思考。``text`` には含まれない。
    reasoning: str = ""
    #: ``length`` なら上限で切れている。思考の途中で切れると ``text`` が空になる。
    finish_reason: str = ""
    #: ``text``（思考を外した回答）を ``SDARAG_TOKENIZER`` で数えた値。未設定なら None。
    #: ``usage.completion_tokens`` は思考込みのサーバ値なので、回答の長さはこちらで比べる。
    answer_tokens: int | None = None
    #: 外した思考を同じ tokenizer で数えた値。
    reasoning_tokens: int | None = None
