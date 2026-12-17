"""思考を外した回答のトークン数を手元で数える。

サーバの ``usage.completion_tokens`` は思考を含んだ合計で、内訳は返らない
（LM Studio + Qwen3.8 では思考が ``content`` に混ざる）。RQ2 で比べたいのは
回答の長さなので、``llm.chat.split_reasoning`` で外した後の文字列を
生成モデルと同じ tokenizer で数え直す。

``SDARAG_TOKENIZER`` に ``tokenizer.json`` のパスか Hugging Face のリポジトリ ID
（例: ``Qwen/Qwen3.8-27B``）を書く。量子化 (GGUF) では tokenizer は変わらないので、
元モデルのものを使ってよい。未設定なら数えない（``None``）。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any


class TokenizerError(RuntimeError):
    """tokenizer を読めない。設定したのに数えられないまま実験を続けないため投げる。"""


def tokenizer_spec() -> str:
    return os.environ.get("SDARAG_TOKENIZER", "").strip()


@lru_cache(maxsize=4)
def _load(spec: str) -> Any:
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise TokenizerError(
            f"SDARAG_TOKENIZER={spec!r} is set but the 'tokenizers' package is missing. "
            "Install it with `pip install -e \".[tokens]\"`."
        ) from exc
    try:
        if Path(spec).is_file():
            return Tokenizer.from_file(spec)
        return Tokenizer.from_pretrained(spec)
    except Exception as exc:  # noqa: BLE001 - 取得元ごとに例外型が違う
        raise TokenizerError(f"Failed to load tokenizer from SDARAG_TOKENIZER={spec!r}: {exc}") from exc


def count_tokens(text: str, spec: str | None = None) -> int | None:
    """``text`` のトークン数。tokenizer 未設定なら ``None``。

    特殊トークン（BOS など）は足さない。回答本文の長さだけを測る。
    """
    spec = tokenizer_spec() if spec is None else spec
    if not spec:
        return None
    if not text:
        return 0
    return len(_load(spec).encode(text, add_special_tokens=False).ids)
