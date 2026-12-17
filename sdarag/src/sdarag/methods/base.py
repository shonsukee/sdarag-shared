"""比較手法の共通インタフェース。

どの手法も受け取るのは「対象コード」と「自分の検索が返したもの」だけ。
誤用の箇所・種別・正解コードはどの手法にも渡らない。この対称性が比較の公平性を担保する。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class RepairInput:
    case_id: str
    provider: str
    language: str
    code: str
    source_path: Path | None = None
    #: ``code`` が元ファイルから絞られているか。全手法に同じ入力を渡すため、
    #: 絞りは手法より前（リクエスト生成時）に 1 回だけ行う。
    windowed: bool = False
    #: 絞る前の文字数。ログに残して条件を追えるようにする。
    original_chars: int = 0
    #: 残したスコープ名。
    kept_scopes: tuple[str, ...] = ()


@dataclass(frozen=True)
class MethodContext:
    """手法がプロンプトへ差し込む参照情報と、その計測値。"""

    text: str
    context_tokens_estimate: int = 0
    truncated: bool = False
    dropped: int = 0
    details: dict[str, object] = field(default_factory=dict)
    #: 修正先の仕様の説明文。プロンプトに ``{target}`` を持つ手法だけが使う。
    target: str = ""


class RunTimeout(RuntimeError):
    """1 試行の上限時間を超えた。ランナーは ``skip_<n>.json``（status=timeout）を残し、採点しない。

    通信の失敗（retry で回し直す）と分けるために専用の型にする。
    """


class RepairMethod(Protocol):
    name: str

    def build_context(self, request: RepairInput) -> MethodContext:
        """対象コードだけを見て参照情報を組み立てる。"""
        ...
