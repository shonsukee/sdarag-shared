"""``sdarag/src/sdarag/config.py`` のうち、agent-server が使う部分（ChatConfig, AgentConfig）だけを書き出したもの。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {raw!r}") from exc


def _env_opt_float(*names: str) -> float | None:
    """最初に値のある変数を読む。どれも空なら ``None`` (= リクエストに載せない)。"""
    for name in names:
        if os.environ.get(name):
            return _env_float(name, 0.0)
    return None


def _env_opt_int(*names: str) -> int | None:
    for name in names:
        if os.environ.get(name):
            return _env_int(name, 0)
    return None


def _env_opt_str(*names: str) -> str | None:
    for name in names:
        raw = os.environ.get(name)
        if raw:
            return raw.strip()
    return None


def _env_flag(*names: str) -> bool:
    for name in names:
        raw = os.environ.get(name)
        if raw:
            return raw.strip().lower() not in {"0", "false", "no", "off"}
    return False


@dataclass(frozen=True)
class ChatConfig:
    """生成モデル。LAN 上の LM Studio を OpenAI 互換エンドポイントとして叩く。"""

    base_url: str = field(default_factory=lambda: _env("SDARAG_CHAT_BASE_URL", "http://192.168.1.10:1234/v1"))
    model: str = field(default_factory=lambda: _env("SDARAG_CHAT_MODEL", "openai/gpt-oss-120b"))
    api_key: str = field(default_factory=lambda: _env("SDARAG_CHAT_API_KEY", "not-needed"))
    temperature: float = field(default_factory=lambda: _env_float("SDARAG_TEMPERATURE", 0.2))
    timeout_sec: int = field(default_factory=lambda: _env_int("SDARAG_CHAT_TIMEOUT", 300))
    max_retries: int = field(default_factory=lambda: _env_int("SDARAG_CHAT_RETRIES", 3))
    # ---- サンプリング。未設定の値はリクエストに載せない ----
    # gpt-oss-120b の公表結果は temperature だけを送っていたので、既定の挙動は変えない。
    # 名前は SDARAG_CHAT_TOP_K など。SDARAG_TOP_K は検索の件数で別物。
    top_p: float | None = field(default_factory=lambda: _env_opt_float("SDARAG_CHAT_TOP_P"))
    top_k: int | None = field(default_factory=lambda: _env_opt_int("SDARAG_CHAT_TOP_K"))
    min_p: float | None = field(default_factory=lambda: _env_opt_float("SDARAG_CHAT_MIN_P"))
    presence_penalty: float | None = field(
        default_factory=lambda: _env_opt_float("SDARAG_CHAT_PRESENCE_PENALTY")
    )
    repetition_penalty: float | None = field(
        default_factory=lambda: _env_opt_float("SDARAG_CHAT_REPETITION_PENALTY")
    )
    max_tokens: int | None = field(default_factory=lambda: _env_opt_int("SDARAG_MAX_TOKENS"))
    #: ``chat_template_kwargs`` で推論を切るよう頼む。
    #:
    #: **LM Studio はこれを無視する**（2026-11-29 に qwen3.8-27b 系で実測。
    #: ``enable_thinking`` / ``reasoning_effort`` / ``/no_think`` のどれでも推論が出た）。
    #: LM Studio ではモデル読み込み側の設定で切ること。llama-server / vLLM には効く。
    #: どちらにしても推論ブロックは ``llm.chat`` が出力から外す。
    disable_thinking: bool = field(default_factory=lambda: _env_flag("SDARAG_DISABLE_THINKING"))
    #: 推論レベル（low / medium / high）。全手法で同じ値にする（2026-12-09 第一著者: thinking on・low）。
    reasoning_effort: str | None = field(default_factory=lambda: _env_opt_str("SDARAG_REASONING_EFFORT"))


@dataclass(frozen=True)
class AgentConfig:
    """bl_agent の設定（plan 2026-12-09 B-4・B-8）。生成条件は ``ChatConfig`` を共有する。"""

    #: skill の置き場。正本はリポジトリの ``prompts/skills``、ここへは ``run_qwen.sh skills`` で写す。
    #: リポジトリの外に置くのは第一著者の決定（12-09）。どの版かは run に sha256 で残す。
    skills_dir: Path = field(
        default_factory=lambda: Path(_env("BL_AGENT_SKILLS_DIR", "~/.agents/skills")).expanduser()
    )
    skill: str = field(default_factory=lambda: _env("BL_AGENT_SKILL", "rest-api-migration"))
    #: 試走で 30 ターンを調べものに使い切ったので 50 にした（2026-12-21 第一著者）。
    max_turns: int = field(default_factory=lambda: _env_int("BL_AGENT_MAX_TURNS", 50))
    #: fetch_url と web_search を合わせた回数の上限（ターン上限の 6 割、2026-12-21 第一著者）。0 なら上限なし。
    max_lookups: int = field(default_factory=lambda: _env_int("BL_AGENT_MAX_LOOKUPS", 30))
    #: 他手法の実質の上限（20 分、scoring.md）にそろえる。
    time_limit_sec: float = field(default_factory=lambda: _env_float("BL_AGENT_TIME_LIMIT", 1200.0))
    context_chars: int = field(default_factory=lambda: _env_int("BL_AGENT_CONTEXT_CHARS", 250_000))
    #: ループを回すサーバ（Mac Studio の ``sdarag agent-server``）。例: ``http://192.168.1.10:8001``。
    #: 空なら実験を回すマシンでループとツールを動かす。
    base_url: str = field(default_factory=lambda: _env("SDARAG_AGENT_BASE_URL", ""))
    #: サーバの応答を待つ上限。``time_limit_sec`` に最後の 1 ターンぶんの余裕を足した値より長くする。
    request_timeout_sec: float = field(default_factory=lambda: _env_float("SDARAG_AGENT_TIMEOUT", 3600.0))
    #: サーバと依頼側で共有するトークン。サーバを LAN に出すときは必須（無いと誰でもループと
    #: ページ取得を回せる）。両方のマシンに同じ値を入れる。
    token: str = field(default_factory=lambda: _env("SDARAG_AGENT_TOKEN", ""))
