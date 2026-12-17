"""実行時設定。環境変数と CLI オプションの境界をここに閉じる。"""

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
class WebSearchChatConfig:
    """BL-web 用。仕様ページを取得できる生成エンドポイント (lmsearch)。

    生成モデルは SDA-RAG / BL-0 と**同じ**ものを指す。ここが違うと
    「リンク先を読めることの寄与」ではなく「モデルの差」を測ってしまう。
    取得はサーバ側で走るため、こちら側に取得クライアントは持たない。

    ``mode`` / ``inject`` は **ヘッダ** で渡す。body に入れてもゲートウェイは
    読まない (実測で 130 実行ぶん無音で無視された)。
    """

    base_url: str = field(
        default_factory=lambda: _env("SDARAG_WEB_BASE_URL", "http://192.168.1.10:8000/v1")
    )
    model: str = field(default_factory=lambda: _env("SDARAG_WEB_MODEL", "openai/gpt-oss-120b:2"))
    api_key: str = field(default_factory=lambda: _env("SDARAG_WEB_API_KEY", "not-needed"))
    #: ``links`` = プロンプトに書いた仕様リンクだけを取得する。
    #: ``always`` は検索エンジン任せで、クエリが誤用コードになるため使わない。
    mode: str = field(default_factory=lambda: _env("SDARAG_WEB_MODE", "links"))
    #: ``prepend`` = クライアントの system / user を保ち、取得本文を差し込むだけ。
    #: ``augment`` にすると日本語・出典必須のペルソナが被さり、修正コードが返らない。
    inject: str = field(default_factory=lambda: _env("SDARAG_WEB_INJECT", "prepend"))
    #: 未設定なら SDARAG_TEMPERATURE に揃える。手法間で生成条件を変えないため。
    temperature: float = field(
        default_factory=lambda: _env_float(
            "SDARAG_WEB_TEMPERATURE", _env_float("SDARAG_TEMPERATURE", 0.2)
        )
    )
    timeout_sec: int = field(default_factory=lambda: _env_int("SDARAG_WEB_TIMEOUT", 600))
    max_retries: int = field(default_factory=lambda: _env_int("SDARAG_WEB_RETRIES", 3))
    # サンプリングは SDARAG_WEB_* を先に、無ければ SDARAG_CHAT_* を読む（同一条件が既定）。
    # ゲートウェイ (lmsearch) はこれらを上流の回答生成へそのまま渡す。
    top_p: float | None = field(
        default_factory=lambda: _env_opt_float("SDARAG_WEB_TOP_P", "SDARAG_CHAT_TOP_P")
    )
    top_k: int | None = field(
        default_factory=lambda: _env_opt_int("SDARAG_WEB_TOP_K", "SDARAG_CHAT_TOP_K")
    )
    min_p: float | None = field(
        default_factory=lambda: _env_opt_float("SDARAG_WEB_MIN_P", "SDARAG_CHAT_MIN_P")
    )
    presence_penalty: float | None = field(
        default_factory=lambda: _env_opt_float(
            "SDARAG_WEB_PRESENCE_PENALTY", "SDARAG_CHAT_PRESENCE_PENALTY"
        )
    )
    repetition_penalty: float | None = field(
        default_factory=lambda: _env_opt_float(
            "SDARAG_WEB_REPETITION_PENALTY", "SDARAG_CHAT_REPETITION_PENALTY"
        )
    )
    max_tokens: int | None = field(
        default_factory=lambda: _env_opt_int("SDARAG_WEB_MAX_TOKENS", "SDARAG_MAX_TOKENS")
    )
    disable_thinking: bool = field(
        default_factory=lambda: _env_flag("SDARAG_WEB_DISABLE_THINKING", "SDARAG_DISABLE_THINKING")
    )
    reasoning_effort: str | None = field(
        default_factory=lambda: _env_opt_str("SDARAG_WEB_REASONING_EFFORT", "SDARAG_REASONING_EFFORT")
    )
    #: 仕様 URL 一覧から**取得するページをモデル自身に選ばせる**か。
    #:
    #: 切ると「ホストごとに最も浅い URL を 1 本」という機械的な代表選びに戻る。
    #: 実測でその選び方は Fitbit で
    #: ``dev.fitbit.com/build/reference/web-api/nutrition-timeseries/`` を代表に
    #: しており、18 ケースのほとんどと無関係なページを読ませていた。
    select: bool = field(default_factory=lambda: _env("SDARAG_WEB_SELECT", "1") not in {"0", "false", ""})
    #: 選ばせる本数。ゲートウェイは書かれたリンクを**全部**取得するので、
    #: 増やすほど本文がプロンプトを圧迫する。公表実験は 2 本だった。
    max_links: int = field(default_factory=lambda: _env_int("SDARAG_WEB_MAX_LINKS", 3))


@dataclass(frozen=True)
class EmbeddingConfig:
    """埋め込み。Phase 1 はリモート、Phase 2 でローカルへ差し替える。"""

    base_url: str = field(default_factory=lambda: _env("SDARAG_EMBED_BASE_URL", "https://api.openai.com/v1"))
    model: str = field(default_factory=lambda: _env("SDARAG_EMBED_MODEL", "text-embedding-3-large"))
    api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    timeout_sec: int = field(default_factory=lambda: _env_int("SDARAG_EMBED_TIMEOUT", 120))
    batch_size: int = field(default_factory=lambda: _env_int("SDARAG_EMBED_BATCH", 64))


@dataclass(frozen=True)
class Neo4jConfig:
    uri: str = field(default_factory=lambda: _env("NEO4J_URI", "bolt://localhost:7687"))
    user: str = field(default_factory=lambda: _env("NEO4J_USER", "neo4j"))
    password: str = field(default_factory=lambda: _env("NEO4J_PASSWORD", "neo4j"))
    database: str = field(default_factory=lambda: _env("NEO4J_DATABASE", "neo4j"))


@dataclass(frozen=True)
class RetrievalConfig:
    """検索の挙動。ここの値がそのまま実験の軸になる。"""

    top_k: int = field(default_factory=lambda: _env_int("SDARAG_TOP_K", 8))
    score_threshold: float = field(default_factory=lambda: _env_float("SDARAG_SCORE_THRESHOLD", 0.25))
    max_hops: int = field(default_factory=lambda: _env_int("SDARAG_MAX_HOPS", 2))
    #: 差分カード全体の上限トークン数。0 で無制限（既定）。
    #:
    #: 4000 だと Fitbit で引けた Delta のうち 33 項目が予算で落ち、修正に要る
    #: 対応先がカードから消えていた。生成側の n_ctx (82688) には余裕があるので
    #: 切らない（2026-11-17 第一著者の決定）。
    context_token_budget: int = field(default_factory=lambda: _env_int("SDARAG_TOKEN_BUDGET", 0))
    embed_text_strategy: str = field(default_factory=lambda: _env("SDARAG_EMBED_TEXT_STRATEGY", "old_heavy"))
    #: 入力コードの上限文字数。超えたらリクエストを含むスコープだけに絞る。
    #:
    #: 修正後のコード全体を返させる設計なので、コードは prompt と completion に
    #: 2 回現れる。60,000 字（約 17k トークン）なら出力上限 32,768 と
    #: context 128k に収まり、118 ケース中 111 件は切らずに渡せる（12,000 字では 83 件）。
    #: 2026-12-09 第一著者が 12,000 → 60,000 に変更。12,000 は共用サーバの
    #: gpt-oss で 22,786 字のケースが 20 分以上返らなかったための値だった。
    #: 0 で無効（絞らない）。
    max_code_chars: int = field(default_factory=lambda: _env_int("SDARAG_MAX_CODE_CHARS", 60000))


@dataclass(frozen=True)
class AgentConfig:
    """bl_agent の設定（plan 2026-12-09 B-4・B-8）。生成条件は ``ChatConfig`` を共有する。"""

    #: skill の置き場。正本はリポジトリの ``prompts/skills``、ここへは ``run_qwen.sh skills`` で写す。
    #: リポジトリの外に置くのは第一著者の決定（12-09）。どの版かは run に sha256 で残す。
    skills_dir: Path = field(
        default_factory=lambda: Path(_env("BL_AGENT_SKILLS_DIR", "~/.agents/skills")).expanduser()
    )
    skill: str = field(default_factory=lambda: _env("BL_AGENT_SKILL", "rest-api-migration"))
    #: 仮置き。試走のターン数を見て決める（Q-B3）。
    max_turns: int = field(default_factory=lambda: _env_int("BL_AGENT_MAX_TURNS", 30))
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


@dataclass(frozen=True)
class Settings:
    root: Path
    chat: ChatConfig = field(default_factory=ChatConfig)
    web_chat: WebSearchChatConfig = field(default_factory=WebSearchChatConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    neo4j: Neo4jConfig = field(default_factory=Neo4jConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)

    @property
    def yaml_dir(self) -> Path:
        return self.root / "data" / "yaml"

    @property
    def delta_dir(self) -> Path:
        """Delta YAML の置き場所。

        Fitbit は DsLs と同じく移行の種類ごとにグラフを分けて回す
        (``data/delta_profiles/<profile>``)。``SDARAG_DELTA_DIR`` で差し替える。
        仕様 YAML (``yaml_dir``) は共通なので差し替えない。
        """
        override = _env("SDARAG_DELTA_DIR", "")
        if override:
            return Path(override)
        return self.root / "data" / "yaml" / "deltas"

    @property
    def delta_profiles_dir(self) -> Path:
        """仕様変更ごとの Delta の置き場所（``delta from-deprecated`` の出力先）。"""
        return self.root / "data" / "delta_profiles"

    @property
    def delta_manual_dir(self) -> Path:
        """手書きの Delta。``delta_dir`` の外に置く（loader は配下を再帰で読むため）。"""
        return self.root / "data" / "delta_manual"

    @property
    def cypher_dir(self) -> Path:
        return self.root / "data" / "cypher"

    @property
    def cache_dir(self) -> Path:
        return self.root / "tmp" / "cache"

    @property
    def dataset_dir(self) -> Path:
        """ベンチマークデータセット ``modules/data``。

        ``modules/`` は submodule で**リポジトリルート直下**にある。``root`` は
        sdarag パッケージのディレクトリ (``--root``、既定は CWD) なので 1 段上を見る。
        別配置やテストからは ``SDARAG_DATASET_DIR`` で明示的に上書きする。
        """
        override = _env("SDARAG_DATASET_DIR", "")
        if override:
            return Path(override)
        return self.root.parent / "modules" / "data"


class DatasetMissingError(RuntimeError):
    """ベンチマークデータセットが無い、または空。

    submodule ``modules/`` が未初期化のまま評価すると、ラベルが 0 件のまま
    **エラーを出さずに数字だけ違う表**ができる。これが最も危険な無言故障なので、
    ラベルを引く経路では 0 件を許さず必ずこの例外で落とす。
    """
