"""パイプライン全体で共有するデータ構造。

流れ:
    誤用コード -> RequestFact 群 -> Delta 群 -> RetrievedDelta 群 -> 差分カード -> パッチ
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal


DeltaKind = Literal["endpoint", "auth", "parameter", "body", "scope"]

#: ``scope`` は OAuth スコープの誤用（接尾辞の欠落・旧スコープ）を表す。auth に
#: 混ぜない: auth の事実は Authorization ヘッダから立つので、混ぜるとスコープの
#: 事実から Fitbit OAuth1 -> OAuth2 の Delta が毎回引かれる。
DELTA_KINDS: tuple[str, ...] = ("endpoint", "auth", "parameter", "body", "scope")

#: 認証まわりの痕跡。これが取れたら auth Delta を探しに行く。
AUTH_SIGNALS: tuple[str, ...] = ("hmac", "base64", "timestamp", "nonce", "signature")


_URL_HOST = re.compile(r"^[a-z][a-z0-9+.-]*://([^/:?#]+)", re.IGNORECASE)


@dataclass(frozen=True)
class RequestAllowlist:
    """provider の API とみなす URL の範囲。これ以外の URL / パスは事実にしない。

    誤用コードは他 API (Whoop / Withings / 自前のサーバ) も一緒に呼ぶことが多く、
    それらが事実になると無関係な Delta をベクトル検索で引き寄せる。
    ホストを持つ URL はホストで、持たないパスは先頭の接頭辞で判定する。
    定義は provider 側 (``specs.providers``) に置き、抽出器に provider 名を書かない。
    """

    hosts: tuple[str, ...]
    path_prefixes: tuple[str, ...]

    def allows(self, endpoint: str) -> bool:
        match = _URL_HOST.match(endpoint)
        if match:
            return match.group(1).lower() in {host.lower() for host in self.hosts}
        path = re.split(r"[?#]", endpoint, maxsplit=1)[0]
        return any(_has_segment_prefix(path, prefix) for prefix in self.path_prefixes)


def _has_segment_prefix(path: str, prefix: str) -> bool:
    """``/1/user`` は ``/1/user/-/x`` と ``/1/user.json`` に合い、``/1/users`` には合わない。"""
    prefix = prefix.rstrip("/")
    if not path.startswith(prefix):
        return False
    rest = path[len(prefix):]
    return rest == "" or rest[0] in "/."


@dataclass(frozen=True)
class RequestFact:
    """誤用コードから抽出した 1 本の HTTP リクエストの姿。

    これが検索クエリの単位になる。1 つの関数に複数の誤用があれば
    fact も複数出るので、fact ごとに独立して Delta を引く。
    """

    fact_id: str
    source_name: str
    line: int | None = None
    method: str | None = None
    url: str | None = None
    path: str | None = None
    headers: tuple[str, ...] = ()
    params: tuple[str, ...] = ()
    body_keys: tuple[str, ...] = ()
    auth_signals: tuple[str, ...] = ()
    #: OAuth スコープ。Google は完全 URL、Fitbit はスコープ語のまま入れる。
    scopes: tuple[str, ...] = ()

    def kinds(self) -> tuple[str, ...]:
        """この事実から探しにいく Delta.kind。

        誤用の種別は入力として与えられない。取れた事実の種類から機械的に決める。
        """
        kinds: list[str] = []
        if self.url or self.path:
            kinds.append("endpoint")
        if self.headers or self.auth_signals:
            kinds.append("auth")
        if self.params:
            kinds.append("parameter")
        if self.body_keys:
            kinds.append("body")
        if self.scopes:
            kinds.append("scope")
        return tuple(kinds)

    def query_text(self) -> str:
        """ベクトル検索へ投げるテキスト。Delta.embed_text と対になる形にする。"""
        lines: list[str] = []
        if self.method or self.path or self.url:
            lines.append(" ".join(part for part in (self.method, self.path or self.url) if part))
        if self.headers:
            lines.append("headers: " + ", ".join(self.headers))
        if self.params:
            lines.append("params: " + ", ".join(self.params))
        if self.body_keys:
            lines.append("body: " + ", ".join(self.body_keys))
        if self.auth_signals:
            lines.append("auth: " + ", ".join(self.auth_signals))
        if self.scopes:
            lines.append("scopes: " + ", ".join(self.scopes))
        return "\n".join(lines)


@dataclass(frozen=True)
class OldSignals:
    """Delta の旧側を決定的にマッチさせるための手がかり。

    誤用コードは旧仕様に似ているので、まずここで突き合わせる。
    外れたものだけベクトル検索へ回す。
    """

    paths: tuple[str, ...] = ()
    methods: tuple[str, ...] = ()
    headers: tuple[str, ...] = ()
    params: tuple[str, ...] = ()
    body_keys: tuple[str, ...] = ()
    #: 決定的マッチは完全一致（大文字小文字は区別しない）。
    scopes: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpecRef:
    """Delta が指す仕様ノードへの参照。"""

    node_id: str
    label: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class Delta:
    """提案手法の検索単位。旧仕様要素から新仕様要素への対応そのもの。

    ``to_refs`` が空の Delta は「削除されて置換先が無い」ことを表す。
    その場合は ``detail`` に代替手段を書く。
    """

    delta_id: str
    provider: str
    kind: str
    summary: str
    detail: str = ""
    from_refs: tuple[SpecRef, ...] = ()
    to_refs: tuple[SpecRef, ...] = ()
    old_signals: OldSignals = field(default_factory=OldSignals)
    evidence_old: str = ""
    evidence_new: str = ""
    embed_text: str = ""

    @property
    def is_removal(self) -> bool:
        return not self.to_refs


@dataclass(frozen=True)
class SpecNode:
    """Delta の TO 側から辿って集めた新仕様の周辺情報。"""

    node_id: str
    label: str
    name: str | None = None
    description: str | None = None
    properties: dict[str, str] = field(default_factory=dict)
    hop: int = 1
    via: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievedDelta:
    """引かれた Delta と、その TO 側から展開した周辺。"""

    delta: Delta
    score: float
    matched_by: Literal["deterministic", "vector"]
    fact_ids: tuple[str, ...]
    neighbours: tuple[SpecNode, ...] = ()


@dataclass(frozen=True)
class UnmetRequirement:
    """新側の操作が要るのに、誤用コードに書かれていない要件 1 つ。

    ``alternatives`` は「いずれか 1 つ」で足りる候補（スコープ）。ヘッダと
    パラメータは 1 要素。``generated_by`` はヘッダの作り方（署名の手順など）。
    """

    kind: Literal["header", "scope", "parameter"]
    alternatives: tuple[SpecNode, ...]
    #: 要件を要る操作の表示（``GET /v1.1/devices (Get device list)``）。
    operations: tuple[str, ...]
    fact_ids: tuple[str, ...]
    generated_by: tuple[SpecNode, ...] = ()


@dataclass(frozen=True)
class RetrievalResult:
    """1 ケース分の検索結果。実験ログにそのまま落とす。"""

    facts: tuple[RequestFact, ...]
    deltas: tuple[RetrievedDelta, ...]
    dropped_delta_ids: tuple[str, ...] = ()
    truncated: bool = False
    #: 新側の操作の要件のうち、誤用コードに書かれていないもの。``retrieve.requirements`` を参照。
    unmet_requirements: tuple[UnmetRequirement, ...] = ()

    @property
    def deterministic_hit_ratio(self) -> float:
        if not self.deltas:
            return 0.0
        hits = sum(1 for item in self.deltas if item.matched_by == "deterministic")
        return hits / len(self.deltas)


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
