"""bl_agent のループを回すサーバ。生成モデル（LM Studio）と同じマシンで動かす。

    sdarag agent-server                                   # 127.0.0.1:8001（このマシンからだけ）
    sdarag agent-server --host 0.0.0.0                    # LAN に出す（研究室の誰でも使える）
    SDARAG_AGENT_TOKEN=... sdarag agent-server --host 0.0.0.0   # 使う人を限るときだけトークンを付ける
    python -m agent.server --host 0.0.0.0          # sdarag の CLI が無い共有リポジトリから

- ``GET /healthz`` の ``shared`` は、共有リポジトリ（``tools/export_shared.py`` が書き出したもの）
  から起動したときの版。依頼側の preflight が自分の版と比べる。元のリポジトリから起動すると ``null``

- ``POST /v1/agent/fix`` （別名 ``/fix``）: プロンプトと対象コードを受け取り、submit か上限まで
  ループを回して結果を返す。形は ``agent.remote`` を参照
- ``GET /v1/agent/auth``: トークンが合っているかだけを返す（preflight 用）
- ``GET /healthz``: 起動確認（トークン不要）

``/fix`` は届いた指示で生成・web 検索・ページ取得を回す。研究室の LAN では誰でも使えるように
トークンなしで待ち受ける（2026-12-19 第一著者）。使う人を限りたくなったら、依頼側と同じ
``SDARAG_AGENT_TOKEN`` を両方に持たせる。持たせたときだけ ``Authorization: Bearer`` を確かめる。

LM Studio は同時に 1 件しか受けられないので、試行は 1 件ずつ順に回す。後から来た試行は
前の試行が終わるまで待ち、待った時間を ``queued_sec`` で返す（依頼側が往復の時間から引く）。

この venv には lmsearch が要る（検索・取得と、FastAPI / uvicorn を連れてくる）:
``pip install -e ../lmsearch``。接続先は ``SDARAG_CHAT_BASE_URL``（同じマシンなら
``http://127.0.0.1:1234/v1``）、検索は ``SEARXNG_URL`` と ``LMSEARCH_*``。
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from agent.code import CodeBuffer
from agent.loop import AgentTimeout, TurnClient, run_agent
from agent.remote import (
    FIX_PATH,
    apply_generation,
    blocked_repos_from_payload,
    limits_from_payload,
    result_to_payload,
)
from agent.tools import ToolBox, WebBackend
from agent.config import AgentConfig, ChatConfig
from agent.chat import ChatClient


#: system・user・code を合わせた字数の上限。窓 60,000 字のコードと全リンクを入れても 1 桁以上の余裕がある
MAX_REQUEST_CHARS = 2_000_000

#: 共有リポジトリへ書き出したときに ``tools/export_shared.py`` が置く。中身はその版の指紋
SHARED_VERSION_FILE = Path(__file__).with_name("SHARED_VERSION")


def shared_version(path: Path = SHARED_VERSION_FILE) -> str | None:
    """共有リポジトリの版。元のリポジトリ（ファイルが無い）なら ``None``。"""
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def run_fix(
    payload: dict[str, Any],
    *,
    base_config: ChatConfig,
    web: WebBackend,
    client_factory: Callable[[ChatConfig], TurnClient] = ChatClient,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """1 試行を回す。入力の誤りは ``ValueError``、上限時間は ``status: timeout`` で返す。"""
    for key in ("system", "user", "code"):
        if not isinstance(payload.get(key), str) or not payload[key]:
            raise ValueError(f"{key!r} must be a non-empty string")
    size = sum(len(payload[key]) for key in ("system", "user", "code"))
    if size > MAX_REQUEST_CHARS:
        raise ValueError(f"request is too large: {size} chars (limit {MAX_REQUEST_CHARS})")
    try:
        limits = limits_from_payload(payload.get("limits") or {})
    except TypeError as exc:
        raise ValueError(f"invalid limits: {exc}") from exc
    config = apply_generation(base_config, payload.get("generation") or {})
    blocked = blocked_repos_from_payload(payload.get("blocked_repos"))

    toolbox = ToolBox(code=CodeBuffer(payload["code"]), web=web, blocked_repos=blocked)
    try:
        result = run_agent(client_factory(config), payload["system"], payload["user"], toolbox, limits, clock=clock)
    except AgentTimeout as exc:
        # 上限時間は失敗ではなく「打ち切り」。依頼側が skip として記録する
        return {"status": "timeout", "error": str(exc)}
    # 受けた除外の数を返す。依頼側はこれで、除外が効いたサーバだったかを確かめる
    return {"status": "ok", **result_to_payload(result), "blocked_repos": len(blocked)}


def create_app(
    base_config: ChatConfig | None = None,
    web: WebBackend | None = None,
    client_factory: Callable[[ChatConfig], TurnClient] = ChatClient,
    token: str = "",
) -> Any:
    try:
        from fastapi import Body, FastAPI, Header
        from fastapi.responses import JSONResponse
    except ImportError as exc:  # pragma: no cover - 環境の問題
        raise RuntimeError("agent-server needs FastAPI in this venv: pip install -e ../lmsearch") from exc

    if web is None:
        from agent.web import LmsearchWeb

        web = LmsearchWeb()
    config = base_config or ChatConfig()
    gate = threading.Lock()
    shared = shared_version()
    app = FastAPI(title="sdarag agent server")

    def authorized(header: str | None) -> bool:
        return not token or hmac.compare_digest((header or "").encode("utf-8"), f"Bearer {token}".encode("utf-8"))

    denied = {"status": "error", "error": "missing or wrong token (set the same SDARAG_AGENT_TOKEN on both machines)"}

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "chat_base_url": config.base_url,
            "busy": gate.locked(),
            "auth": bool(token),
            "shared": shared,
            # Wayback に向ける仕様ページの数（依頼側の preflight が見る）。web が lmsearch でなければ null
            "archive": web.archive_size() if hasattr(web, "archive_size") else None,
        }

    @app.get("/v1/agent/auth")
    def auth(authorization: str | None = Header(default=None)) -> Any:
        if not authorized(authorization):
            return JSONResponse(denied, status_code=401)
        return {"status": "ok", "auth": bool(token)}

    # async にしない。ループは同期で、LmsearchWeb が内部で asyncio.run を呼ぶため
    # イベントループの外（FastAPI のスレッドプール）で動かす必要がある
    def fix(payload: dict[str, Any] = Body(...), authorization: str | None = Header(default=None)) -> Any:
        # 並ぶ前に確かめる。通していない依頼で順番待ちを作らない
        if not authorized(authorization):
            return JSONResponse(denied, status_code=401)
        arrived = time.monotonic()
        with gate:
            queued = time.monotonic() - arrived
            try:
                result = run_fix(payload, base_config=config, web=web, client_factory=client_factory)
            except ValueError as exc:
                return JSONResponse({"status": "error", "error": str(exc)}, status_code=400)
            except Exception as exc:  # noqa: BLE001 - 失敗の理由を依頼側へ返す
                return JSONResponse({"status": "error", "error": f"{type(exc).__name__}: {exc}"}, status_code=500)
        result["queued_sec"] = round(queued, 3)
        return result

    app.post(FIX_PATH)(fix)
    app.post("/fix")(fix)
    return app


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def serve(host: str, port: int, token: str = "") -> None:
    if not token and not is_loopback(host):
        print(f"agent-server: {host}:{port} でトークンなしに待ち受ける（LAN の誰でも /fix を使える）")
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - 環境の問題
        raise RuntimeError("agent-server needs uvicorn in this venv: pip install -e ../lmsearch") from exc
    uvicorn.run(create_app(token=token), host=host, port=port, log_level="info")


def main(argv: list[str] | None = None) -> int:
    """``sdarag agent-server`` と同じ。sdarag の CLI（検索・グラフ）を持たない共有リポジトリから起動する入口。"""
    parser = argparse.ArgumentParser(prog="python -m agent.server", description=__doc__.splitlines()[0])
    parser.add_argument("--host", default=os.environ.get("SDARAG_AGENT_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SDARAG_AGENT_PORT", "8001")))
    args = parser.parse_args(argv)
    serve(args.host, args.port, AgentConfig().token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
