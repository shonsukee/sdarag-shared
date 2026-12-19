"""OpenAI 互換ゲートウェイ。

クライアントは base_url を http://127.0.0.1:8000/v1 に向けるだけでよい。
リクエスト単位で検索モードを切り替えたい場合:
  - body に  "search": "auto" | "always" | "off" | "tool" | "links"
  - もしくはヘッダ  X-LMSearch-Mode: always

検索結果の差し込み方も同様に切り替えられる:
  - body に  "inject": "augment" | "prepend"
  - もしくはヘッダ  X-LMSearch-Inject: prepend
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .config import settings
from .fetch import load_archive
from .orchestrator import Orchestrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("lmsearch.server")

VALID_MODES = {"auto", "always", "off", "tool", "links"}
VALID_INJECTS = {"augment", "prepend"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.orch = Orchestrator(settings)
    log.info("upstream=%s provider=%s mode=%s",
             settings.lm_base_url, settings.provider, settings.default_mode)
    yield
    await app.state.orch.aclose()


app = FastAPI(title="lmsearch gateway", lifespan=lifespan)


def _chunk(cid: str, model: str, delta: dict, finish: str | None = None,
           usage: dict | None = None) -> str:
    obj = {
        "id": cid, "object": "chat.completion.chunk",
        "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage:
        obj["usage"] = usage
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _sources_text(sources) -> str:
    if not sources:
        return ""
    return "\n\n---\n**参照した情報源**\n" + "\n".join(s.label() for s in sources)


@app.get("/healthz")
async def healthz():
    # archive: Wayback に向ける仕様ページの数。0 なら dev.fitbit.com を元のまま取る（lab-pc の preflight が見る）
    # timing: 非ストリームの応答に回答生成だけの時間（lmsearch.answer_sec）を載せる版か（同じく preflight が見る）
    return {"status": "ok", "provider": settings.provider, "mode": settings.default_mode,
            "archive": len(load_archive(settings.archive_map)), "timing": "answer_sec"}


@app.get("/v1/models")
async def models(request: Request):
    """上流 LM Studio のモデル一覧をそのまま返す。"""
    try:
        r = await request.app.state.orch.lm.get("/models")
        return JSONResponse(r.json(), status_code=r.status_code)
    except Exception as e:
        return JSONResponse({"error": {"message": str(e)}}, status_code=502)


#: 回答生成へそのまま渡すクライアント指定。プランナーには渡さない。
SAMPLING_KEYS = (
    "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
    "repetition_penalty", "max_tokens", "seed", "stop", "chat_template_kwargs", "reasoning_effort",
)


def sampling_from(body: dict[str, Any]) -> dict[str, Any]:
    return {k: body[k] for k in SAMPLING_KEYS if body.get(k) is not None}


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    x_lmsearch_mode: str | None = Header(default=None),
    x_lmsearch_inject: str | None = Header(default=None),
):
    body: dict[str, Any] = await request.json()
    messages = body.get("messages") or []
    model = body.get("model") or settings.answer_model or "local-model"
    stream = bool(body.get("stream"))
    sampling = sampling_from(body)

    mode = (body.get("search") or x_lmsearch_mode or settings.default_mode or "auto").lower()
    if mode not in VALID_MODES:
        mode = "auto"
    # クライアント自身がツールを使う場合は邪魔しない
    if body.get("tools") and mode != "tool":
        mode = "off"

    inject = (body.get("inject") or x_lmsearch_inject or settings.inject_style or "augment").lower()
    if inject not in VALID_INJECTS:
        inject = "augment"

    orch: Orchestrator = request.app.state.orch
    cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"

    # ------------------------------------------------------------------ 非ストリーム
    if not stream:
        text, sources = [], []
        # 上流が返さなければ従来どおり 0 / stop（usage を返さない上流もある）
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        finish = "stop"
        timing: dict[str, Any] = {}
        try:
            async for kind, payload in orch.run(messages, model, mode, inject, sampling=sampling):
                if kind == "delta":
                    text.append(payload)
                elif kind == "usage":
                    usage = payload
                elif kind == "finish":
                    finish = payload
                elif kind == "timing":
                    timing = payload
                elif kind == "sources":
                    sources = payload
        except httpx.HTTPError as e:
            return JSONResponse({"error": {"message": f"upstream error: {e}"}}, status_code=502)

        content = "".join(text)
        if settings.append_sources:
            content += _sources_text(sources)
        return {
            "id": cid, "object": "chat.completion", "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": content}}],
            "usage": usage,
            # 回答の生成だけにかかった秒数。ページの取得・選抜は入れない（bl_web はこれを生成時間にする）
            "lmsearch": timing,
        }

    # ------------------------------------------------------------------ ストリーム
    async def gen():
        yield _chunk(cid, model, {"role": "assistant", "content": ""})
        sources, usage, finish = [], None, "stop"
        try:
            async for kind, payload in orch.run(messages, model, mode, inject, sampling=sampling):
                if kind == "delta":
                    yield _chunk(cid, model, {"content": payload})
                elif kind == "usage":
                    usage = payload
                elif kind == "finish":
                    finish = payload
                elif kind == "sources":
                    sources = payload
                elif kind == "status" and settings.stream_status:
                    yield _chunk(cid, model, {"content": f"> {payload}\n\n"})
            if settings.append_sources and sources:
                yield _chunk(cid, model, {"content": _sources_text(sources)})
        except Exception as e:  # ストリーム開始後は SSE 内でエラーを伝えるしかない
            log.exception("stream error")
            yield _chunk(cid, model, {"content": f"\n\n[gateway error] {e}"})
        yield _chunk(cid, model, {}, finish=finish, usage=usage)
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def main():
    import uvicorn
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
