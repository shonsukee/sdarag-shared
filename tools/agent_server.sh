#!/usr/bin/env bash
# bl_agent のループを回す agent-server を起動する。生成モデル（LM Studio）と同じマシンで、リポジトリの直下から。
#
#   tools/agent_server.sh          # 0.0.0.0:8001。研究室の LAN の誰でも使える（.env に SDARAG_AGENT_TOKEN を書いたときだけ確かめる）
#
# このリポジトリでも、Mac Studio が使う共有リポジトリ（tools/export_shared.py が書き出したもの）でも
# 同じに動く。共有リポジトリでは agent/（パッケージ agent）、このリポジトリでは sdarag/（sdarag.agent）を使う。
# run_qwen.sh の agent_server 段はこれを呼ぶ。止めるまで戻らない。
#
# 生成条件（モデル・サンプリング）は依頼に載って届くので、ここで渡すのは接続先と検索の設定だけ。
# .env の SDARAG_CHAT_BASE_URL は、このマシンの LM Studio（http://127.0.0.1:1234/v1）にしておく。
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -f agent/pyproject.toml ]; then APP=agent MODULE=agent.server   # 共有リポジトリ
else APP=sdarag MODULE=sdarag.agent.server; fi

# 呼び出し側の環境変数を .env より優先する（run_qwen.sh と同じ）。.env を読む前に決めておく
PY=${PY:-$APP/.venv/bin/python}
SEARXNG_URL=${SEARXNG_URL:-http://127.0.0.1:8080}
LMSEARCH_LANG=${LMSEARCH_LANG:-en}
LMSEARCH_CACHE_TTL=${LMSEARCH_CACHE_TTL:-2592000}
HOST=${SDARAG_AGENT_HOST:-0.0.0.0}
PORT=${SDARAG_AGENT_PORT:-8001}

"$PY" -c 'import lmsearch.fetch, lmsearch.search, fastapi, uvicorn' 2>/dev/null \
  || { echo "$APP の venv に lmsearch が無い（cd $APP && .venv/bin/pip install -e ../lmsearch）"; exit 1; }
[ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' "$SEARXNG_URL/search?q=fitbit&format=json")" = 200 ] \
  || { echo "SearXNG が JSON で応答しない: $SEARXNG_URL（settings.yml の formats に json）"; exit 1; }
[ -f "$APP/.env" ] || { echo "$APP/.env が無い（SDARAG_CHAT_BASE_URL と SDARAG_AGENT_TOKEN を書く）"; exit 1; }

PY=$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")
cd "$APP"
set -a && . ./.env && set +a
exec env SEARXNG_URL="$SEARXNG_URL" LMSEARCH_LANG="$LMSEARCH_LANG" LMSEARCH_CACHE_TTL="$LMSEARCH_CACHE_TTL" \
  "$PY" -m "$MODULE" --host "$HOST" --port "$PORT"
