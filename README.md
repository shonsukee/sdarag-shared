# sdarag-shared

REST API 誤用修正の比較実験で、**生成モデルのマシン（Mac Studio）が動かす部分だけ**を置いたリポジトリです。
実験の本体は非公開のリポジトリにあり、そこから `tools/export_shared.py` で書き出しています。

- **ここで直接直さないでください。** 次の書き出しで上書きされます
- 使うのはベースラインの bl_agent と bl_web だけです。提案手法（sdarag）と DsLs は、依頼側で検索とプロンプトの
  組み立てを済ませ、このマシンの LM Studio に直接送ります（ここのコードは使いません）
- 中身は 3 つです
  - `agent/`: agent-server（bl_agent のループとツール）と、それが使う生成クライアント・設定
  - `lmsearch/`: OpenAI 互換のゲートウェイ（bl_web のページ取得）と、agent-server が使う検索・取得
  - `lmsearch/searxng/`: 検索に使う SearXNG の設定
- どの版を書き出したかは `agent/agent/SHARED_VERSION` にあります。agent-server が `/healthz` で返し、
  依頼側の preflight が自分の版と比べます（食い違えば止まる）

```
sdarag-shared/
├── agent/                 # bl_agent
│   ├── agent/             #   server.py（依頼を受ける）、loop.py（ツール呼び出しのループ）、tools.py、web.py、
│   │                      #   chat.py（LM Studio の呼び出し）、tokens.py、config.py、models.py、errors.py
│   ├── pyproject.toml
│   └── .env.example
├── lmsearch/              # bl_web のゲートウェイ（server.py）と検索・取得、SearXNG の設定
└── tools/agent_server.sh  # agent-server の起動
```

## 初回

```bash
git clone https://github.com/shonsukee/sdarag-shared.git
cd sdarag-shared

# venv（agent-server と lmsearch のゲートウェイはこの 1 つで動く）。Python 3.11 以上
cd agent && python3 -m venv .venv && .venv/bin/pip install -e ".[tokens]" -e ../lmsearch && cd ..

# 設定。.env はコミットしない（.gitignore 済み）
cp agent/.env.example agent/.env            # SDARAG_CHAT_BASE_URL を書く。SDARAG_TOKENIZER と SDARAG_AGENT_TOKEN は空でよい
cp lmsearch/.env.example lmsearch/.env      # LMSEARCH_HOST=0.0.0.0、LMSEARCH_CACHE_TTL=2592000 にする

# SearXNG。初回だけ config/settings.yml を雛形から作る（無いと format=json が 403 になる）
cd lmsearch/searxng && mkdir -p config
[ -f config/settings.yml ] || sed "s/CHANGE_ME/$(openssl rand -hex 32)/" settings-snippet.yml > config/settings.yml
docker compose up -d && cd ../..
curl -s -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:8080/search?q=fitbit&format=json"   # 200
```

## 起動

```bash
tools/agent_server.sh                                   # :8001。止めるまで戻らない

cd lmsearch && set -a && . ./.env && set +a && ../agent/.venv/bin/python -m lmsearch.server   # :8000
```

## 本番の前に

Fitbit の旧仕様ページ（dev.fitbit.com）は Google Health のトップへ転送されるので、bl_web・bl_agent は
`lmsearch/spec_archive.json` に載せた Wayback Machine の固定スナップショットから取ります。Wayback は遅く、
すぐ 429 を返すので、一覧のページを先にキャッシュへ入れておきます（121 件で数分〜数十分。止まっても
同じコマンドで続きから入る）。

```bash
cd lmsearch && set -a && . ./.env && set +a && ../agent/.venv/bin/python -m lmsearch.fetch warm
```

最後に「121/121 件をキャッシュに入れた」と出れば OK です。キャッシュ（`~/.cache/lmsearch/pages.sqlite`）は
agent-server とゲートウェイが共有します。`LMSEARCH_CACHE_TTL` が短いと、本番の途中で Wayback から取り直します。

## 更新

```bash
git pull
```

`pyproject.toml` が変わったときは `pip install` をやり直します。そのあと agent-server とゲートウェイを起動し直します。
