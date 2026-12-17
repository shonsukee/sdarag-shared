# sdarag-shared

REST API 誤用修正の比較実験で、**生成モデルのマシン（Mac Studio）が動かす部分だけ**を置いたリポジトリです。
実験の本体は非公開のリポジトリにあり、そこから `tools/export_shared.py` で書き出しています。

- **ここで直接直さないでください。** 次の書き出しで上書きされます
- 中身は 3 つです
  - `sdarag/`: agent-server（ベースライン bl_agent のループとツール）と、それが使う生成クライアント・設定
  - `lmsearch/`: OpenAI 互換のゲートウェイ（ベースライン bl_web のページ取得）と、agent-server が使う検索・取得
  - `lmsearch/searxng/`: 検索に使う SearXNG の設定
- どの版を書き出したかは `sdarag/src/sdarag/agent/SHARED_VERSION` にあります。agent-server が `/healthz` で返し、
  依頼側の preflight が自分の版と比べます（食い違えば止まる）

## 初回

```bash
git clone https://github.com/shonsukee/sdarag-shared.git
cd sdarag-shared

# venv（agent-server と lmsearch のゲートウェイはこの 1 つで動く）。Python 3.11 以上
cd sdarag && python3 -m venv .venv && .venv/bin/pip install -e ".[tokens]" -e ../lmsearch && cd ..

# 設定。.env はコミットしない（.gitignore 済み）
cp sdarag/.env.example sdarag/.env          # SDARAG_AGENT_TOKEN などを書く
cp lmsearch/.env.example lmsearch/.env      # LMSEARCH_HOST=0.0.0.0 にする

# SearXNG（初回だけ、生成された config/settings.yml に settings-snippet.yml の内容を写して再起動する）
cd lmsearch/searxng && docker compose up -d && cd ../..
```

## 起動

```bash
tools/agent_server.sh                                   # :8001。止めるまで戻らない

cd lmsearch && set -a && . ./.env && set +a && ../sdarag/.venv/bin/python -m lmsearch.server   # :8000
```

## 更新

```bash
git pull
```

`pyproject.toml` が変わったときは `pip install` をやり直します。そのあと agent-server とゲートウェイを起動し直します。
