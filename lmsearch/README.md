# lmsearch — LM Studio にリアルタイムWeb検索を足す OpenAI互換ゲートウェイ

LM Studio の前段に立ち、`/v1/chat/completions` を **そのままのインターフェースで**
提供しつつ、裏でウェブ検索・本文取得・根拠選抜を行って回答させる。
クライアント側は `base_url` を差し替えるだけでよく、MCP も WebUI も不要。

```
クライアント ──▶ lmsearch (:8000) ──▶ LM Studio (:1234)
                     ├──▶ SearXNG / Brave / Tavily ──▶ 各サイト本文
                     └──▶ プロンプト内の URL を直接取得 (links モード)
```

---

## 1. 処理の流れ

| 段階 | 内容 |
|---|---|
| ① plan | 最終ユーザー発言を見て「検索が必要か」を判定し、検索クエリを最大3件生成（JSON強制出力） |
| ② search | 複数クエリを並列検索。URL重複とドメイン偏りを排除しつつラウンドロビンでマージ |
| ③ fetch | 上位URLを並列取得。サイズ上限・タイムアウト・SQLiteキャッシュ付き |
| ④ extract | HTML→本文。trafilatura があれば使用、無ければ標準ライブラリでフォールバック |
| ⑤ rank | 900文字前後にチャンク分割し、BM25で関連チャンクを選抜（日本語は文字バイグラム） |
| ⑥ compose | 文字数予算内に詰め、実際に採用した文書だけに出典番号 [1][2] を振る |
| ⑦ answer | 出典必須のシステムプロンプトで生成し、SSEでストリーム返却 |

`links` モードだけは ①② を飛ばし、**プロンプトに書かれた URL** を起点にする。

### 設計上のポイント

- **tool calling に依存しない。** ローカルモデルはツール呼び出しを空振りすることが多い。
  既定の `auto` モードは「JSONだけ出させる1回目の推論」で分岐するため、
  tool calling 非対応のモデルでも動く。tool 方式が好みなら `search: "tool"` で切替可能。
- **スニペットではなく本文を根拠にする。** 検索APIの2〜3行の要約では精度が出ない。
- **BM25で絞る。** 本文を全部入れるとコンテキストが溢れ、速度も精度も落ちる。
- **出典番号は採用済み文書にのみ連番を振る。** 検索結果の元順を使うと、
  本文取得に失敗したページの番号が欠番になりモデルが混乱する。

---

## 2. セットアップ

### 2.1 LM Studio 側

1. モデルをロードして **Developer → Local Server → Start**（既定 `http://localhost:1234`）
2. コンテキスト長を **16k〜32k** に上げる（検索結果を入れるため必須）
3. モデルIDを確認：
   ```bash
   curl -s http://localhost:1234/v1/models | python3 -m json.tool
   ```

### 2.2 検索バックエンド（SearXNG推奨）

```bash
cd searxng && docker compose up -d
# 生成された config/settings.yml に settings-snippet.yml の内容を反映
docker compose restart
curl -s "http://localhost:8080/search?q=test&format=json" | head -c 200   # 動作確認
```

Brave / Tavily を使う場合は `.env` にAPIキーを入れて `LMSEARCH_PROVIDER` を変えるだけ。

### 2.3 ゲートウェイ

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env       # 必要に応じて編集
set -a && source .env && set +a
python3 -m lmsearch.server
```

---

## 3. 使い方

```bash
# curl
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"zai-org/glm-4.7-flash",
       "messages":[{"role":"user","content":"LM Studioの最新バージョンの新機能は？"}]}'
```

```python
# openai-python — base_url を差し替えるだけ
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="dummy")

r = client.chat.completions.create(
    model="zai-org/glm-4.7-flash",
    messages=[{"role": "user", "content": "Mac Studio M3 Ultra の最大メモリは？"}],
    extra_body={"search": "always"},      # auto / always / off / tool / links
)
print(r.choices[0].message.content)
```

リクエスト単位のモード指定は body の `"search"` かヘッダ `X-LMSearch-Mode` で行う。
`tools` を含むリクエストはクライアント側のツール利用を邪魔しないよう自動的に `off` になる。

### 3.1 `links` モード — プロンプトのリンクだけを根拠にする

検索エンジンを介さず、**user メッセージに書かれた URL** を直接取得する。
検索バックエンドの不調やレート制限に影響されないので、同じプロンプトなら
毎回同じページを読む。評価用のベースラインに向く。

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-LMSearch-Mode: links' -H 'X-LMSearch-Inject: prepend' \
  -d '{"model":"openai/gpt-oss-120b","stream":true,
       "messages":[{"role":"user","content":"## Link\nhttps://example.com/api/\n\n## Code\n```js\n...\n```"}]}'
```

| 挙動 | 内容 |
|---|---|
| URL の拾い方 | user メッセージの地の文から抽出。**コードフェンス内の URL は無視する**（誤用コードに埋まった API エンドポイントを仕様ページと取り違えないため） |
| 展開 | `LMSEARCH_LINK_DEPTH=1` なら、取得したページの同一ドメインリンクを1段だけ辿る。外部ドメインには出ない |
| 候補の絞り込み | 本文を取る前に URL のパスとアンカーテキストで BM25。仕様サイトは100ページを超えることがあり、全部取ると1リクエストが数分かかる |
| 優先順位 | seed と同じパス配下のリンクを優先する。目次ページは API リファレンスと法務/ナビへのリンクを同じだけ持っているため |
| 重複排除 | パスが同じ候補は1件に潰す（`?hl=ja` のような言語違いで枠を食わないように） |
| 指定 URL の扱い | ランキングで展開先に負けても、必ず根拠に1チャンク残す |
| ランキングの手がかり | 検索クエリが無いので、コード外の地の文 + コード内の文字列リテラル・バージョン語を使う。コード全文をクエリにすると BM25 が平坦化する |

### 3.2 検索結果の差し込み方 — `augment` と `prepend`

body の `"inject"` かヘッダ `X-LMSearch-Inject` で切り替える（既定は `LMSEARCH_INJECT_STYLE`）。

- **`augment`**（既定）— 日本語・出典必須のシステムプロンプトを被せ、
  user を「上の検索結果を根拠に…」というテンプレートで置き換える。対話用途向け。
- **`prepend`** — クライアントの system / user を**そのまま残し**、
  `<search_results>` ブロックを user の先頭に差し込むだけ。

出力形式が決まっているタスク（コード修正など）で `augment` を使うと、
求めた成果物ではなく日本語の解説文が返ってくる。その場合は `prepend` を使う。

### 3.3 本当に取得できたかを確かめる

`LMSEARCH_STREAM_STATUS=true` かつ `stream: true` のとき、進捗が本文に混ざる。

```
> リンク取得中: https://dev.fitbit.com/build/reference/web-api/nutrition-timeseries/
> 4件の情報源を参照        ← 0 件なら「有効な検索結果なし。内部知識で回答」になる
```

`stream: false` だとこの行は落ちるので、**取得できたかどうかがログに残らない**。
検証は必ず `stream: true` で行うこと。`LMSEARCH_APPEND_SOURCES=true` なら
応答末尾に実際に採用した URL 一覧も付く。

付属の対話クライアント：

```bash
python3 cli.py --model zai-org/glm-4.7-flash --mode auto
```

---

## 4. チューニング

| 症状 | 対処 |
|---|---|
| 検索すべき質問で検索されない | `LMSEARCH_MODE=always`、またはプランナーに別モデルを指定 |
| 雑談でも毎回検索される | `auto` に戻す。プランナーのプロンプト（`orchestrator.py`）に例を追加 |
| 回答が遅い | `LMSEARCH_MAX_PAGES=4`、`LMSEARCH_MAX_QUERIES=2`、プランナーに小型モデル |
| コンテキスト溢れ | `LMSEARCH_CONTEXT_CHARS`（既定 0 = 無制限）に上限を入れるか `LMSEARCH_TOP_CHUNKS` を下げる（LM Studio 側の設定と揃える） |
| 出典を書かない | `top_chunks` を減らして根拠を絞る。モデルを GLM-4.7-Flash 等に変更 |
| 本文が取れない | `pip install trafilatura`。JS必須サイトは諦めてスニペット代替になる |
| `links` で関係ないページを拾う | `LMSEARCH_LINK_DEPTH=0` で指定URLだけに絞る |
| `links` で肝心のページに届かない | 目次ではなく該当ページの URL を直接渡す。`LMSEARCH_LINK_MAX_PAGES` を増やす |
| 指定した形式で返ってこない | `inject=prepend` にする（`augment` は既定ペルソナで上書きする） |

プランナー用に軽量モデル（qwen3-coder-30b）、回答用に高品質モデル（gpt-oss-120b）を
別々に割り当てると体感速度が上がるが、LM Studio 側で2モデル同時ロードが必要になる。

---

## 5. テスト

ネットワークもLM Studioも無しで全体が動くことを確認できる。

```bash
python3 tests/e2e.py                          # 通し(偽LM Studio + 偽サイト)
python3 -m pytest tests/test_links.py         # links モードの部品の単体テスト
```

`e2e.py` は偽のLM Studio（planner用JSONと回答を返す）と偽サイトを立て、
検索→取得→抽出→ランキング→注入→引用までを通しで検証する。
`links` モードについては、コードフェンス内 URL の除外・同一ドメイン1段の展開・
外部ドメインに出ないこと・注入スタイルの違いもここで見ている。
