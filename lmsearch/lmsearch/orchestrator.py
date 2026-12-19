"""検索付き応答のパイプライン本体。

  ① plan     : 検索が必要か判定し、検索クエリを生成
  ② search   : 複数クエリを並列検索してマージ
  ③ fetch    : 上位URLの本文を並列取得
  ④ extract  : HTML → 本文
  ⑤ rank     : チャンク化して BM25 で選抜
  ⑥ compose  : コンテキスト予算内に詰めてプロンプトへ注入
  ⑦ answer   : 出典付きで生成(ストリーミング)
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any, AsyncIterator

import httpx

from .config import Settings
from .extract import extract
from .fetch import Fetcher
from .links import (dedupe_by_path, extract_urls, focus_terms, link_text,
                    same_domain_links, split_by_prefix)
from .rank import Chunk, rank_chunks, rerank_with_embeddings, split_chunks
from .search import SearchResult, multi_search

log = logging.getLogger("lmsearch.orch")

PLANNER_PROMPT = """あなたは検索プランナーです。会話の最後のユーザー発言に答えるために\
ウェブ検索が必要かを判定し、必要なら検索クエリを作ります。

検索が必要な例: 最新の出来事、価格、リリース/バージョン情報、統計、人物や製品の現況、
        「今」「最近」「最新」を含む質問、事実関係の確認が要るもの。
検索が不要な例: 挨拶、雑談、翻訳、要約、文章校正、一般的なプログラミングの書き方、
        すでに会話の中に答えがある場合。

クエリ作成の指針:
- 検索エンジンに直接入れる短い語句にする(疑問文にしない)
- 観点が複数あるときだけ最大{max_q}件に分割する。1件で足りるなら1件でよい
- 固有名詞は原語表記も併記してよい

出力は次の JSON のみ。前置き・説明・コードフェンスは一切書かないこと。
{{"need_search": true/false, "queries": ["..."]}}"""

ANSWER_SYSTEM = """あなたは日本語で回答するアシスタントです。今日の日付は {today} です。

回答ルール:
- 与えられた<search_results>の内容を根拠にして回答すること
- 事実を述べた文には [1] [2] のように出典番号を付けること
- 検索結果に書かれていないことは推測せず「検索結果からは確認できません」と明記すること
- 検索結果同士が矛盾する場合は、両論を示し日付の新しい方を優先すること
- 出典番号は必ず与えられた範囲内の番号を使うこと"""

AUGMENT_TEMPLATE = """<search_results>
{context}
</search_results>

上の検索結果を根拠に、出典番号 [n] を付けて次の質問に答えてください。

質問: {question}"""

PREPEND_TEMPLATE = """<search_results>
{context}
</search_results>

{original}"""

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "ウェブを検索し、関連ページの本文抜粋を返す。最新情報や事実確認が必要なときに使う。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "検索エンジンに入力する短い語句"}
            },
            "required": ["query"],
        },
    },
}


@dataclass
class Source:
    n: int
    title: str
    url: str

    def label(self) -> str:
        return f"[{self.n}] {self.title or self.url}\n    {self.url}"


def pack_context(top: list[Chunk], docs: list[SearchResult], budget: int) -> tuple[str, list[Source]]:
    """⑥ 順位順のチャンクを予算内に詰める。``budget`` が 0 以下なら詰めない（無制限）。

    引用番号は実際に採用した文書だけに振る。入らなかった文書に番号を振ると、
    モデルに見えない出典が一覧に残る。
    """
    used: dict[int, Source] = {}
    blocks: list[str] = []
    remaining = budget
    for c in top:
        d = docs[c.doc_id]
        src = used.get(c.doc_id) or Source(len(used) + 1, d.title, d.url)
        block = f"[{src.n}] {src.title}\nURL: {src.url}\n{c.text}\n"
        if budget > 0 and len(block) > remaining:
            continue
        used[c.doc_id] = src
        blocks.append(block)
        remaining -= len(block)

    # 出典番号順に並べ直す(モデルが番号を追いやすい)
    blocks.sort(key=lambda b: int(b[1:b.index("]")]))
    return "\n---\n".join(blocks), sorted(used.values(), key=lambda s: s.n)


@dataclass
class Gathered:
    context: str = ""
    sources: list[Source] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _extract_json(text: str) -> dict[str, Any] | None:
    text = _strip_think(text)
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    depth, start = 0, -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    start = -1
    return None


#: 回答の生成時間を測る時計。テストで差し替える。
_clock = time.monotonic


def _queue_wait_sec(header: str | None) -> float:
    """lmqueue の ``X-Queue-Wait-Ms``（並んだミリ秒）を秒に。無い・読めないなら 0。"""
    try:
        return max(0.0, float(header or 0) / 1000.0)
    except ValueError:
        return 0.0


def _last_user(messages: list[dict]) -> tuple[int, str]:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            c = messages[i].get("content")
            if isinstance(c, list):  # マルチモーダル形式
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
            return i, (c or "")
    return -1, ""


class Orchestrator:
    def __init__(self, s: Settings):
        self.s = s
        self.fetcher = Fetcher(s)
        self.lm = httpx.AsyncClient(
            base_url=s.lm_base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {s.lm_api_key}"},
            timeout=httpx.Timeout(s.lm_timeout, connect=10.0),
        )

    async def aclose(self):
        await self.lm.aclose()

    # -- 上流 LM Studio 呼び出し -------------------------------------------
    async def _complete(self, messages, model, temperature=0.2, tools=None, max_tokens=None):
        body: dict[str, Any] = {"model": model, "messages": messages,
                                "temperature": temperature, "stream": False}
        if tools:
            body["tools"] = tools
        if max_tokens:
            body["max_tokens"] = max_tokens
        r = await self.lm.post("/chat/completions", json=body)
        if r.is_error:
            # raise_for_status は応答本文を捨てる。LM Studio は拒否理由（文脈長超過・モデル名違いなど）を本文に書くので残す
            log.warning("upstream %s: %s", r.status_code, r.text[:1000])
        r.raise_for_status()
        return r.json()["choices"][0]["message"]

    async def _stream(self, messages, model, temperature=0.4,
                      sampling: dict[str, Any] | None = None) -> AsyncIterator[str | dict]:
        """本文の断片（str）を順に yield し、最後に上流の usage / finish_reason / answer_sec（dict）を yield する。

        usage と finish_reason は bl_web のトークン数と打ち切りの記録に使う。上流が返さなければ dict に入れない。
        answer_sec は回答の生成を上流に頼んでから読み終えるまで。ページの取得や選抜は入れない
        （比べる時間は LLM の生成だけ。手法の時間は比べない、2026-12-19 第一著者）。
        前段の待ち行列（lmqueue）が ``X-Queue-Wait-Ms`` を返したら、並んだ時間は引く。
        """
        body = {"model": model, "messages": messages,
                "temperature": temperature, "stream": True,
                # 最終チャンクに usage を載せてもらう。非対応の上流は無視するだけ
                "stream_options": {"include_usage": True}}
        # クライアントが指定したサンプリングを優先する。比較実験では手法間で
        # 生成条件を揃える必要があり、ここで 0.4 に固定すると揃わない。
        if sampling:
            body.update(sampling)
        meta: dict[str, Any] = {}
        started = _clock()
        async with self.lm.stream("POST", "/chat/completions", json=body) as resp:
            resp.raise_for_status()
            queued = _queue_wait_sec(resp.headers.get("x-queue-wait-ms"))
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    meta["usage"] = obj["usage"]
                for ch in obj.get("choices", []):
                    if ch.get("finish_reason"):
                        meta["finish_reason"] = ch["finish_reason"]
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        yield piece
        meta["answer_sec"] = max(0.0, _clock() - started - queued)
        yield meta

    async def _answer(self, messages, model, sampling: dict[str, Any] | None) -> AsyncIterator[tuple[str, Any]]:
        async for piece in self._stream(messages, model, sampling=sampling):
            if isinstance(piece, str):
                yield ("delta", piece)
                continue
            if "usage" in piece:
                yield ("usage", piece["usage"])
            if "finish_reason" in piece:
                yield ("finish", piece["finish_reason"])
            if "answer_sec" in piece:
                yield ("timing", {"answer_sec": piece["answer_sec"]})

    # -- ① プランナー -------------------------------------------------------
    async def plan(self, messages: list[dict], model: str) -> tuple[bool, list[str]]:
        _, question = _last_user(messages)
        if not question.strip():
            return False, []
        # 直近の文脈だけ渡す(長い履歴はプランナーには不要)
        history = [m for m in messages if m.get("role") in ("user", "assistant")][-4:]
        convo = "\n".join(
            f"{m['role']}: {str(m.get('content'))[:500]}" for m in history
        )
        msgs = [
            {"role": "system", "content": PLANNER_PROMPT.format(max_q=self.s.max_queries)},
            {"role": "user", "content": f"会話:\n{convo}\n\nJSONのみ出力:"},
        ]
        try:
            msg = await self._complete(msgs, model, temperature=0.0, max_tokens=300)
            obj = _extract_json(msg.get("content") or "")
        except Exception as e:
            log.warning("planner 失敗 (検索ありで続行): %s", e)
            return True, [question[:200]]

        if not obj:
            return True, [question[:200]]
        need = bool(obj.get("need_search"))
        queries = [str(q) for q in (obj.get("queries") or []) if str(q).strip()]
        if need and not queries:
            queries = [question[:200]]
        return need, queries[: self.s.max_queries]

    # -- ②〜⑥ 収集 ---------------------------------------------------------
    async def gather(self, queries: list[str], focus: str) -> Gathered:
        results: list[SearchResult] = await multi_search(queries, self.s)
        if not results:
            return Gathered(queries=queries)
        g = await self._compose(results[: self.s.max_pages],
                                " ".join(queries + [focus]), focus)
        g.queries = queries
        return g

    async def gather_links(self, urls: list[str], focus: str) -> Gathered:
        """検索を挟まず、渡された URL(と任意で同一ドメイン1段)だけを根拠にする。

        検索エンジンを経由しないので、SearXNG の不調やレート制限とは無関係に
        毎回同じページを見る。ベースラインの再現性がこれで担保できる。
        """
        seeds = urls[: self.s.link_max_pages]
        if not seeds:
            return Gathered()

        targets = [SearchResult("", u) for u in seeds]
        room = self.s.link_max_pages - len(targets)
        if self.s.link_depth >= 1 and room > 0:
            pool = await self._discover(seeds, focus, room)
            targets += [SearchResult("", u) for u in pool]
        # 指定された URL は展開先にランキングで負けても根拠に残す。消えると
        # 「そのリンクを渡した」という条件自体が成立しなくなる。
        return await self._compose(targets, focus, focus, pinned=len(seeds))

    async def _discover(self, seeds: list[str], focus: str, room: int) -> list[str]:
        """seed ページから同一ドメインのリンクを集め、上位 ``room`` 件を選ぶ。

        本文を取る前に URL のパスとアンカーテキストで絞る。仕様サイトは
        100 ページ超になることがあり、全部取ると1リクエストが数分かかる。
        """
        pages = await self.fetcher.fetch_many(seeds)
        seen = {u.split("#")[0] for u in seeds}
        near: list[tuple[str, str]] = []
        far: list[tuple[str, str]] = []
        for url, page in zip(seeds, pages):
            if not page.ok:
                continue
            fresh = [(l, a) for l, a in same_domain_links(page.html, url) if l not in seen]
            seen.update(l for l, _ in fresh)
            n, f = split_by_prefix(url, fresh)
            near += n
            far += f

        near, far = dedupe_by_path(near), dedupe_by_path(far)
        picked = self._rank_links(focus, near, room)
        if len(picked) < room:  # 同じパス配下だけで埋まらなければ残りで補う
            picked += self._rank_links(focus, far, room - len(picked))
        return picked

    def _rank_links(self, focus: str, cands: list[tuple[str, str]], k: int) -> list[str]:
        if not cands or k <= 0:
            return []
        ranked = rank_chunks(focus,
                             [Chunk(i, link_text(u, a)) for i, (u, a) in enumerate(cands)], k)
        return [cands[c.doc_id][0] for c in ranked]

    async def _compose(self, targets: list[SearchResult], query_text: str,
                       focus: str, pinned: int = 0) -> Gathered:
        """取得 → 抽出 → チャンク化 → 選抜 → 予算内に詰める。

        ``pinned`` 件目までの target は、ランキングで上位に入らなくても
        最良チャンクを1つ必ず残す。
        """
        if not targets:
            return Gathered()
        pages = await self.fetcher.fetch_many([r.url for r in targets])

        chunks: list[Chunk] = []
        docs: list[SearchResult] = []
        pinned_docs: list[int] = []
        for i, (r, p) in enumerate(zip(targets, pages)):
            if p.ok:
                title, body = extract(p.html, r.url)
            else:
                title, body = "", ""
            if len(body) < 200:
                body = r.snippet  # 取得失敗時はスニペットで代替
                if not body:
                    continue
            doc_id = len(docs)
            if i < pinned:
                pinned_docs.append(doc_id)
            docs.append(SearchResult(title or r.title, r.url, r.snippet, r.engine))
            for c in split_chunks(body, self.s.chunk_chars, self.s.chunk_overlap):
                chunks.append(Chunk(doc_id, c))

        if not chunks:
            return Gathered()

        top = rank_chunks(query_text, chunks, self.s.top_chunks)
        present = {c.doc_id for c in top}
        for doc_id in pinned_docs:
            if doc_id in present:
                continue
            best = rank_chunks(query_text, [c for c in chunks if c.doc_id == doc_id], 1)
            top = best + top
        if self.s.embed_model:
            top = await rerank_with_embeddings(focus, top, self.lm, self.s.embed_model)

        context, sources = pack_context(top, docs, self.s.context_chars)
        return Gathered(context, sources)

    # -- ⑦ 実行 ------------------------------------------------------------
    async def run(self, messages: list[dict], model: str, mode: str,
                  inject: str | None = None,
                  sampling: dict[str, Any] | None = None) -> AsyncIterator[tuple[str, Any]]:
        """('status'|'delta'|'usage'|'finish'|'timing'|'sources', payload) を順に yield する。"""
        answer_model = self.s.resolve_answer_model(model)
        planner_model = self.s.resolve_planner_model(model)
        idx, question = _last_user(messages)

        if mode == "off" or idx < 0:
            async for ev in self._answer(messages, answer_model, sampling):
                yield ev
            return

        if mode == "tool":
            async for ev in self._run_tool_mode(messages, answer_model):
                yield ev
            return

        if mode == "links":
            urls = extract_urls(question)
            if not urls:
                yield ("status", "プロンプトにリンクが無い。内部知識で回答")
                async for ev in self._answer(messages, answer_model, sampling):
                    yield ev
                return
            yield ("status", f"リンク取得中: {', '.join(urls)}")
            g = await self.gather_links(urls, focus_terms(question))
        else:
            need, queries = (True, [question[:200]]) if mode == "always" \
                else await self.plan(messages, planner_model)
            if not need:
                yield ("status", "検索不要と判定")
                async for ev in self._answer(messages, answer_model, sampling):
                    yield ev
                return
            yield ("status", f"検索中: {', '.join(queries)}")
            g = await self.gather(queries, question)

        if not g.context:
            yield ("status", "有効な検索結果なし。内部知識で回答")
            async for ev in self._answer(messages, answer_model, sampling):
                yield ev
            return

        yield ("status", f"{len(g.sources)}件の情報源を参照")
        aug = self._inject(messages, idx, question, g.context, inject)
        async for ev in self._answer(aug, answer_model, sampling):
            yield ev
        yield ("sources", g.sources)

    def _inject(self, messages: list[dict], idx: int, question: str,
                context: str, style: str | None = None) -> list[dict]:
        """収集した根拠をメッセージ列に差し込む。

        ``prepend`` はクライアントの system / user をそのまま残す。コード修正の
        ような「出力形式が決まっているタスク」に ``augment`` の日本語・出典付き
        ペルソナを被せると、修正後のコードではなく解説文が返ってきてしまう。
        """
        aug = list(messages)
        if (style or self.s.inject_style) == "prepend":
            aug[idx] = {"role": "user",
                        "content": PREPEND_TEMPLATE.format(context=context, original=question)}
            return aug

        aug[idx] = {"role": "user",
                    "content": AUGMENT_TEMPLATE.format(context=context, question=question)}
        system = ANSWER_SYSTEM.format(today=date.today().isoformat())
        if aug and aug[0].get("role") == "system":
            aug[0] = {"role": "system",
                      "content": system + "\n\n# 追加指示\n" + str(aug[0].get("content", ""))}
        else:
            aug.insert(0, {"role": "system", "content": system})
        return aug

    # -- tool モード(モデル自身にツールを呼ばせる) --------------------------
    async def _run_tool_mode(self, messages, model) -> AsyncIterator[tuple[str, Any]]:
        convo = list(messages)
        all_sources: list[Source] = []
        for _ in range(self.s.max_tool_loops):
            msg = await self._complete(convo, model, temperature=0.2, tools=[SEARCH_TOOL])
            calls = msg.get("tool_calls") or []
            convo.append({k: v for k, v in msg.items() if v is not None})
            if not calls:
                yield ("delta", msg.get("content") or "")
                if all_sources:
                    yield ("sources", all_sources)
                return
            for tc in calls:
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                q = str(args.get("query", "")).strip()
                yield ("status", f"検索中: {q}")
                g = await self.gather([q], q) if q else Gathered()
                for s in g.sources:
                    if s.url not in {x.url for x in all_sources}:
                        all_sources.append(Source(len(all_sources) + 1, s.title, s.url))
                convo.append({
                    "role": "tool",
                    "tool_call_id": tc.get("id", ""),
                    "name": "web_search",
                    "content": (g.context[: self.s.context_chars] if self.s.context_chars > 0 else g.context)
                    or "検索結果なし",
                })
        yield ("delta", "（ツール呼び出しが上限に達しました）")
