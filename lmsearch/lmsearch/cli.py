#!/usr/bin/env python3
"""ゲートウェイを叩く対話クライアント。ストリーミング表示の確認用。

  python3 cli.py                      # auto モード
  python3 cli.py --mode always        # 常に検索
  python3 cli.py --url http://127.0.0.1:8000/v1 --model qwen/qwen3-coder-30b
"""
from __future__ import annotations

import argparse
import json
import sys

import httpx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="local-model")
    ap.add_argument("--mode", default="auto", choices=["auto", "always", "off", "tool"])
    a = ap.parse_args()

    history: list[dict] = []
    print(f"gateway={a.url}  model={a.model}  mode={a.mode}  (Ctrl-C で終了)\n")

    with httpx.Client(timeout=httpx.Timeout(600, connect=10)) as c:
        while True:
            try:
                q = input("\033[1mYou>\033[0m ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not q:
                continue
            history.append({"role": "user", "content": q})

            body = {"model": a.model, "messages": history,
                    "stream": True, "search": a.mode}
            buf = []
            print("\033[1mAI>\033[0m ", end="", flush=True)
            try:
                with c.stream("POST", f"{a.url}/chat/completions", json=body) as r:
                    r.raise_for_status()
                    for line in r.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        p = line[5:].strip()
                        if p == "[DONE]":
                            break
                        try:
                            d = json.loads(p)
                        except json.JSONDecodeError:
                            continue
                        piece = (d["choices"][0].get("delta") or {}).get("content")
                        if piece:
                            buf.append(piece)
                            sys.stdout.write(piece)
                            sys.stdout.flush()
            except httpx.HTTPError as e:
                print(f"\n[error] {e}")
                history.pop()
                continue
            print("\n")
            history.append({"role": "assistant", "content": "".join(buf)})


if __name__ == "__main__":
    main()
