"""HTML → 本文テキスト。

trafilatura が入っていればそれを使う(精度が段違い)。
無い環境でも標準ライブラリだけで動くフォールバックを用意してある。
"""
from __future__ import annotations

import json
import re
from html.parser import HTMLParser

try:  # 任意依存
    import trafilatura  # type: ignore
    _HAS_TRAFILATURA = True
except Exception:  # pragma: no cover
    _HAS_TRAFILATURA = False

_DROP_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "aside",
              "form", "svg", "iframe", "template", "button"}
_BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
               "section", "article", "blockquote", "pre", "td"}


class _Fallback(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in _DROP_TAGS:
            self.skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in _BLOCK_TAGS:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in _DROP_TAGS and self.skip:
            self.skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in _BLOCK_TAGS:
            self.out.append("\n")

    def handle_data(self, data):
        if self._in_title and not self.title:
            self.title = data.strip()
        if not self.skip:
            self.out.append(data)


def _clean(text: str) -> str:
    text = re.sub(r"[ \t\u3000]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # 極端に短い行(ナビの残骸)を落とす
    lines = [ln.strip() for ln in text.split("\n")]
    keep = [ln for ln in lines if len(ln) >= 2]
    return "\n".join(keep).strip()


def extract(html: str, url: str = "") -> tuple[str, str]:
    """(title, body_text) を返す。"""
    if not html:
        return "", ""

    if _HAS_TRAFILATURA:
        try:
            data = trafilatura.extract(
                html, url=url or None, output_format="json",
                include_comments=False, include_tables=True, favor_recall=True,
            )
            if data:
                obj = json.loads(data)
                body = (obj.get("text") or "").strip()
                if len(body) >= 200:
                    return (obj.get("title") or "").strip(), _clean(body)
        except Exception:
            pass

    p = _Fallback()
    try:
        p.feed(html)
    except Exception:
        pass
    return p.title, _clean("".join(p.out))
