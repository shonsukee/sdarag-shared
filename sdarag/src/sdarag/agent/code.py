"""bl_agent が直す対象コード。表示と部分編集だけを持つ。

全文を出力させず部分編集にするのは、60,000 字のケースで出力上限に当たらないためと、
変えていない行がモデルの書き写しで壊れないため（plan B-3）。
"""

from __future__ import annotations

from dataclasses import dataclass

#: view_code が 1 回で返す最大行数。これより長い範囲は続きの start を添えて切る。
VIEW_MAX_LINES = 400


@dataclass(frozen=True)
class EditResult:
    ok: bool
    message: str


@dataclass
class CodeBuffer:
    text: str
    edits: int = 0

    def view(self, start: int = 1, end: int | None = None, *, max_lines: int = VIEW_MAX_LINES) -> str:
        """行番号つきで ``start``〜``end`` 行（1 始まり・両端含む）を返す。"""
        lines = self.text.splitlines()
        total = len(lines)
        first = max(1, start)
        if first > total:
            return f"Error: start={start} is beyond the end of the code ({total} lines)."
        last = min(total, end if end is not None else total)
        last = max(first, last)
        header = f"lines {first}-"
        if last - first + 1 > max_lines:
            last = first + max_lines - 1
            header += f"{last} of {total} (truncated; call view_code with start={last + 1} to continue)"
        else:
            header += f"{last} of {total}"
        body = [f"{number:>5}| {lines[number - 1]}" for number in range(first, last + 1)]
        return "\n".join([header, *body])

    def replace(self, old: str, new: str) -> EditResult:
        """``old`` がちょうど 1 箇所に一致したときだけ ``new`` に置き換える。"""
        if not old:
            return EditResult(False, "Error: old is empty. Copy the exact text to replace from view_code.")
        if old == new:
            return EditResult(False, "Error: old and new are identical; nothing to change.")
        count = self.text.count(old)
        if count == 0:
            return EditResult(
                False,
                "Error: old was not found. It must match the current code exactly, "
                "including indentation (view_code shows the current code without the line-number prefix).",
            )
        if count > 1:
            return EditResult(
                False, f"Error: old matches {count} places. Include surrounding lines so that it matches only one."
            )
        self.text = self.text.replace(old, new, 1)
        self.edits += 1
        return EditResult(True, "Replaced 1 occurrence.")
