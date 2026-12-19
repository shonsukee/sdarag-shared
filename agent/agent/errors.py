"""``sdarag/src/sdarag/methods/base.py`` のうち、agent-server が使う部分（RunTimeout）だけを書き出したもの。"""

from __future__ import annotations


class RunTimeout(RuntimeError):
    """1 試行の上限時間を超えた。通信の失敗と同じく結果を残さず、次に回したときにやり直す。

    件数を通信の失敗と分けて数えるために専用の型にする。
    """
