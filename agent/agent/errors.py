"""``sdarag/src/sdarag/methods/base.py`` のうち、agent-server が使う部分（RunTimeout）だけを書き出したもの。"""

from __future__ import annotations


class RunTimeout(RuntimeError):
    """1 試行の上限時間を超えた。ランナーは ``skip_<n>.json``（status=timeout）を残し、採点しない。

    通信の失敗（retry で回し直す）と分けるために専用の型にする。
    """
