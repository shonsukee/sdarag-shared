"""SDA-RAG: Specification-Delta Augmented RAG for REST API misuse repair.

検索単位を「仕様」ではなく「仕様の差分 (Delta)」に置く。
Delta は旧仕様要素から新仕様要素への対応を 1 つのノードとして保持し、
誤用コードから抽出したリクエスト事実で直接引く。
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
