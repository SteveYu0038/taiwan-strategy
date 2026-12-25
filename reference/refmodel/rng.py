"""計數器式亂數。

每一個亂數都是 (種子, 串流, 季別, 索引) 的純函式，不依賴呼叫順序。
這樣做有三個目的：
1. 同一個種子可以完整重播。
2. 玩家改變決策後重跑，其他骰子不變，可以做反事實比較。
3. 演算法只有 64 位元整數的乘法、位移與互斥或，遊戲用的 C# 或 TypeScript 核心可以逐位元重現。

混合函式採用 SplitMix64 的收尾步驟。
"""

from __future__ import annotations

import numpy as np

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_GOLD = np.uint64(0x9E3779B97F4A7C15)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)

# 串流編號：每個用途一個，互不干擾
STREAM_ASSUMPTION = 1
STREAM_EVENT_OCCUR = 2
STREAM_EVENT_SIZE = 3
STREAM_NOISE_A = 4
STREAM_NOISE_B = 5
STREAM_OBS_A = 6
STREAM_OBS_B = 7
STREAM_SIGNAL_A = 8
STREAM_SIGNAL_B = 9
STREAM_CONSIDER = 10
STREAM_TIEBREAK = 11
STREAM_INSTITUTION = 12
STREAM_PATH = 13


def mix64(x: np.ndarray) -> np.ndarray:
    """SplitMix64 收尾混合。輸入與輸出都是 uint64 陣列。"""
    with np.errstate(over="ignore"):
        x = (x ^ (x >> _S30)) * _M1
        x = (x ^ (x >> _S27)) * _M2
        return x ^ (x >> _S31)


def uniform(seed: np.ndarray, stream: int, t: int, n: int, offset: int = 0) -> np.ndarray:
    """回傳形狀 (B, n)、範圍 [0, 1) 的均勻亂數。

    seed 為形狀 (B,) 的 uint64 陣列，每一列是一局各自的種子。
    """
    seed = np.asarray(seed, dtype=np.uint64).reshape(-1, 1)
    with np.errstate(over="ignore"):
        head = mix64(np.array([(stream << 40) ^ (t & 0xFFFFFFFFFF)], dtype=np.uint64) * _GOLD + _GOLD)
        idx = np.arange(offset, offset + n, dtype=np.uint64).reshape(1, -1)
        key = mix64(mix64(seed + head) + idx * _GOLD)
    return (key >> _S11).astype(np.float64) * (1.0 / 9007199254740992.0)


def normal(seed: np.ndarray, stream_a: int, stream_b: int, t: int, n: int, offset: int = 0) -> np.ndarray:
    """標準常態亂數，採 Box–Muller 轉換，使用兩個串流。"""
    u1 = uniform(seed, stream_a, t, n, offset)
    u2 = uniform(seed, stream_b, t, n, offset)
    return np.sqrt(-2.0 * np.log(1.0 - u1)) * np.cos(2.0 * np.pi * u2)


def derive_seeds(seed: int, n: int) -> np.ndarray:
    """由一個主種子分出 n 個子種子，供多條路徑或多局使用。"""
    base = np.array([seed], dtype=np.uint64)
    return (uniform(base, STREAM_PATH, 0, n)[0] * 9007199254740992.0).astype(np.uint64) ^ mix64(
        np.arange(n, dtype=np.uint64) + base
    )
