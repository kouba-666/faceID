"""向量归一化与余弦相似度公共函数，所有方案必须使用同一口径。"""

from __future__ import annotations

import numpy as np


def normalize(vec: np.ndarray) -> np.ndarray:
    """L2 归一化并返回 float64 一维向量。"""
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"embedding 必须是一维向量，收到 shape={arr.shape}")
    norm = float(np.linalg.norm(arr))
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("embedding 不能是零向量或包含非有限值")
    return arr / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算余弦相似度，输出裁剪到 [-1, 1]。"""
    x = normalize(a)
    y = normalize(b)
    if x.shape != y.shape:
        raise ValueError(f"维度不一致：{x.shape} vs {y.shape}")
    return float(np.clip(np.dot(x, y), -1.0, 1.0))

