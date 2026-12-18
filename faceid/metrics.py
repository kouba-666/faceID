"""统一的指标口径：所有方案使用同一阈值和同一测试集。"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def binary_rates(
    genuine_scores: Sequence[float],
    impostor_scores: Sequence[float],
    threshold: float,
) -> dict[str, float]:
    """计算验证场景的 FAR、FRR、TAR 与平衡准确率。高分表示同一人。"""
    genuine = np.asarray(genuine_scores, dtype=float)
    impostor = np.asarray(impostor_scores, dtype=float)
    if genuine.size == 0 or impostor.size == 0:
        raise ValueError("genuine_scores 和 impostor_scores 都不能为空")

    tampered = float(np.mean(genuine < threshold))  # FRR：真人被拒
    far = float(np.mean(impostor >= threshold))     # FAR：冒名者被放行
    tar = 1.0 - tampered
    balanced_accuracy = 0.5 * (tar + (1.0 - far))
    simple_accuracy = float(
        (np.sum(genuine >= threshold) + np.sum(impostor < threshold))
        / (genuine.size + impostor.size)
    )
    return {
        "far": far,
        "frr": tampered,
        "tar": tar,
        "balanced_accuracy": balanced_accuracy,
        "accuracy": simple_accuracy,
    }


def auc_score(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float:
    """使用 Mann-Whitney U 统计量计算 ROC-AUC。"""
    pos = np.asarray(positive_scores, dtype=float)
    neg = np.asarray(negative_scores, dtype=float)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("正负样本得分都不能为空")
    comparisons = (pos[:, None] > neg[None, :]).astype(float)
    ties = (pos[:, None] == neg[None, :]).astype(float)
    return float((comparisons.sum() + 0.5 * ties.sum()) / (pos.size * neg.size))


def rate_by_condition(
    condition_to_scores: dict[str, Sequence[float]],
    threshold: float,
) -> dict[str, float]:
    """按条件统计 FRR，用于合成数据上的公平性回归检查。"""
    result: dict[str, float] = {}
    for condition, scores in condition_to_scores.items():
        arr = np.asarray(scores, dtype=float)
        result[condition] = float(np.mean(arr < threshold)) if arr.size else 0.0
    return result

