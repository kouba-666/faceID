"""原方案：中央保存原始人脸特征，执行 1:N 闭集识别。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DEFAULT_THRESHOLD
from .similarity import cosine_similarity, normalize


@dataclass(frozen=True)
class IdentificationResult:
    predicted_user_id: str
    top_score: float
    accepted: bool
    ranking: tuple[tuple[str, float], ...]


class BaselineMatcher:
    """原方案基线匹配器；templates 中保存的是未经保护的明文特征。"""

    def __init__(self, threshold: float = DEFAULT_THRESHOLD) -> None:
        self.threshold = threshold
        self.templates: dict[str, np.ndarray] = {}

    def enroll(self, user_id: str, embedding: np.ndarray) -> None:
        if user_id in self.templates:
            raise ValueError(f"用户已注册：{user_id}")
        # 原方案的典型风险：服务器侧保存可直接比对的明文特征模板
        self.templates[user_id] = normalize(embedding).copy()

    def identify(self, query_embedding: np.ndarray) -> IdentificationResult:
        if not self.templates:
            raise RuntimeError("画廊为空，请先注册至少一个身份")
        ranking = tuple(
            sorted(
                (
                    (uid, cosine_similarity(query_embedding, template))
                    for uid, template in self.templates.items()
                ),
                key=lambda item: item[1],
                reverse=True,
            )
        )
        top_user, top_score = ranking[0]
        return IdentificationResult(
            predicted_user_id=top_user,
            top_score=top_score,
            accepted=top_score >= self.threshold,
            ranking=ranking,
        )

