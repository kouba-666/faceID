"""成员 B 的独立优化方案：1:N 识别 -> 1:1 声明式核验。

原方案：采集一张脸后在全校模板里搜索“这是谁”（1:N identification）。
改进后：学生先通过校园卡/二维码声明身份，摄像头只把现场特征与该学生
本人的模板比较（1:1 verification）。系统不再需要从全校人脸中识别身份。

同时把“拒绝刷脸”作为正常路径：学生始终可以选择刷卡/人工核验，
替代通道与刷脸通道具有同等通行结果，对应 PIPL 第 6、14、24 条的最小必要
与选择权考量。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..config import DEFAULT_THRESHOLD, GRAY_ZONE_MARGIN
from ..similarity import cosine_similarity, normalize


@dataclass(frozen=True)
class VerificationOutcome:
    claimed_user_id: str
    score: float | None
    granted: bool
    route: str
    reason: str


class GateVerifier:
    def __init__(
        self,
        templates: Mapping[str, np.ndarray],
        threshold: float = DEFAULT_THRESHOLD,
        gray_zone_margin: float = GRAY_ZONE_MARGIN,
    ) -> None:
        self.templates: dict[str, np.ndarray] = {
            uid: normalize(vec).copy() for uid, vec in templates.items()
        }
        self.threshold = threshold
        self.gray_zone_margin = gray_zone_margin

    def verify_1to1(
        self,
        claimed_user_id: str,
        query_embedding: np.ndarray,
    ) -> VerificationOutcome:
        template = self.templates.get(claimed_user_id)
        if template is None:
            return VerificationOutcome(
                claimed_user_id=claimed_user_id,
                score=None,
                granted=False,
                route="unknown_identity",
                reason="声明身份未注册，不能执行自动人脸核验",
            )

        score = cosine_similarity(query_embedding, template)
        if score >= self.threshold:
            return VerificationOutcome(
                claimed_user_id=claimed_user_id,
                score=score,
                granted=True,
                route="face",
                reason="1:1 核验通过",
            )
        if score >= self.threshold - self.gray_zone_margin:
            return VerificationOutcome(
                claimed_user_id=claimed_user_id,
                score=score,
                granted=False,
                route="manual_review",
                reason="低置信度灰区：不自动放行，转刷卡/人工复核",
            )
        return VerificationOutcome(
            claimed_user_id=claimed_user_id,
            score=score,
            granted=False,
            route="face_denied",
            reason="相似度不足，自动刷脸核验未通过",
        )

    def attempt(
        self,
        claimed_user_id: str,
        query_embedding: np.ndarray | None,
        *,
        allow_face: bool = True,
    ) -> VerificationOutcome:
        """一次完整通行尝试；拒绝刷脸时直接走同等替代通道。"""
        if not allow_face or query_embedding is None:
            return self.alternative_access(
                claimed_user_id=claimed_user_id,
                reason="用户选择不刷脸，使用刷卡/人工替代通道",
            )
        return self.verify_1to1(claimed_user_id, query_embedding)

    @staticmethod
    def alternative_access(
        claimed_user_id: str,
        reason: str = "刷卡/人工替代通道",
    ) -> VerificationOutcome:
        """替代通道不因拒绝刷脸而降低通行权利。"""
        return VerificationOutcome(
            claimed_user_id=claimed_user_id,
            score=None,
            granted=True,
            route="card_or_manual",
            reason=reason,
        )

