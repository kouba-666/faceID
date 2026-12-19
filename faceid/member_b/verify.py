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
import math

import numpy as np

from ..config import DEFAULT_THRESHOLD, GRAY_ZONE_MARGIN
from ..similarity import cosine_similarity, normalize

DOOR_ACCESS_PURPOSE = "door_access"
ALLOWED_PURPOSES = frozenset({DOOR_ACCESS_PURPOSE})
ALLOWED_ALTERNATIVE_METHODS = frozenset({"card", "manual"})


@dataclass(frozen=True)
class VerificationOutcome:
    claimed_user_id: str
    score: float | None
    granted: bool
    route: str
    reason: str
    purpose: str = DOOR_ACCESS_PURPOSE
    uses_biometrics: bool = True
    required_steps: int = 1


class GateVerifier:
    """声明式 1:1 核验器（方案 B）。

    关键改动：
    1. 只比较 ``claimed_user_id`` 本人模板，不做全体身份搜索；
    2. 低于阈值但处于灰区时不自动放行，转刷卡/人工复核；
    3. 用户拒绝刷脸时直接进入同等替代通道，替代通道不降低通行权利；
    4. 拒绝超出“校园门禁通行”的目的外使用；
    5. 替代凭证无效时也不能被误放行。
    """

    def __init__(
        self,
        templates: Mapping[str, np.ndarray],
        threshold: float = DEFAULT_THRESHOLD,
        gray_zone_margin: float = GRAY_ZONE_MARGIN,
    ) -> None:
        if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
            raise ValueError("threshold 必须是 [-1, 1] 内的有限数")
        if not math.isfinite(gray_zone_margin) or gray_zone_margin < 0.0:
            raise ValueError("gray_zone_margin 必须是非负有限数")

        self.templates: dict[str, np.ndarray] = {
            uid: normalize(vec).copy() for uid, vec in templates.items()
        }
        self.threshold = float(threshold)
        self.gray_zone_margin = float(gray_zone_margin)

    def verify_1to1(
        self,
        claimed_user_id: str,
        query_embedding: np.ndarray,
    ) -> VerificationOutcome:
        """仅比较声明身份模板，返回放行/灰区/拒绝结果。"""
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
        purpose: str = DOOR_ACCESS_PURPOSE,
        alternative_method: str = "card",
        credential_valid: bool = True,
    ) -> VerificationOutcome:
        """一次完整门禁通行尝试。

        参数：
        - ``allow_face=False``：用户拒绝刷脸，直接走同等替代通道；
        - ``purpose``：只允许 ``door_access``，防止向考勤/行为分析目的扩张；
        - ``alternative_method``：``card``（刷卡/二维码）或 ``manual``（人工）；
        - ``credential_valid``：替代通道凭证是否有效，演示时可设为 False 测试拒绝。
        """
        if purpose not in ALLOWED_PURPOSES:
            return VerificationOutcome(
                claimed_user_id=claimed_user_id,
                score=None,
                granted=False,
                route="purpose_out_of_scope",
                reason=f"处理目的 {purpose!r} 超出校园门禁通行范围，拒绝调用人脸核验",
                purpose=purpose,
                uses_biometrics=False,
                required_steps=0,
            )

        if not allow_face or query_embedding is None:
            return self.alternative_access(
                claimed_user_id=claimed_user_id,
                reason="用户选择不刷脸，使用刷卡/人工替代通道",
                method=alternative_method,
                credential_valid=credential_valid,
                purpose=purpose,
            )
        return self.verify_1to1(claimed_user_id, query_embedding)

    @staticmethod
    def alternative_access(
        claimed_user_id: str,
        reason: str | None = None,
        *,
        method: str = "card",
        credential_valid: bool = True,
        purpose: str = DOOR_ACCESS_PURPOSE,
    ) -> VerificationOutcome:
        """同等替代通道：不采集人脸，但通行结果与刷脸通道具有同等效力。"""
        if purpose not in ALLOWED_PURPOSES:
            return VerificationOutcome(
                claimed_user_id=claimed_user_id,
                score=None,
                granted=False,
                route="purpose_out_of_scope",
                reason=f"处理目的 {purpose!r} 超出校园门禁通行范围",
                purpose=purpose,
                uses_biometrics=False,
                required_steps=0,
            )

        normalized_method = method.strip().lower()
        if normalized_method not in ALLOWED_ALTERNATIVE_METHODS:
            raise ValueError(
                f"alternative_method 必须是 {sorted(ALLOWED_ALTERNATIVE_METHODS)} 之一"
            )

        if not credential_valid:
            return VerificationOutcome(
                claimed_user_id=claimed_user_id,
                score=None,
                granted=False,
                route="alternative_denied",
                reason="校园卡/人工凭证校验未通过，不能放行",
                purpose=purpose,
                uses_biometrics=False,
                required_steps=1,
            )

        method_label = "刷卡/二维码" if normalized_method == "card" else "人工"
        final_reason = (
            reason
            if reason
            else f"使用{method_label}替代通道，不采集人脸，通行权利与刷脸通道一致"
        )
        return VerificationOutcome(
            claimed_user_id=claimed_user_id,
            score=None,
            granted=True,
            route="card_or_manual",
            reason=final_reason,
            purpose=purpose,
            uses_biometrics=False,
            required_steps=1,
        )

