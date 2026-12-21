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
from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from ..config import DEFAULT_THRESHOLD, GRAY_ZONE_MARGIN
from ..similarity import cosine_similarity, normalize
from .policy import (
    ALLOWED_ALTERNATIVE_METHODS,
    ALLOWED_PURPOSES,
    DOOR_ACCESS_PURPOSE,
    AccessRequest,
    evaluate_request_policy,
    validate_alternative_method,
)

if TYPE_CHECKING:
    from .audit import AuditLog


@dataclass(frozen=True)
class VerificationOutcome:
    """一次门禁决定及其可解释信息。

    旧代码只依赖前五个字段；后面的字段用于成员 B 的合规展示、审计和报告。
    """

    claimed_user_id: str
    score: float | None
    granted: bool
    route: str
    reason: str
    purpose: str = DOOR_ACCESS_PURPOSE
    uses_biometrics: bool = True
    required_steps: int = 1
    decision_code: str = "UNSPECIFIED"
    confidence_band: str = "not_scored"
    next_action: str = ""
    comparison_scope: str = "1:1"
    candidate_count: int = 1
    audit_event_id: str | None = None


class GateVerifier:
    """声明式 1:1 核验器（方案 B）。

    关键改动：
    1. 只比较 ``claimed_user_id`` 本人模板，不做全体身份搜索；
    2. 低于阈值但处于灰区时不自动放行，转刷卡/人工复核；
    3. 用户拒绝刷脸时直接进入同等替代通道，替代通道不降低通行权利；
    4. 拒绝超出“校园门禁通行”的目的外使用；
    5. 替代凭证无效时也不能被误放行；
    6. 可选地要求单独同意和已告知确认后才启动人脸比对；
    7. 可以把决定写入不含原始 embedding 的最小化审计日志。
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

        copied: dict[str, np.ndarray] = {}
        for uid, vector in templates.items():
            if not isinstance(uid, str) or not uid.strip():
                raise ValueError("模板身份 ID 必须是非空字符串")
            copied[uid] = normalize(vector).copy()
        self.templates = copied
        self.threshold = float(threshold)
        self.gray_zone_margin = float(gray_zone_margin)

    @property
    def registered_count(self) -> int:
        return len(self.templates)

    @property
    def gray_zone_lower_bound(self) -> float:
        return self.threshold - self.gray_zone_margin

    def scope_summary(self) -> dict[str, Any]:
        """返回 1:1 的最小必要证据，可直接放入演示或报告。"""
        return {
            "search_mode": "1:1",
            "registered_identities": self.registered_count,
            "comparisons_per_request": 1,
            "candidate_count": 1,
            "candidate_source": "用户先声明的身份",
            "full_library_search": False,
            "purpose": DOOR_ACCESS_PURPOSE,
            "privacy_claim": "流程层降低身份检索范围；不等于模板加密或匿名化",
        }

    def _outcome(
        self,
        *,
        claimed_user_id: str,
        score: float | None,
        granted: bool,
        route: str,
        reason: str,
        decision_code: str,
        confidence_band: str,
        next_action: str,
        purpose: str = DOOR_ACCESS_PURPOSE,
        uses_biometrics: bool = True,
        required_steps: int = 1,
        candidate_count: int = 1,
    ) -> VerificationOutcome:
        return VerificationOutcome(
            claimed_user_id=claimed_user_id,
            score=score,
            granted=granted,
            route=route,
            reason=reason,
            purpose=purpose,
            uses_biometrics=uses_biometrics,
            required_steps=required_steps,
            decision_code=decision_code,
            confidence_band=confidence_band,
            next_action=next_action,
            comparison_scope="1:1",
            candidate_count=candidate_count,
        )

    @staticmethod
    def _audit(
        claimed_user_id: str,
        outcome: VerificationOutcome,
        audit_log: "AuditLog | None",
    ) -> VerificationOutcome:
        if audit_log is None:
            return outcome
        event = audit_log.record_outcome(claimed_user_id, outcome)
        return replace(outcome, audit_event_id=event.event_id)

    def verify_1to1(
        self,
        claimed_user_id: str,
        query_embedding: np.ndarray,
        *,
        purpose: str = DOOR_ACCESS_PURPOSE,
        audit_log: "AuditLog | None" = None,
    ) -> VerificationOutcome:
        """仅比较声明身份模板，返回放行/灰区/拒绝结果。"""
        if purpose not in ALLOWED_PURPOSES:
            outcome = self._outcome(
                claimed_user_id=claimed_user_id,
                score=None,
                granted=False,
                route="purpose_out_of_scope",
                reason=(
                    f"处理目的 {purpose!r} 超出校园门禁通行范围，"
                    "拒绝调用人脸核验"
                ),
                decision_code="PURPOSE_BLOCKED",
                confidence_band="not_scored",
                next_action="改用合法的门禁处理目的",
                purpose=purpose,
                uses_biometrics=False,
                required_steps=0,
            )
            return self._audit(claimed_user_id, outcome, audit_log)

        template = self.templates.get(claimed_user_id)
        if template is None:
            outcome = self._outcome(
                claimed_user_id=claimed_user_id,
                score=None,
                granted=False,
                route="unknown_identity",
                reason="声明身份未注册，不能执行自动人脸核验",
                decision_code="UNKNOWN_IDENTITY",
                confidence_band="not_scored",
                next_action="转人工核验或先完成注册",
            )
            return self._audit(claimed_user_id, outcome, audit_log)

        score = cosine_similarity(query_embedding, template)
        if score >= self.threshold:
            outcome = self._outcome(
                claimed_user_id=claimed_user_id,
                score=score,
                granted=True,
                route="face",
                reason="1:1 核验通过",
                decision_code="FACE_ACCEPTED",
                confidence_band="high",
                next_action="open_gate",
            )
            return self._audit(claimed_user_id, outcome, audit_log)

        if score >= self.gray_zone_lower_bound:
            outcome = self._outcome(
                claimed_user_id=claimed_user_id,
                score=score,
                granted=False,
                route="manual_review",
                reason="低置信度灰区：不自动放行，转刷卡/人工复核",
                decision_code="GRAY_ZONE_REVIEW",
                confidence_band="gray",
                next_action="use_alternative_or_manual_review",
            )
            return self._audit(claimed_user_id, outcome, audit_log)

        outcome = self._outcome(
            claimed_user_id=claimed_user_id,
            score=score,
            granted=False,
            route="face_denied",
            reason="相似度不足，自动刷脸核验未通过",
            decision_code="FACE_REJECTED",
            confidence_band="low",
            next_action="try_alternative_or_contact_staff",
        )
        return self._audit(claimed_user_id, outcome, audit_log)

    def attempt(
        self,
        claimed_user_id: str,
        query_embedding: np.ndarray | None,
        *,
        allow_face: bool = True,
        purpose: str = DOOR_ACCESS_PURPOSE,
        alternative_method: str = "card",
        credential_valid: bool = True,
        require_separate_consent: bool = False,
        separate_consent: bool = True,
        notice_acknowledged: bool = True,
        audit_log: "AuditLog | None" = None,
    ) -> VerificationOutcome:
        """一次完整门禁通行尝试。

        参数：
        - ``allow_face=False``：用户拒绝刷脸，直接走同等替代通道；
        - ``purpose``：只允许 ``door_access``，防止向考勤/行为分析目的外使用；
        - ``alternative_method``：``card``（刷卡/二维码）或 ``manual``（人工）；
        - ``credential_valid``：替代通道凭证是否有效；
        - ``require_separate_consent``：正式敏感信息流程可设为 True；
        - ``separate_consent`` / ``notice_acknowledged``：同意与告知状态；
        - ``audit_log``：可选的最小化审计日志。
        """
        request = AccessRequest(
            claimed_user_id=claimed_user_id,
            query_embedding=query_embedding,
            purpose=purpose,
            allow_face=allow_face,
            alternative_method=alternative_method,
            credential_valid=credential_valid,
        )
        # 仅在这里覆盖同意字段，避免为了兼容旧调用而改变 AccessRequest 的简单构造。
        request = replace(
            request,
            consent=replace(
                request.consent,
                separate_consent=separate_consent,
                notice_acknowledged=notice_acknowledged,
            ),
        )
        policy = evaluate_request_policy(
            request,
            require_separate_consent=require_separate_consent,
        )

        if policy.route == "face":
            return self.verify_1to1(
                claimed_user_id,
                query_embedding,  # type: ignore[arg-type]
                purpose=purpose,
                audit_log=audit_log,
            )

        if policy.route == "card_or_manual":
            outcome = self._outcome(
                claimed_user_id=claimed_user_id,
                score=None,
                granted=True,
                route="card_or_manual",
                reason=policy.reason,
                decision_code=policy.decision_code,
                confidence_band="not_scored",
                next_action="open_gate",
                purpose=purpose,
                uses_biometrics=False,
                required_steps=policy.required_steps,
            )
            return self._audit(claimed_user_id, outcome, audit_log)

        outcome = self._outcome(
            claimed_user_id=claimed_user_id,
            score=None,
            granted=policy.allowed,
            route=policy.route,
            reason=policy.reason,
            decision_code=policy.decision_code,
            confidence_band="not_scored",
            next_action="contact_staff_or_correct_request",
            purpose=purpose,
            uses_biometrics=policy.uses_biometrics,
            required_steps=policy.required_steps,
        )
        return self._audit(claimed_user_id, outcome, audit_log)

    def resolve_gray_zone(
        self,
        outcome: VerificationOutcome,
        *,
        method: str = "manual",
        credential_valid: bool = True,
        audit_log: "AuditLog | None" = None,
    ) -> VerificationOutcome:
        """把灰区结果明确交给人工/替代通道处理，而不是自动放行。"""
        if outcome.route != "manual_review":
            raise ValueError("只有 route='manual_review' 的结果可以进入灰区复核")
        resolved = self.alternative_access(
            outcome.claimed_user_id,
            reason="灰区结果已转人工/替代通道复核",
            method=method,
            credential_valid=credential_valid,
            purpose=outcome.purpose,
        )
        return self._audit(outcome.claimed_user_id, resolved, audit_log)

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
        normalized_method = validate_alternative_method(method)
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
                decision_code="PURPOSE_BLOCKED",
                confidence_band="not_scored",
                next_action="改用合法的门禁处理目的",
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
                decision_code="ALTERNATIVE_REJECTED",
                confidence_band="not_scored",
                next_action="补充有效凭证或联系工作人员",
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
            decision_code="ALTERNATIVE_ACCEPTED",
            confidence_band="not_scored",
            next_action="open_gate",
        )


__all__ = [
    "ALLOWED_ALTERNATIVE_METHODS",
    "ALLOWED_PURPOSES",
    "DOOR_ACCESS_PURPOSE",
    "GateVerifier",
    "VerificationOutcome",
]

