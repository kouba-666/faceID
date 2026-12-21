"""成员 B 的门禁处理策略、请求对象与合规前置检查。

这个文件把“流程合规”从演示文字变成可执行策略：
- 人脸处理目的只能是校园门禁通行；
- 用户拒绝刷脸时必须走刷卡/人工替代通道；
- 替代凭证无效时不能放行；
- 正式模式可要求单独同意和已告知确认；
- 目的外调用在进入人脸比对前被阻断。

这里是课程实验用的策略层，不构成法律意见。生产系统还需要真实的身份凭证、
权限服务、审计留存策略和人工复核流程。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

DOOR_ACCESS_PURPOSE = "door_access"
ALLOWED_PURPOSES = frozenset({DOOR_ACCESS_PURPOSE})
ALLOWED_ALTERNATIVE_METHODS = frozenset({"card", "manual"})


@dataclass(frozen=True)
class ConsentContext:
    """一次人脸处理请求所携带的告知/同意状态。

    ``separate_consent`` 对应敏感个人信息场景中的单独同意占位；
    ``notice_acknowledged`` 表示用户已经看到用途、必要性和替代通道说明。
    """

    separate_consent: bool = True
    notice_acknowledged: bool = True
    consent_id: str | None = None
    notice_version: str | None = None


@dataclass(frozen=True)
class AccessRequest:
    """门禁流程的统一输入对象，便于演示、审计和报告复现。"""

    claimed_user_id: str
    query_embedding: np.ndarray | None
    purpose: str = DOOR_ACCESS_PURPOSE
    allow_face: bool = True
    alternative_method: str = "card"
    credential_valid: bool = True
    consent: ConsentContext = field(default_factory=ConsentContext)
    request_id: str | None = None


@dataclass(frozen=True)
class PolicyDecision:
    """在真正比对之前，策略层给出的决定。"""

    allowed: bool
    route: str
    reason: str
    decision_code: str
    uses_biometrics: bool
    required_steps: int
    purpose: str


def validate_alternative_method(method: str) -> str:
    """标准化并校验替代通道名称。"""
    normalized = method.strip().lower()
    if normalized not in ALLOWED_ALTERNATIVE_METHODS:
        raise ValueError(
            f"alternative_method 必须是 {sorted(ALLOWED_ALTERNATIVE_METHODS)} 之一"
        )
    return normalized


def evaluate_request_policy(
    request: AccessRequest,
    *,
    require_separate_consent: bool = False,
) -> PolicyDecision:
    """评估请求能否进入人脸核验或替代通道。

    注意：默认 ``require_separate_consent=False`` 是为了兼容当前仓库原有
    demo/app 调用。正式敏感信息演示可以设为 True，展示缺少单独同意时
    不会进入人脸比对。
    """
    if request.purpose not in ALLOWED_PURPOSES:
        return PolicyDecision(
            allowed=False,
            route="purpose_out_of_scope",
            reason=(
                f"处理目的 {request.purpose!r} 超出校园门禁通行范围，"
                "拒绝调用人脸核验"
            ),
            decision_code="PURPOSE_BLOCKED",
            uses_biometrics=False,
            required_steps=0,
            purpose=request.purpose,
        )

    if not request.allow_face or request.query_embedding is None:
        method = validate_alternative_method(request.alternative_method)
        method_label = "刷卡/二维码" if method == "card" else "人工"
        if not request.credential_valid:
            return PolicyDecision(
                allowed=False,
                route="alternative_denied",
                reason="校园卡/人工凭证校验未通过，不能放行",
                decision_code="ALTERNATIVE_REJECTED",
                uses_biometrics=False,
                required_steps=1,
                purpose=request.purpose,
            )
        return PolicyDecision(
            allowed=True,
            route="card_or_manual",
            reason=(
                f"用户选择不刷脸，使用{method_label}替代通道；"
                "不采集人脸，通行权利与刷脸通道一致"
            ),
            decision_code="ALTERNATIVE_ACCEPTED",
            uses_biometrics=False,
            required_steps=1,
            purpose=request.purpose,
        )

    if require_separate_consent and not request.consent.separate_consent:
        return PolicyDecision(
            allowed=False,
            route="consent_required",
            reason="缺少敏感个人信息单独同意，不能启动人脸核验",
            decision_code="CONSENT_REQUIRED",
            uses_biometrics=False,
            required_steps=0,
            purpose=request.purpose,
        )

    if not request.consent.notice_acknowledged:
        return PolicyDecision(
            allowed=False,
            route="notice_required",
            reason="用户尚未确认门禁用途、必要性和替代通道说明",
            decision_code="NOTICE_REQUIRED",
            uses_biometrics=False,
            required_steps=0,
            purpose=request.purpose,
        )

    return PolicyDecision(
        allowed=True,
        route="face",
        reason="允许进入声明式 1:1 人脸核验",
        decision_code="FACE_CHECK_REQUIRED",
        uses_biometrics=True,
        required_steps=1,
        purpose=request.purpose,
    )


def policy_matrix() -> list[dict[str, Any]]:
    """返回可直接用于展示/报告的策略矩阵。"""
    return [
        {
            "场景": "正常刷脸",
            "输入": "allow_face=True + 有效 query",
            "决策": "进入 1:1 核验",
            "路线": "face",
            "生物信息处理": "是",
            "核心控制": "目的限制、单独同意、告知确认",
        },
        {
            "场景": "拒绝刷脸",
            "输入": "allow_face=False",
            "决策": "走刷卡/人工替代通道",
            "路线": "card_or_manual",
            "生物信息处理": "否",
            "核心控制": "同等便利，不因拒绝刷脸降低通行权",
        },
        {
            "场景": "低置信度",
            "输入": "threshold-margin ≤ score < threshold",
            "决策": "不自动放行，转人工/替代通道",
            "路线": "manual_review",
            "生物信息处理": "已发生比对",
            "核心控制": "不把不确定模型输出直接变成自动决定",
        },
        {
            "场景": "目的外调用",
            "输入": "purpose != door_access",
            "决策": "在比对前阻断",
            "路线": "purpose_out_of_scope",
            "生物信息处理": "否",
            "核心控制": "目的限制，禁止扩展到考勤/行为管理",
        },
        {
            "场景": "凭证无效",
            "输入": "替代通道 credential_valid=False",
            "决策": "拒绝",
            "路线": "alternative_denied",
            "生物信息处理": "否",
            "核心控制": "便利通道不是安全绕过点",
        },
    ]

