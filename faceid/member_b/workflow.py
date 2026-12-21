"""成员 B 的端到端门禁流程封装。

如果只想调用一个入口，可以使用 ``DoorAccessWorkflow.process``：
它会按“策略检查 -> 1:1 比对/替代通道 -> 审计记录”的顺序执行。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .audit import AuditLog
from .policy import AccessRequest, policy_matrix
from .verify import GateVerifier, VerificationOutcome


@dataclass(frozen=True)
class WorkflowResult:
    outcome: VerificationOutcome
    audit_event_id: str | None
    scope: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.__dict__.copy(),
            "audit_event_id": self.audit_event_id,
            "scope": self.scope.copy(),
        }


class DoorAccessWorkflow:
    """把成员 B 的设计串成一个可重复的业务流程。"""

    def __init__(
        self,
        verifier: GateVerifier,
        *,
        audit_log: AuditLog | None = None,
        require_separate_consent: bool = False,
    ) -> None:
        self.verifier = verifier
        self.audit_log = audit_log if audit_log is not None else AuditLog()
        self.require_separate_consent = require_separate_consent

    def process(self, request: AccessRequest) -> WorkflowResult:
        outcome = self.verifier.attempt(
            request.claimed_user_id,
            request.query_embedding,
            allow_face=request.allow_face,
            purpose=request.purpose,
            alternative_method=request.alternative_method,
            credential_valid=request.credential_valid,
            require_separate_consent=self.require_separate_consent,
            separate_consent=request.consent.separate_consent,
            notice_acknowledged=request.consent.notice_acknowledged,
            audit_log=self.audit_log,
        )
        return WorkflowResult(
            outcome=outcome,
            audit_event_id=outcome.audit_event_id,
            scope=self.verifier.scope_summary(),
        )

    def process_face(
        self,
        claimed_user_id: str,
        query_embedding: np.ndarray,
        *,
        purpose: str = "door_access",
        separate_consent: bool = True,
        notice_acknowledged: bool = True,
    ) -> WorkflowResult:
        """便捷入口：发起一次带人脸的门禁请求。"""
        from .policy import AccessRequest, ConsentContext

        return self.process(
            AccessRequest(
                claimed_user_id=claimed_user_id,
                query_embedding=query_embedding,
                purpose=purpose,
                allow_face=True,
                consent=ConsentContext(
                    separate_consent=separate_consent,
                    notice_acknowledged=notice_acknowledged,
                ),
            )
        )

    def process_alternative(
        self,
        claimed_user_id: str,
        *,
        method: str = "card",
        credential_valid: bool = True,
        purpose: str = "door_access",
    ) -> WorkflowResult:
        """便捷入口：发起一次不采集人脸的替代通道请求。"""
        return self.process(
            AccessRequest(
                claimed_user_id=claimed_user_id,
                query_embedding=None,
                purpose=purpose,
                allow_face=False,
                alternative_method=method,
                credential_valid=credential_valid,
            )
        )

    def resolve_gray_zone(
        self,
        result: WorkflowResult,
        *,
        method: str = "manual",
        credential_valid: bool = True,
    ) -> WorkflowResult:
        """对灰区结果进行人工/替代通道复核并写入第二条审计事件。"""
        outcome = self.verifier.resolve_gray_zone(
            result.outcome,
            method=method,
            credential_valid=credential_valid,
            audit_log=self.audit_log,
        )
        return WorkflowResult(
            outcome=outcome,
            audit_event_id=outcome.audit_event_id,
            scope=self.verifier.scope_summary(),
        )

    def report(self) -> dict[str, Any]:
        """返回展示/报告所需的流程摘要。"""
        return {
            "scope": self.verifier.scope_summary(),
            "policy_matrix": policy_matrix(),
            "audit_summary": self.audit_log.summary(),
            "require_separate_consent": self.require_separate_consent,
        }


