"""成员 B：从 1:N 识别改为声明式 1:1 核验，并提供同等替代通道。"""

from .audit import AuditEvent, AuditLog
from .fairness import (
    FairnessReport,
    choose_threshold,
    evaluate_gate_verifier,
    evaluate_governance_checks,
    scope_reduction,
    threshold_sweep,
)
from .policy import (
    ALLOWED_ALTERNATIVE_METHODS,
    ALLOWED_PURPOSES,
    DOOR_ACCESS_PURPOSE,
    AccessRequest,
    ConsentContext,
    PolicyDecision,
    evaluate_request_policy,
    policy_matrix,
)
from .verify import GateVerifier, VerificationOutcome
from .workflow import DoorAccessWorkflow, WorkflowResult

__all__ = [
    "ALLOWED_ALTERNATIVE_METHODS",
    "ALLOWED_PURPOSES",
    "DOOR_ACCESS_PURPOSE",
    "AccessRequest",
    "AuditEvent",
    "AuditLog",
    "ConsentContext",
    "DoorAccessWorkflow",
    "FairnessReport",
    "GateVerifier",
    "PolicyDecision",
    "VerificationOutcome",
    "WorkflowResult",
    "choose_threshold",
    "evaluate_gate_verifier",
    "evaluate_governance_checks",
    "evaluate_request_policy",
    "policy_matrix",
    "scope_reduction",
    "threshold_sweep",
]

