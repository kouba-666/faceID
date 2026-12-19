"""成员 B：从 1:N 识别改为声明式 1:1 核验，并提供同等替代通道。"""

from .fairness import (
    FairnessReport,
    evaluate_gate_verifier,
    evaluate_governance_checks,
)
from .verify import (
    ALLOWED_ALTERNATIVE_METHODS,
    ALLOWED_PURPOSES,
    DOOR_ACCESS_PURPOSE,
    GateVerifier,
    VerificationOutcome,
)

__all__ = [
    "ALLOWED_ALTERNATIVE_METHODS",
    "ALLOWED_PURPOSES",
    "DOOR_ACCESS_PURPOSE",
    "FairnessReport",
    "GateVerifier",
    "VerificationOutcome",
    "evaluate_gate_verifier",
    "evaluate_governance_checks",
]

print("Member B initialized.")