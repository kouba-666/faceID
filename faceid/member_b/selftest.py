"""成员 B 的独立自测：不修改仓库 tests/，只验证 member_b 新增能力。

运行：
    python -m unittest faceid.member_b.selftest -v
"""

from __future__ import annotations

import json
import math
import unittest

import numpy as np

from .audit import AuditLog
from .demo import run_demo_audit
from .fairness import choose_threshold, scope_reduction
from .policy import AccessRequest, ConsentContext, evaluate_request_policy
from .verify import GateVerifier
from .workflow import DoorAccessWorkflow


def _unit_e1(dim: int = 16) -> np.ndarray:
    v = np.zeros(dim)
    v[0] = 1.0
    return v


def _score_vector(score: float, dim: int = 16) -> np.ndarray:
    v = np.zeros(dim)
    v[0] = score
    v[1] = math.sqrt(max(0.0, 1.0 - score * score))
    return v


class MemberBPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = GateVerifier(
            {"S01": _unit_e1()},
            threshold=0.68,
            gray_zone_margin=0.06,
        )

    def test_gate_boundaries_and_candidate_scope(self) -> None:
        accepted = self.verifier.verify_1to1("S01", _unit_e1())
        self.assertTrue(accepted.granted)
        self.assertEqual(accepted.route, "face")
        self.assertEqual(accepted.decision_code, "FACE_ACCEPTED")
        self.assertEqual(accepted.candidate_count, 1)
        self.assertEqual(accepted.comparison_scope, "1:1")

        gray = self.verifier.verify_1to1("S01", _score_vector(0.65))
        self.assertFalse(gray.granted)
        self.assertEqual(gray.route, "manual_review")
        self.assertEqual(gray.confidence_band, "gray")
        self.assertEqual(gray.decision_code, "GRAY_ZONE_REVIEW")

        denied = self.verifier.verify_1to1("S01", _score_vector(0.50))
        self.assertFalse(denied.granted)
        self.assertEqual(denied.route, "face_denied")
        self.assertEqual(denied.decision_code, "FACE_REJECTED")

        unknown = self.verifier.verify_1to1("S99", _unit_e1())
        self.assertFalse(unknown.granted)
        self.assertEqual(unknown.route, "unknown_identity")
        self.assertIsNone(unknown.score)

    def test_purpose_guard_and_alternative_channels(self) -> None:
        purpose = self.verifier.attempt(
            "S01", _unit_e1(), purpose="attendance_tracking"
        )
        self.assertFalse(purpose.granted)
        self.assertEqual(purpose.route, "purpose_out_of_scope")
        self.assertFalse(purpose.uses_biometrics)

        refusal = self.verifier.attempt("S01", _unit_e1(), allow_face=False)
        self.assertTrue(refusal.granted)
        self.assertEqual(refusal.route, "card_or_manual")
        self.assertFalse(refusal.uses_biometrics)
        self.assertEqual(refusal.required_steps, 1)

        manual = self.verifier.attempt(
            "S01", _unit_e1(), allow_face=False, alternative_method="manual"
        )
        self.assertTrue(manual.granted)
        self.assertEqual(manual.route, "card_or_manual")

        invalid = self.verifier.attempt(
            "S01", _unit_e1(), allow_face=False, credential_valid=False
        )
        self.assertFalse(invalid.granted)
        self.assertEqual(invalid.route, "alternative_denied")

        with self.assertRaises(ValueError):
            self.verifier.alternative_access("S01", method="unknown_method")

    def test_separate_consent_and_notice_checks(self) -> None:
        no_consent = self.verifier.attempt(
            "S01",
            _unit_e1(),
            require_separate_consent=True,
            separate_consent=False,
        )
        self.assertFalse(no_consent.granted)
        self.assertEqual(no_consent.route, "consent_required")
        self.assertFalse(no_consent.uses_biometrics)

        no_notice = self.verifier.attempt(
            "S01", _unit_e1(), notice_acknowledged=False
        )
        self.assertFalse(no_notice.granted)
        self.assertEqual(no_notice.route, "notice_required")
        self.assertFalse(no_notice.uses_biometrics)

        ok = self.verifier.attempt(
            "S01",
            _unit_e1(),
            require_separate_consent=True,
            separate_consent=True,
            notice_acknowledged=True,
        )
        self.assertTrue(ok.granted)
        self.assertEqual(ok.route, "face")

    def test_gray_zone_resolution(self) -> None:
        gray = self.verifier.verify_1to1("S01", _score_vector(0.65))
        resolved = self.verifier.resolve_gray_zone(gray, method="manual")
        self.assertTrue(resolved.granted)
        self.assertEqual(resolved.route, "card_or_manual")
        self.assertEqual(resolved.decision_code, "ALTERNATIVE_ACCEPTED")

        invalid = self.verifier.resolve_gray_zone(
            gray, method="manual", credential_valid=False
        )
        self.assertFalse(invalid.granted)
        self.assertEqual(invalid.route, "alternative_denied")

        with self.assertRaises(ValueError):
            self.verifier.resolve_gray_zone(
                self.verifier.verify_1to1("S01", _unit_e1())
            )

    def test_policy_object_contract(self) -> None:
        request = AccessRequest(
            claimed_user_id="S01",
            query_embedding=_unit_e1(),
            purpose="door_access",
            consent=ConsentContext(separate_consent=False),
        )
        decision = evaluate_request_policy(request, require_separate_consent=True)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.route, "consent_required")
        self.assertFalse(decision.uses_biometrics)


class MemberBAuditAndEvidenceTests(unittest.TestCase):
    def test_minimal_audit_log_does_not_store_identity_or_embedding(self) -> None:
        verifier = GateVerifier({"S01": _unit_e1()}, threshold=0.68)
        audit = AuditLog(salt=b"unit-test-audit")
        workflow = DoorAccessWorkflow(
            verifier, audit_log=audit, require_separate_consent=True
        )
        face = workflow.process_face("S01", _unit_e1())
        alt = workflow.process_alternative("S01", method="card")
        self.assertIsNotNone(face.audit_event_id)
        self.assertIsNotNone(alt.audit_event_id)
        self.assertEqual(len(audit), 2)
        serialized = json.dumps(audit.to_list(), ensure_ascii=False)
        self.assertNotIn("S01", serialized)
        self.assertNotIn("embedding", serialized)
        self.assertNotIn("query_embedding", serialized)
        summary = audit.summary()
        self.assertEqual(summary["total_events"], 2)
        self.assertEqual(summary["biometric_events"], 1)
        self.assertEqual(summary["non_biometric_events"], 1)

    def test_scope_reduction_and_conservative_threshold_choice(self) -> None:
        scope = scope_reduction(6)
        self.assertEqual(scope["comparisons_in_1n"], 6)
        self.assertEqual(scope["comparisons_in_1to1"], 1)
        self.assertEqual(scope["comparison_reduction_count"], 5)
        self.assertAlmostEqual(scope["comparison_reduction_ratio"], 5 / 6)

        points = [
            {"threshold": 0.60, "far": 0.0, "tar": 1.0, "balanced_accuracy": 1.0, "frr_gap": 0.0},
            {"threshold": 0.68, "far": 0.0, "tar": 1.0, "balanced_accuracy": 1.0, "frr_gap": 0.0},
            {"threshold": 0.85, "far": 0.0, "tar": 0.80, "balanced_accuracy": 0.90, "frr_gap": 0.1},
        ]
        chosen = choose_threshold(points, max_far=0.01, min_tar=0.95)
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen["threshold"], 0.68)

    def test_demo_all_checks_pass_and_audit_is_populated(self) -> None:
        result = run_demo_audit()
        self.assertTrue(result["metadata"]["is_synthetic"])
        self.assertTrue(result["all_passed"])
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["governance_audit"]["all_passed"], True)
        self.assertGreaterEqual(result["audit"]["summary"]["total_events"], 8)
        self.assertTrue(
            all("embedding" not in event for event in result["audit"]["events"])
        )
        self.assertIsNotNone(result["threshold_calibration"]["recommended_threshold"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

