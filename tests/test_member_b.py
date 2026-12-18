import math

import numpy as np
import pytest

from faceid.member_b import GateVerifier


def _unit_e1():
    v = np.zeros(8)
    v[0] = 1.0
    return v


def test_1to1_accepts_same_identity():
    verifier = GateVerifier({"S01": _unit_e1()}, threshold=0.68)
    outcome = verifier.verify_1to1("S01", _unit_e1())
    assert outcome.granted
    assert outcome.route == "face"
    assert outcome.score == pytest.approx(1.0)


def test_1to1_denies_other_identity():
    verifier = GateVerifier({"S01": _unit_e1()}, threshold=0.68)
    outcome = verifier.verify_1to1("S01", -_unit_e1())
    assert not outcome.granted
    assert outcome.route == "face_denied"


def test_gray_zone_routes_to_manual_review():
    v = np.zeros(8)
    v[0] = 0.65
    v[1] = math.sqrt(1.0 - 0.65**2)
    verifier = GateVerifier({"S01": _unit_e1()}, threshold=0.68, gray_zone_margin=0.06)
    outcome = verifier.verify_1to1("S01", v)
    assert not outcome.granted
    assert outcome.route == "manual_review"


def test_refusing_face_still_grants_alternative_path():
    verifier = GateVerifier({"S01": _unit_e1()}, threshold=0.68)
    outcome = verifier.attempt("S01", None, allow_face=False)
    assert outcome.granted
    assert outcome.route == "card_or_manual"
    alt = verifier.alternative_access("S01")
    assert alt.granted and alt.route == "card_or_manual"

