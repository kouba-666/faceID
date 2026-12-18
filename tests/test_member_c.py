import numpy as np
import pytest

from faceid.member_c import SimulationMatcher, TenSEALMatcher, get_matcher, tenseal_available


def test_simulation_matcher_is_explicitly_non_secure():
    a = np.zeros(32)
    a[0] = 1.0
    matcher = SimulationMatcher(reason="unit-test")
    artifact = matcher.compare(a, a)
    assert artifact.score == pytest.approx(1.0)
    assert artifact.is_secure is False
    assert artifact.artifact_bytes == 0
    assert "非加密" in matcher.name or "不能作为" in artifact.note


def test_get_matcher_returns_declared_backend():
    a = np.zeros(32)
    a[0] = 1.0
    matcher = get_matcher()
    artifact = matcher.compare(a, a)
    assert artifact.score == pytest.approx(1.0, abs=0.05)
    if tenseal_available():
        assert artifact.is_secure is True
    else:
        assert artifact.is_secure is False


