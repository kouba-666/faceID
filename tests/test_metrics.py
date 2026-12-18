import math

import numpy as np
import pytest

from faceid.metrics import auc_score, binary_rates
from faceid.similarity import cosine_similarity, normalize


def test_normalize_and_cosine_similarity():
    v = np.array([3.0, 4.0])
    n = normalize(v)
    assert math.isclose(float(np.linalg.norm(n)), 1.0, rel_tol=1e-9)
    assert cosine_similarity(v, v) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_normalize_rejects_zero_vector():
    with pytest.raises(ValueError):
        normalize(np.zeros(4))


def test_binary_rates_at_threshold():
    rates = binary_rates([0.9, 0.4], [0.3, 0.8], threshold=0.5)
    assert rates["far"] == pytest.approx(0.5)
    assert rates["frr"] == pytest.approx(0.5)
    assert rates["tar"] == pytest.approx(0.5)
    assert rates["accuracy"] == pytest.approx(0.5)


def test_auc_ranking_ability():
    assert auc_score([0.9, 0.8], [0.2, 0.1]) == pytest.approx(1.0)
    assert auc_score([0.2, 0.1], [0.9, 0.8]) == pytest.approx(0.0)

