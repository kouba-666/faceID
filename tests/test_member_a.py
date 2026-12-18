import numpy as np
import pytest

from faceid.member_a import CancelableTemplateEngine
from faceid.similarity import cosine_similarity, normalize


def _sample_vectors():
    rng = np.random.default_rng(7)
    base = normalize(rng.normal(size=512))
    query = normalize(base + 0.25 * normalize(rng.normal(size=512)))
    return base, query


def test_enroll_verify_and_template_is_not_raw():
    base, query = _sample_vectors()
    engine = CancelableTemplateEngine(
        template_dim=128,
        threshold=0.68,
        deterministic_key_seed=b"unit-test-seed",
    )
    rec = engine.enroll("S01", base)
    assert rec.vector.shape == (128,)
    assert rec.vector.shape != base.shape
    result = engine.verify("S01", query)
    assert result.status == "ok"
    assert result.accepted
    assert result.score is not None and result.score > 0.68


def test_revoke_destroys_key_and_reissue_uses_new_version():
    base, query = _sample_vectors()
    engine = CancelableTemplateEngine(
        template_dim=128,
        threshold=0.68,
        deterministic_key_seed=b"unit-test-seed",
    )
    engine.enroll("S01", base)
    assert engine.vault.current_version("S01") == 1

    assert engine.revoke("S01")
    after = engine.verify("S01", query)
    assert not after.accepted
    assert after.status == "revoked"
    assert after.score is None
    assert engine.vault.current_version("S01") is None
    assert engine.archived_template_count("S01") == 1

    new_record = engine.reissue("S01", base)
    assert new_record.key_version == 2
    reissued = engine.verify("S01", query)
    assert reissued.accepted
    assert reissued.template_version == 2


def test_backup_template_without_key_cannot_match():
    base, query = _sample_vectors()
    engine = CancelableTemplateEngine(
        template_dim=128,
        threshold=0.68,
        deterministic_key_seed=b"unit-test-seed",
    )
    engine.enroll("S01", base)
    # 模拟数据库备份里模板仍在，但密钥库中密钥已被销毁
    engine.vault.revoke("S01")
    result = engine.verify("S01", query)
    assert not result.accepted
    assert result.status == "key_destroyed"


def test_same_sample_under_different_keys_is_not_linkable():
    base, _ = _sample_vectors()
    engine = CancelableTemplateEngine(template_dim=256)
    a = engine.transform(base, "S01", bytes([1]) * 32, 1)
    b = engine.transform(base, "S01", bytes([2]) * 32, 1)
    assert abs(cosine_similarity(a, b)) < 0.35


