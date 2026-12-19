import numpy as np
import pytest

from faceid.member_c import (
    CKKSClient,
    CKKSServer,
    SimulationMatcher,
    TenSEALMatcher,
    get_matcher,
    tenseal_available,
)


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


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_tenseal_matcher_keeps_secret_key_on_client_side():
    matcher = TenSEALMatcher()
    assert matcher.client.has_secret_key is True
    assert matcher.server.has_secret_key is False
    assert matcher.server.templates == {}


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_server_can_compute_score_ciphertext_but_cannot_decrypt():
    client = CKKSClient()
    server = CKKSServer(client.public_context_bytes())
    assert server.has_secret_key is False

    rng = np.random.default_rng(7)
    a = rng.normal(size=64)
    b = rng.normal(size=64)
    template_ct = client.encrypt(a)
    query_ct = client.encrypt(b)
    server.register_template("S01", template_ct)
    assert server.templates["S01"] == template_ct

    score_ct, server_ms = server.encrypted_dot(template_ct, query_ct)
    assert server_ms >= 0.0
    # 服务端没有私钥：尝试解密必须失败
    assert server.try_decrypt(score_ct) is False
    # 客户端持私钥：可以解出与明文余弦一致的分数
    plain = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert client.decrypt_score(score_ct) == pytest.approx(plain, abs=1e-2)


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_compare_reports_boundary_and_ciphertext_sizes():
    matcher = TenSEALMatcher()
    rng = np.random.default_rng(11)
    a = rng.normal(size=64)
    b = a + 0.05 * rng.normal(size=64)

    artifact = matcher.compare(a, b)

    assert artifact.is_secure is True
    assert artifact.server_has_secret_key is False
    assert artifact.server_can_decrypt is False
    assert artifact.artifact_bytes == artifact.template_ciphertext_bytes > 1024
    assert artifact.query_ciphertext_bytes > 1024
    assert artifact.score_ciphertext_bytes > 1024
    assert artifact.encrypt_ms >= 0.0 and artifact.server_ms >= 0.0 and artifact.decrypt_ms >= 0.0
    assert artifact.total_ms >= artifact.server_ms
    plain = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert artifact.score == pytest.approx(plain, abs=1e-2)
    assert len(artifact.preview_bytes) == 32