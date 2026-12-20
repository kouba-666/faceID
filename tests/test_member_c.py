import numpy as np
import pytest

from faceid.config import DEFAULT_THRESHOLD, EMBEDDING_DIM, TEMPLATE_DIM
from faceid.member_c import (
    CKKSClient,
    CKKSServer,
    CKKSResultError,
    SCORE_ERROR_TOLERANCE,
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
    assert artifact.score == pytest.approx(1.0, abs=SCORE_ERROR_TOLERANCE)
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
    assert client.decrypt_score(score_ct) == pytest.approx(plain, abs=SCORE_ERROR_TOLERANCE)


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
    assert artifact.score == pytest.approx(plain, abs=SCORE_ERROR_TOLERANCE)
    assert len(artifact.preview_bytes) == 32


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_template_ciphertext_is_registered_once_and_reused():
    """模板密文只加密一次并存入服务端密文库，后续比对只加密查询向量。"""
    matcher = TenSEALMatcher()
    rng = np.random.default_rng(3)
    template = rng.normal(size=512)
    query = template + 0.05 * rng.normal(size=512)

    matcher.enroll("S01", template)
    assert matcher.server.templates["S01"] == matcher.server.templates.get("S01")
    assert matcher.template_encrypt_count == 1

    for _ in range(5):
        artifact = matcher.verify("S01", query)
        assert artifact.template_reused is True

    # 5 次比对只加密了 1 次模板，其余都是查询向量加密
    assert matcher.template_encrypt_count == 1
    assert matcher.verify_count == 5

    with pytest.raises(KeyError):
        matcher.verify("未注册身份", query)


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_whitebox_audit_passes_on_clean_server():
    client = CKKSClient()
    server = CKKSServer(client.public_context_bytes())
    server.register_template("S01", client.encrypt(np.random.default_rng(1).normal(size=512)))

    audit = server.audit_no_plaintext(embedding_dim=512)

    assert audit["contains_plaintext"] is False
    assert audit["plaintext_findings"] == []
    assert audit["has_secret_key"] is False


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_whitebox_audit_detects_planted_plaintext():
    """审计必须能真的报错，否则它和被替换掉的体积魔数检查没有区别。"""
    client = CKKSClient()
    server = CKKSServer(client.public_context_bytes())
    server.register_template("S01", client.encrypt(np.random.default_rng(1).normal(size=512)))

    rng = np.random.default_rng(2)
    server.leaked = rng.normal(size=512)                       # 明文 ndarray 挂在属性上
    server.templates["S02"] = rng.normal(size=512).tobytes()   # 未加密的原始特征字节
    server.templates["S03"] = [0.1] * 512                      # 明文数值序列

    audit = server.audit_no_plaintext(embedding_dim=512)

    assert audit["contains_plaintext"] is True
    assert len(audit["plaintext_findings"]) == 3


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_decrypt_score_rejects_out_of_range_instead_of_clipping():
    """越界分数必须报错：静默裁剪会把 1.5 变成 1.0（完全相似）导致误放行。

    这里直接构造明文为 1.5 的密文交给 decrypt_score。它解密后并不是相似度，
    但恰好复现了「CKKS 参数不足导致结果越界」的情形，用来验证保护带生效。
    构造时借用 CKKSClient 的私有上下文，仅测试使用。
    """
    client = CKKSClient()
    forged = client._ts.ckks_vector(client._context, [1.5]).serialize()

    with pytest.raises(CKKSResultError):
        client.decrypt_score(forged)


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_decrypt_score_tolerates_ckks_noise_at_boundary():
    """容差内的微小越界（CKKS 噪声）仍应裁剪回 1.0，不能误报。"""
    client = CKKSClient()
    noisy = client._ts.ckks_vector(client._context, [1.0 + 1e-6]).serialize()

    assert client.decrypt_score(noisy) == pytest.approx(1.0)


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_server_rejects_context_without_computation_keys():
    """公开上下文缺 Galois/重线性化密钥时必须在构造期就报出清晰错误。

    否则问题会拖到比对时才以晦涩的 "doesn't hold Relinearization keys" 暴露。
    """
    client = CKKSClient()
    bad = client._context.serialize(
        save_public_key=True,
        save_secret_key=False,
        save_galois_keys=False,
        save_relin_keys=False,
    )

    with pytest.raises(ValueError, match="Galois"):
        CKKSServer(bad)


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_client_records_global_scale_bits_used_for_evidence():
    """证据里的 CKKS 参数必须取自实例，不能回退到模块默认值。"""
    client = CKKSClient(coeff_mod_bit_sizes=(60, 30, 30, 60), global_scale_bits=30)

    assert client.global_scale_bits == 30
    assert client.coeff_mod_bit_sizes == (60, 30, 30, 60)
    assert client._context.global_scale == float(1 << 30)


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_client_rejects_scale_mismatched_with_middle_primes():
    """中间素数位数与 global_scale 不匹配必须在构造期拒绝。

    这是实测确认的静默失败路径：TenSEAL 对这种配置不报错，但会返回误差
    0.5～1.0 的错误分数（[60,45,45,60] + scale 2^40 把 0.9987 算成 0.0312），
    使阈值判定整体失效。构造期拦截可避免等到比对结果异常才排查。
    """
    with pytest.raises(ValueError, match="global_scale_bits"):
        CKKSClient(coeff_mod_bit_sizes=(60, 45, 45, 60), global_scale_bits=40)

    with pytest.raises(ValueError, match="global_scale_bits"):
        CKKSClient(coeff_mod_bit_sizes=(60, 40, 40, 60), global_scale_bits=45)


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_aligned_scale_chain_keeps_score_accurate():
    """中间素数与 global_scale 对齐时精度正常，且 scale 越宽精度越高。"""
    rng = np.random.default_rng(7)
    a = rng.normal(size=512)
    b = a + 0.05 * rng.normal(size=512)
    plain = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    for bits, scale_bits in [((60, 40, 40, 60), 40), ((60, 45, 45, 60), 45)]:
        client = CKKSClient(coeff_mod_bit_sizes=bits, global_scale_bits=scale_bits)
        server = CKKSServer(client.public_context_bytes())
        score_ct, _ = server.encrypted_dot(client.encrypt(a), client.encrypt(b))
        assert client.decrypt_score(score_ct) == pytest.approx(plain, abs=SCORE_ERROR_TOLERANCE)


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_combo_encrypts_cancelable_template_without_extra_error():
    """A + C 组合：C 直接加密 A 的 256 维可撤销模板，密态不引入额外识别误差。"""
    from faceid.demo_data import build_demo_dataset
    from faceid.member_a.template import CancelableTemplateEngine
    from faceid.similarity import cosine_similarity

    ds = build_demo_dataset()
    uid = ds.identity_ids[0]
    probe = next(p for p in ds.probes if p.user_id == uid and p.condition == "normal")

    engine = CancelableTemplateEngine(deterministic_key_seed=b"exp5-combo-test")
    record = engine.enroll(uid, ds.gallery[uid])
    assert record.vector.shape == (256,)

    matcher = TenSEALMatcher()
    matcher.enroll(uid, record.vector)

    key = engine.vault.get(uid, record.key_version)
    projected = engine.transform(probe.embedding, uid, key, record.key_version)
    artifact = matcher.verify(uid, projected)

    plain = float(cosine_similarity(record.vector, projected))
    assert artifact.score == pytest.approx(plain, abs=SCORE_ERROR_TOLERANCE)
    assert artifact.is_secure is True
    assert artifact.server_can_decrypt is False


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_combo_ciphertext_size_is_independent_of_dimension():
    """密文体积由 CKKS 参数决定，与向量维度无关——256 维密文并不比 512 维小。"""
    matcher = TenSEALMatcher()
    rng = np.random.default_rng(13)
    matcher.enroll("d512", rng.normal(size=EMBEDDING_DIM))
    matcher.enroll("d256", rng.normal(size=TEMPLATE_DIM))

    size_512 = len(matcher.server.templates["d512"])
    size_256 = len(matcher.server.templates["d256"])

    # 差异只有序列化长度字段的波动（数百字节），相对 331 KB 可忽略
    assert abs(size_512 - size_256) < 2048
    assert min(size_512, size_256) > 300_000


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_combo_revocation_survives_encryption():
    """撤销 A 的密钥后，即使攻击者持有密文模板与 C 的私钥，旧模板也失去比对能力。"""
    from faceid.demo_data import build_demo_dataset
    from faceid.member_a.template import CancelableTemplateEngine
    from faceid.similarity import cosine_similarity

    ds = build_demo_dataset()
    uid = ds.identity_ids[0]
    probe = next(p for p in ds.probes if p.user_id == uid and p.condition == "normal")

    engine = CancelableTemplateEngine(deterministic_key_seed=b"exp5-combo-revoke")
    record = engine.enroll(uid, ds.gallery[uid])
    matcher = TenSEALMatcher()
    matcher.enroll(uid, record.vector)
    key_v1 = engine.vault.get(uid, record.key_version)
    template_v1 = record.vector.copy()

    engine.revoke(uid)
    assert engine.verify(uid, probe.embedding).status == "revoked"
    # 密文模板仍在服务端（模拟拖库/备份残留）
    assert uid in matcher.server.templates

    # 泄露的密文 + C 私钥只能解出 256 维投影向量，无法还原 512 维原始特征
    leaked = matcher.server.templates[uid]
    decrypted = matcher.client._ts.ckks_vector_from(matcher.client._context, leaked).decrypt()
    assert len(decrypted) == TEMPLATE_DIM
    assert len(decrypted) != EMBEDDING_DIM

    # 重新签发后新旧模板不可关联，跨版本混用无法通过阈值
    record_v2 = engine.reissue(uid, ds.gallery[uid])
    key_v2 = engine.vault.get(uid, record_v2.key_version)
    assert cosine_similarity(template_v1, record_v2.vector) < 0.3
    cross = cosine_similarity(
        template_v1, engine.transform(probe.embedding, uid, key_v2, record_v2.key_version)
    )
    assert cross < DEFAULT_THRESHOLD


# ---------------------------------------------------------------------------
# 降级传导：模拟器后端下 evaluation.py 的隐私字段必须如实标记为「非加密」
# ---------------------------------------------------------------------------


def test_evaluation_marks_privacy_fields_when_backend_degrades():
    """后端退化为模拟器时，privacy 字段必须全部转为「非加密」口径。

    这是防止把模拟器结果误当隐私证据的最后一道关卡：只要 ``real_encryption_evidence``
    为 True，或者 ``raw_enrollment_stored`` / ``server_sees_plaintext_template`` 仍为
    False，报告里就会出现「服务端看不到明文」的错误结论。
    """
    from faceid.demo_data import build_demo_dataset
    from faceid.evaluation import _evaluate_scheme_c

    ds = build_demo_dataset()
    result = _evaluate_scheme_c(ds, DEFAULT_THRESHOLD, matcher=SimulationMatcher("unit-test"))

    privacy = result["privacy"]
    assert privacy["real_encryption_evidence"] is False
    assert privacy["raw_enrollment_stored"] is True
    assert privacy["server_sees_plaintext_template"] is True
    assert privacy["backend"] == "LocalSimulation-非加密"
    assert "模拟" in privacy["note"] or "明文" in privacy["note"]


def test_evaluation_does_not_describe_encryption_when_backend_degrades():
    """降级时 cost.operation 与 preview_hex 不得继续沿用密态流程的描述。

    模拟器的 preview 是随机外观字节而非密文，若照常写入 evaluation.json，
    读者会把它当成真实密文样本。
    """
    from faceid.demo_data import build_demo_dataset
    from faceid.evaluation import _evaluate_scheme_c

    ds = build_demo_dataset()
    result = _evaluate_scheme_c(ds, DEFAULT_THRESHOLD, matcher=SimulationMatcher("unit-test"))

    assert "加密" not in result["cost"]["operation"] or "未发生任何加密" in result["cost"]["operation"]
    assert result["preview_hex"] == ""
    # 模拟器不产生密文，模板载荷必须为 0
    assert result["cost"]["template_bytes"] == 0


@pytest.mark.skipif(not tenseal_available(), reason="TenSEAL 未安装")
def test_evaluation_privacy_fields_under_real_ckks():
    """真实 CKKS 后端下的对照：隐私字段必须与降级时完全相反。"""
    from faceid.demo_data import build_demo_dataset
    from faceid.evaluation import _evaluate_scheme_c

    ds = build_demo_dataset()
    result = _evaluate_scheme_c(ds, DEFAULT_THRESHOLD, matcher=TenSEALMatcher())

    privacy = result["privacy"]
    assert privacy["real_encryption_evidence"] is True
    assert privacy["raw_enrollment_stored"] is False
    assert privacy["server_sees_plaintext_template"] is False
    assert privacy["backend"] == "TenSEAL-CKKS"
    assert "加密" in result["cost"]["operation"]
    assert result["preview_hex"] != ""
    assert result["cost"]["template_bytes"] > 300_000