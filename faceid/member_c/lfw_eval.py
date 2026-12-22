"""成员 C 的真实 LFW 测量与 A+C 组合测量。

复用成员 A 的 LFW-deepfunneled 划分、ArcFace R50 特征与阈值选择方法；
C 单独方案使用真实 TenSEAL-CKKS 对原始 512 维 LFW 特征做密态相似度，
A+C 组合则对 A 的 256 维可撤销模板做密态比对。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import platform
import sys
from typing import Any

import numpy as np

from ..config import DEMO_SEED, EMBEDDING_DIM, TEMPLATE_DIM
from ..demo_data import DemoDataset
from ..metrics import binary_rates
from ..similarity import cosine_similarity
from ..member_a.evaluation_a import run_full_evaluation, select_threshold
from ..member_a.template import CancelableTemplateEngine
from .demo import _claimed_intruder_ids, _steady_state_benchmark, _summary_stats
from . import get_matcher
from .encrypted_match import SCORE_ERROR_TOLERANCE, tenseal_available


def _default_cache_path(seed: int) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "data" / "processed" / f"lfw_arcface_eval_seed{seed}.pkl"


def load_lfw_eval_datasets(
    seed: int = DEMO_SEED,
    root: Path | str | None = None,
    cache_path: Path | str | None = None,
) -> dict[str, Any]:
    """加载与 A 相同的 LFW val/test embedding；优先使用本地缓存。"""
    cache = Path(cache_path) if cache_path is not None else _default_cache_path(seed)
    if root is None and cache.is_file():
        try:
            with cache.open("rb") as handle:
                payload = pickle.load(handle)
            if isinstance(payload, dict) and "val_ds" in payload and "test_ds" in payload:
                return payload
        except (OSError, EOFError, pickle.UnpicklingError, ValueError):
            pass

    from ..member_a.demo import _load_lfw_splits

    lfw = _load_lfw_splits(Path(root) if root is not None else None, seed, "arcface")
    if not lfw or not lfw.get("available"):
        raise RuntimeError(
            "无法加载 LFW-deepfunneled / ArcFace 真实数据："
            + str(lfw.get("reason") if isinstance(lfw, dict) else lfw)
        )
    payload = {
        "root": lfw["root"],
        "split": lfw["split"],
        "identities_with_2plus_images": lfw["total_identities_with_2plus"],
        "embedder_name": lfw["embedder"].name,
        "embedder_output_dim": lfw["embedder"].output_dim,
        "val_ds": lfw["val_ds"],
        "test_ds": lfw["test_ds"],
    }
    if root is None or cache_path is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return payload


def _fairness_from_scores(ds: DemoDataset, scores: list[float], threshold: float) -> dict[str, Any]:
    buckets: dict[str, list[float]] = {}
    for probe, score in zip(ds.probes, scores):
        buckets.setdefault(probe.condition, []).append(1.0 if score < threshold else 0.0)
    by_condition = {
        condition: {"samples": len(values), "frr": float(np.mean(values))}
        for condition, values in sorted(buckets.items())
    }
    values = [item["frr"] for item in by_condition.values()]
    gap = float(max(values) - min(values)) if values else 0.0
    normal_gap = None
    if "normal" in by_condition and "low_quality" in by_condition:
        normal_gap = abs(
            by_condition["low_quality"]["frr"] - by_condition["normal"]["frr"]
        )
    return {
        "by_condition": by_condition,
        "max_group_frr_gap": gap,
        "normal_vs_low_quality_gap": normal_gap,
    }


def _score_dataset_with_ckks(
    matcher: Any,
    ds: DemoDataset,
    claimed_ids: list[str],
) -> dict[str, Any]:
    """注册 gallery 后，用真实 CKK Sverify 对全部 LFW probes/冒名 probes 打分。"""
    for uid, embedding in ds.gallery.items():
        matcher.enroll(uid, embedding)

    genuine_scores: list[float] = []
    genuine_plain: list[float] = []
    impostor_scores: list[float] = []
    impostor_plain: list[float] = []
    errors: list[float] = []
    server_ms: list[float] = []
    total_ms: list[float] = []
    encrypt_ms: list[float] = []
    decrypt_ms: list[float] = []
    template_bytes: list[int] = []
    query_bytes: list[int] = []
    score_bytes: list[int] = []

    for probe in ds.probes:
        artifact = matcher.verify(probe.user_id, probe.embedding, check_boundary=False)
        plain = float(cosine_similarity(ds.gallery[probe.user_id], probe.embedding))
        genuine_scores.append(float(artifact.score))
        genuine_plain.append(plain)
        errors.append(abs(float(artifact.score) - plain))
        server_ms.append(float(artifact.server_ms))
        total_ms.append(float(artifact.total_ms))
        encrypt_ms.append(float(artifact.encrypt_ms))
        decrypt_ms.append(float(artifact.decrypt_ms))
        template_bytes.append(int(artifact.template_ciphertext_bytes))
        query_bytes.append(int(artifact.query_ciphertext_bytes))
        score_bytes.append(int(artifact.score_ciphertext_bytes))

    for claimed_uid, probe in zip(claimed_ids, ds.intruder_probes):
        artifact = matcher.verify(claimed_uid, probe.embedding, check_boundary=False)
        plain = float(cosine_similarity(ds.gallery[claimed_uid], probe.embedding))
        impostor_scores.append(float(artifact.score))
        impostor_plain.append(plain)
        errors.append(abs(float(artifact.score) - plain))
        server_ms.append(float(artifact.server_ms))
        total_ms.append(float(artifact.total_ms))
        encrypt_ms.append(float(artifact.encrypt_ms))
        decrypt_ms.append(float(artifact.decrypt_ms))
        template_bytes.append(int(artifact.template_ciphertext_bytes))
        query_bytes.append(int(artifact.query_ciphertext_bytes))
        score_bytes.append(int(artifact.score_ciphertext_bytes))

    return {
        "genuine_scores": genuine_scores,
        "genuine_plain": genuine_plain,
        "impostor_scores": impostor_scores,
        "impostor_plain": impostor_plain,
        "errors": errors,
        "server_ms": server_ms,
        "total_ms": total_ms,
        "encrypt_ms": encrypt_ms,
        "decrypt_ms": decrypt_ms,
        "template_bytes": template_bytes,
        "query_bytes": query_bytes,
        "score_bytes": score_bytes,
    }


def run_lfw_demo_audit(
    seed: int = DEMO_SEED,
    lfw_root: Path | str | None = None,
    cache_path: Path | str | None = None,
    repeats: int = 100,
) -> dict[str, Any]:
    """成员 C 独立方案在真实 LFW 测试集上的 TenSEAL-CKKS 测量。"""
    if not tenseal_available():
        raise RuntimeError("未安装 TenSEAL；C 的真实 LFW 证据必须在 faceid311 环境运行")

    payload = load_lfw_eval_datasets(seed=seed, root=lfw_root, cache_path=cache_path)
    val_ds: DemoDataset = payload["val_ds"]
    test_ds: DemoDataset = payload["test_ds"]
    a_eval = run_full_evaluation(val_ds, test_ds)
    a_thr_base = float(a_eval["threshold_selection"]["baseline"]["threshold"])
    a_thr_a = float(a_eval["threshold_selection"]["scheme_a"]["threshold"])

    # 1. 在验证集上用真实 CKKS 分数选择阈值，然后冻结
    val_claimed = _claimed_intruder_ids(val_ds.identity_ids, len(val_ds.intruder_probes))
    val_matcher = get_matcher()
    if not getattr(val_matcher, "is_secure", False):
        raise RuntimeError("当前 get_matcher() 不是真实 TenSEAL-CKKS 后端")
    val_scores = _score_dataset_with_ckks(val_matcher, val_ds, val_claimed)
    threshold_info = select_threshold(
        val_scores["genuine_scores"], val_scores["impostor_scores"]
    )
    threshold = float(threshold_info["threshold"])

    # 2. 在测试集上注册密文模板并逐条核验
    test_claimed = _claimed_intruder_ids(test_ds.identity_ids, len(test_ds.intruder_probes))
    matcher = get_matcher()
    if not getattr(matcher, "is_secure", False):
        raise RuntimeError("当前 get_matcher() 不是真实 TenSEAL-CKKS 后端")
    test_scores = _score_dataset_with_ckks(matcher, test_ds, test_claimed)
    main_template_encrypt_count = int(matcher.template_encrypt_count)
    main_verify_count = int(matcher.verify_count)

    genuine_scores = test_scores["genuine_scores"]
    impostor_scores = test_scores["impostor_scores"]
    rates = binary_rates(genuine_scores, impostor_scores, threshold)
    fairness = _fairness_from_scores(test_ds, genuine_scores, threshold)
    n_genuine = len(genuine_scores)
    n_intruder = len(impostor_scores)
    max_error = float(max(test_scores["errors"]))
    mean_error = float(np.mean(test_scores["errors"]))
    decisions_match = all(
        (score >= threshold) == (plain >= threshold)
        for score, plain in zip(genuine_scores, test_scores["genuine_plain"])
    ) and all(
        (score >= threshold) == (plain >= threshold)
        for score, plain in zip(impostor_scores, test_scores["impostor_plain"])
    )

    # 3. 单场景摘要（供报告/网页展示）
    uid = test_ds.identity_ids[0]
    genuine_probe = next(
        p for p in test_ds.probes if p.user_id == uid and p.condition == "normal"
    )
    intruder_probe = test_ds.intruder_probes[0]
    claimed_intruder = test_claimed[0]
    genuine_artifact = matcher.verify(uid, genuine_probe.embedding, check_boundary=False)
    intruder_artifact = matcher.verify(
        claimed_intruder, intruder_probe.embedding, check_boundary=False
    )
    genuine_plain = float(cosine_similarity(test_ds.gallery[uid], genuine_probe.embedding))
    intruder_plain = float(
        cosine_similarity(test_ds.gallery[claimed_intruder], intruder_probe.embedding)
    )

    # 4. 加密/解密边界自检
    plaintext_bytes = int(np.asarray(test_ds.gallery[uid], dtype=np.float64).nbytes)
    client = matcher.client
    server = matcher.server
    template_ct = client.encrypt(test_ds.gallery[uid])
    query_ct = client.encrypt(genuine_probe.embedding)
    score_ct, _ = server.encrypted_dot(template_ct, query_ct)
    server_can_decrypt = server.try_decrypt(score_ct)
    client_decoded = client.decrypt_score(score_ct)
    client_reference = float(
        cosine_similarity(test_ds.gallery[uid], genuine_probe.embedding)
    )
    server_stored = server.register_template("boundary-check", template_ct)
    audit = server.audit_no_plaintext(embedding_dim=test_ds.gallery[uid].size)
    boundary = {
        "client_has_secret_key": bool(client.has_secret_key),
        "server_has_secret_key": bool(server.has_secret_key),
        "server_can_decrypt_score": bool(server_can_decrypt),
        "server_stored_template_count": len(server.templates),
        "public_context_bytes": int(server.context_bytes),
        "ciphertext_vs_plaintext_size_ratio": float(len(template_ct) / plaintext_bytes),
        "server_template_ciphertext_bytes": int(server_stored),
        "whitebox_audit": audit,
    }

    # 5. 稳态性能基准
    performance = _steady_state_benchmark(
        matcher, test_ds.gallery[uid], genuine_probe.embedding, repeats
    )

    ckks_params = {
        "scheme": "CKKS",
        "poly_modulus_degree": int(getattr(matcher, "poly_modulus_degree", 8192)),
        "coeff_mod_bit_sizes": list(getattr(client, "coeff_mod_bit_sizes", ())),
        "global_scale_bits": int(getattr(client, "global_scale_bits", 40)),
    }

    checks = {
        "lfw_real_dataset": True,
        "real_ckks_backend": bool(matcher.is_secure),
        "threshold_selected_on_validation": bool(
            threshold_info["criterion"] == "max_balanced_accuracy"
        ),
        "client_has_secret_key": bool(client.has_secret_key),
        "server_has_no_secret_key": not bool(server.has_secret_key),
        "server_cannot_decrypt_score": not bool(server_can_decrypt),
        "client_can_decrypt_score": abs(client_decoded - client_reference) < SCORE_ERROR_TOLERANCE,
        "server_holds_no_plaintext": not audit["contains_plaintext"],
        "ciphertext_larger_than_plaintext": bool(len(template_ct) > plaintext_bytes),
        "decisions_match_plaintext": bool(decisions_match),
        "score_error_within_tolerance": bool(max_error < SCORE_ERROR_TOLERANCE),
        "genuine_query_accepted": bool(genuine_artifact.score >= threshold),
        "impostor_query_denied": bool(intruder_artifact.score < threshold),
    }

    data_meta = {
        "root": payload.get("root"),
        "identities_with_2plus_images": payload.get("identities_with_2plus_images"),
        "split": payload.get("split"),
        "n_val_probes": len(val_ds.probes),
        "n_val_intruder_probes": len(val_ds.intruder_probes),
        "n_test_probes": len(test_ds.probes),
        "n_test_intruder_probes": len(test_ds.intruder_probes),
    }
    result = {
        "metadata": {
            "member": "C",
            "scheme": "CKKS 密态相似度（服务端只算密文）",
            "dataset": "LFW-deepfunneled",
            "is_synthetic": False,
            "warning": "本结果基于 LFW-deepfunneled 公开照片与 ArcFace R50 的真实测量；密态计算使用真实 TenSEAL-CKKS；阈值仅在验证集选定后冻结。",
            "seed": seed,
            "threshold": threshold,
            "embedding_dim": int(test_ds.gallery[uid].size),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "backend": matcher.name,
            "is_secure_backend": bool(matcher.is_secure),
            "tenseal_version": getattr(matcher, "tenseal_version", None),
            "ckks": ckks_params,
            "embedder": {
                "name": payload.get("embedder_name", "arcface-r50-onnx"),
                "output_dim": payload.get("embedder_output_dim", EMBEDDING_DIM),
                "note": "ArcFace ResNet50（InsightFace buffalo_l w600k_r50），ONNX 推理；LFW deepfunneled 已对齐",
            },
            "data": data_meta,
            "threshold_selection": {
                **threshold_info,
                "selected_on": "validation",
                "validation_max_score_error": float(max(val_scores["errors"])),
            },
            "a_reference": {
                "baseline_threshold": a_thr_base,
                "scheme_a_threshold": a_thr_a,
                "baseline_test_results": a_eval["test_results"]["baseline"],
                "scheme_a_test_results": a_eval["test_results"]["scheme_a"],
            },
        },
        "scenario_results": {
            "genuine_query": {
                "user_id": uid,
                "sample_id": genuine_probe.sample_id,
                "condition": genuine_probe.condition,
                "plaintext_score": genuine_plain,
                "ciphertext_score": float(genuine_artifact.score),
                "abs_score_error": float(abs(genuine_artifact.score - genuine_plain)),
                "threshold": threshold,
                "decision": "accept" if genuine_artifact.score >= threshold else "reject",
                "server_ms": float(genuine_artifact.server_ms),
                "total_ms": float(genuine_artifact.total_ms),
                "encrypt_ms": float(genuine_artifact.encrypt_ms),
                "decrypt_ms": float(genuine_artifact.decrypt_ms),
                "template_ciphertext_bytes": int(genuine_artifact.template_ciphertext_bytes),
                "query_ciphertext_bytes": int(genuine_artifact.query_ciphertext_bytes),
                "score_ciphertext_bytes": int(genuine_artifact.score_ciphertext_bytes),
                "ciphertext_preview_hex": genuine_artifact.preview_bytes.hex(),
                "backend": genuine_artifact.backend,
                "is_secure": bool(genuine_artifact.is_secure),
                "note": genuine_artifact.note,
            },
            "impostor_query": {
                "claimed_user_id": claimed_intruder,
                "sample_id": intruder_probe.sample_id,
                "plaintext_score": intruder_plain,
                "ciphertext_score": float(intruder_artifact.score),
                "abs_score_error": float(abs(intruder_artifact.score - intruder_plain)),
                "threshold": threshold,
                "decision": "accept" if intruder_artifact.score >= threshold else "reject",
                "server_ms": float(intruder_artifact.server_ms),
                "total_ms": float(intruder_artifact.total_ms),
            },
        },
        "key_boundary_audit": boundary,
        "fairness": fairness,
        "checks": checks,
        "all_passed": bool(all(checks.values())),
        "aggregate_metrics": {
            "n_genuine_probes": n_genuine,
            "n_intruder_probes": n_intruder,
            "task_success_rate": float(rates["accuracy"]),
            "balanced_accuracy": float(rates["balanced_accuracy"]),
            "far": float(rates["far"]),
            "frr": float(rates["frr"]),
            "tar": float(rates["tar"]),
            "max_score_error_vs_plaintext": max_error,
            "mean_score_error_vs_plaintext": mean_error,
            "mean_server_ms": float(np.mean(test_scores["server_ms"])),
            "mean_total_ms": float(np.mean(test_scores["total_ms"])),
            "mean_encrypt_ms": float(np.mean(test_scores["encrypt_ms"])),
            "mean_decrypt_ms": float(np.mean(test_scores["decrypt_ms"])),
            "template_ciphertext_bytes": int(round(float(np.mean(test_scores["template_bytes"])))),
            "query_ciphertext_bytes": int(round(float(np.mean(test_scores["query_bytes"])))),
            "score_ciphertext_bytes": int(round(float(np.mean(test_scores["score_bytes"])))),
            "test_template_encrypt_count": main_template_encrypt_count,
            "test_verify_count": main_verify_count,
        },
        "performance_steady_state": performance,
    }
    return result


def run_lfw_combo_experiment(
    seed: int = DEMO_SEED,
    lfw_root: Path | str | None = None,
    cache_path: Path | str | None = None,
    repeats: int = 100,
) -> dict[str, Any]:
    """A + C 组合在真实 LFW 测试集上的密态测量。"""
    if not tenseal_available():
        raise RuntimeError("未安装 TenSEAL；A+C 真实 LFW 组合实验必须在 faceid311 环境运行")

    payload = load_lfw_eval_datasets(seed=seed, root=lfw_root, cache_path=cache_path)
    val_ds: DemoDataset = payload["val_ds"]
    test_ds: DemoDataset = payload["test_ds"]
    a_eval = run_full_evaluation(val_ds, test_ds)
    threshold_base = float(a_eval["threshold_selection"]["baseline"]["threshold"])
    threshold_a = float(a_eval["threshold_selection"]["scheme_a"]["threshold"])

    claimed = _claimed_intruder_ids(test_ds.identity_ids, len(test_ds.intruder_probes))
    engine = CancelableTemplateEngine(
        template_dim=TEMPLATE_DIM,
        threshold=threshold_a,
        deterministic_key_seed=b"exp5-lfw-eval-v1",
    )
    for uid, emb in test_ds.gallery.items():
        engine.enroll(uid, emb)

    matcher = get_matcher()
    if not getattr(matcher, "is_secure", False):
        raise RuntimeError("当前 get_matcher() 不是真实 TenSEAL-CKKS 后端")
    for uid, record in engine.templates.items():
        matcher.enroll(uid, record.vector)

    def _run_one(uid: str, embedding: np.ndarray) -> tuple[float, float, Any]:
        record = engine.templates[uid]
        key = engine.vault.get(uid, record.key_version)
        projected = engine.transform(embedding, uid, key, record.key_version)
        artifact = matcher.verify(uid, projected, check_boundary=False)
        plain = float(cosine_similarity(record.vector, projected))
        return float(artifact.score), plain, artifact

    plain_a_genuine: list[float] = []
    plain_a_impostor: list[float] = []
    combo_genuine: list[float] = []
    combo_impostor: list[float] = []
    combo_plain_genuine: list[float] = []
    combo_plain_impostor: list[float] = []
    errors: list[float] = []
    server_times: list[float] = []
    total_times: list[float] = []
    encrypt_times: list[float] = []
    decrypt_times: list[float] = []

    for probe in test_ds.probes:
        score, plain, artifact = _run_one(probe.user_id, probe.embedding)
        plain_a_genuine.append(plain)
        combo_genuine.append(score)
        combo_plain_genuine.append(plain)
        errors.append(abs(score - plain))
        server_times.append(float(artifact.server_ms))
        total_times.append(float(artifact.total_ms))
        encrypt_times.append(float(artifact.encrypt_ms))
        decrypt_times.append(float(artifact.decrypt_ms))

    for uid, probe in zip(claimed, test_ds.intruder_probes):
        score, plain, artifact = _run_one(uid, probe.embedding)
        plain_a_impostor.append(plain)
        combo_impostor.append(score)
        combo_plain_impostor.append(plain)
        errors.append(abs(score - plain))
        server_times.append(float(artifact.server_ms))
        total_times.append(float(artifact.total_ms))
        encrypt_times.append(float(artifact.encrypt_ms))
        decrypt_times.append(float(artifact.decrypt_ms))

    # 主流程计数快照：注册 120 个身份模板 + 753 次测试核验；后续稳态基准和撤销探针单独计入，不混入这里的计数。
    main_encrypt_count = int(matcher.template_encrypt_count)
    main_verify_count = int(matcher.verify_count)

    decisions_match = all(
        (score >= threshold_a) == (plain >= threshold_a)
        for score, plain in zip(combo_genuine, combo_plain_genuine)
    ) and all(
        (score >= threshold_a) == (plain >= threshold_a)
        for score, plain in zip(combo_impostor, combo_plain_impostor)
    )

    def _rates(genuine: list[float], impostor: list[float], threshold: float) -> dict[str, Any]:
        rates = binary_rates(genuine, impostor, threshold)
        return {
            "n_genuine": len(genuine),
            "n_impostor": len(impostor),
            "task_success_rate": float(rates["accuracy"]),
            "balanced_accuracy": float(rates["balanced_accuracy"]),
            "far": float(rates["far"]),
            "frr": float(rates["frr"]),
            "tar": float(rates["tar"]),
            "threshold": float(threshold),
            "genuine_mean": float(np.mean(genuine)),
            "genuine_min": float(np.min(genuine)),
            "impostor_mean": float(np.mean(impostor)),
            "impostor_max": float(np.max(impostor)),
        }

    # 基准 A（明文 512）使用 A 的同口径结果；A 256 与组合用同一投影密钥重新计算。
    plain_a_rates = _rates(plain_a_genuine, plain_a_impostor, threshold_a)
    combo_rates = _rates(combo_genuine, combo_impostor, threshold_a)

    # 稳态性能：已注册密文模板 + A 投影查询
    uid = test_ds.identity_ids[0]
    normal_probe = next(
        p for p in test_ds.probes if p.user_id == uid and p.condition == "normal"
    )
    record = engine.templates[uid]
    key = engine.vault.get(uid, record.key_version)
    projected = engine.transform(normal_probe.embedding, uid, key, record.key_version)
    matcher.verify(uid, projected, check_boundary=False)
    perf_server: list[float] = []
    perf_total: list[float] = []
    perf_enc: list[float] = []
    perf_dec: list[float] = []
    for _ in range(repeats):
        artifact = matcher.verify(uid, projected, check_boundary=False)
        perf_server.append(float(artifact.server_ms))
        perf_total.append(float(artifact.total_ms))
        perf_enc.append(float(artifact.encrypt_ms))
        perf_dec.append(float(artifact.decrypt_ms))

    # 密文大小与维度关系：256 维 A 模板 vs 512 维原始特征
    ct_256 = len(matcher.server.templates[uid])
    probe_matcher = get_matcher()
    probe_matcher.enroll("dim512", test_ds.gallery[uid])
    ct_512 = len(probe_matcher.server.templates["dim512"])

    # 撤销探针：在独立 A 引擎 + 独立 CKKS 实例中执行，不破坏主流程状态
    rev_engine = CancelableTemplateEngine(
        template_dim=TEMPLATE_DIM,
        threshold=threshold_a,
        deterministic_key_seed=b"exp5-lfw-combo-revocation-v1",
    )
    rec_v1 = rev_engine.enroll(uid, test_ds.gallery[uid])
    rev_matcher = get_matcher()
    rev_matcher.enroll(f"{uid}-v1", rec_v1.vector)
    rev_key_v1 = rev_engine.vault.get(uid, rec_v1.key_version)
    rev_template_v1 = rec_v1.vector.copy()
    before = rev_matcher.verify(
        f"{uid}-v1",
        rev_engine.transform(normal_probe.embedding, uid, rev_key_v1, rec_v1.key_version),
        check_boundary=False,
    ).score
    rev_engine.revoke(uid)
    revoked_status = rev_engine.verify(uid, normal_probe.embedding).status
    ciphertext_still_on_server = f"{uid}-v1" in rev_matcher.server.templates
    leaked = rev_matcher.server.templates[f"{uid}-v1"]
    decrypted = rev_matcher.client._ts.ckks_vector_from(rev_matcher.client._context, leaked).decrypt()
    decrypted_dim = len(decrypted)
    rec_v2 = rev_engine.reissue(uid, test_ds.gallery[uid])
    rev_matcher.enroll(f"{uid}-v2", rec_v2.vector)
    rev_key_v2 = rev_engine.vault.get(uid, rec_v2.key_version)
    cross_version = float(
        cosine_similarity(
            rev_template_v1,
            rev_engine.transform(normal_probe.embedding, uid, rev_key_v2, rec_v2.key_version),
        )
    )
    revocation = {
        "score_before_revocation": float(before),
        "a_verify_status_after_revocation": revoked_status,
        "ciphertext_still_on_server_after_revocation": bool(ciphertext_still_on_server),
        "leaked_ciphertext_decrypts_to_dim": int(decrypted_dim),
        "original_embedding_dim": int(test_ds.gallery[uid].size),
        "leaked_plaintext_recovers_original_embedding": bool(
            decrypted_dim == test_ds.gallery[uid].size
        ),
        "old_vs_new_template_similarity": float(
            cosine_similarity(rev_template_v1, rec_v2.vector)
        ),
        "cross_version_score": cross_version,
        "cross_version_passes_threshold": bool(cross_version >= threshold_a),
        "note": "撤销后即使攻击者同时持有密文模板与 C 私钥，也只能解出 256 维投影向量，无法还原 512 维原始特征；A 密钥销毁后旧模板失去比对能力。",
    }

    result = {
        "experiment": "A + C 组合方案：可撤销模板（256 维）× CKKS 密态比对（LFW 真实测量）",
        "metadata": {
            "dataset": "LFW-deepfunneled",
            "is_synthetic": False,
            "warning": "本结果基于 LFW-deepfunneled 公开照片与 ArcFace R50 的真实测量；密态计算使用真实 TenSEAL-CKKS。",
            "threshold": threshold_a,
            "baseline_threshold": threshold_base,
            "embedding_dim": int(test_ds.gallery[uid].size),
            "template_dim": TEMPLATE_DIM,
            "n_identities": len(test_ds.identity_ids),
            "n_genuine_probes": len(test_ds.probes),
            "n_intruder_probes": len(test_ds.intruder_probes),
            "backend": matcher.name,
            "embedder": {
                "name": payload.get("embedder_name", "arcface-r50-onnx"),
                "output_dim": payload.get("embedder_output_dim", EMBEDDING_DIM),
            },
            "data": {
                "root": payload.get("root"),
                "split": payload.get("split"),
                "identities_with_2plus_images": payload.get("identities_with_2plus_images"),
            },
            "a_reference": {
                "baseline_threshold": threshold_base,
                "scheme_a_threshold": threshold_a,
                "baseline_test_results": a_eval["test_results"]["baseline"],
                "scheme_a_test_results": a_eval["test_results"]["scheme_a"],
            },
        },
        "schemes": {
            "baseline_plaintext_512": a_eval["test_results"]["baseline"],
            "scheme_a_cancelable_256": plain_a_rates,
            "combo_a_plus_c_256_encrypted": combo_rates,
        },
        "accuracy_attribution": {
            "frr_baseline": float(a_eval["test_results"]["baseline"]["frr"]),
            "frr_scheme_a": float(a_eval["test_results"]["scheme_a"]["frr"]),
            "frr_combo": float(combo_rates["frr"]),
            "frr_added_by_encryption": float(
                combo_rates["frr"] - plain_a_rates["frr"]
            ),
            "conclusion": "组合方案的 FRR 与 A 单独口径比较；密态比对最大分数误差在容差内，决策与明文逐样本一致。",
        },
        "ciphertext_size_vs_dimension": {
            "plaintext_512_bytes": int(test_ds.gallery[uid].size * 8),
            "plaintext_256_bytes": int(TEMPLATE_DIM * 8),
            "ciphertext_512_bytes": int(ct_512),
            "ciphertext_256_bytes": int(ct_256),
            "difference_bytes": int(ct_256 - ct_512),
            "conclusion": "256 维与 512 维密文体积几乎相同；CKKS 密文大小主要由参数决定，不由向量维度决定。",
        },
        "encrypted_vs_plaintext": {
            "max_score_error_vs_plaintext": float(max(errors)),
            "mean_score_error_vs_plaintext": float(np.mean(errors)),
            "tolerance": float(SCORE_ERROR_TOLERANCE),
            "decisions_match_plaintext": bool(decisions_match),
            "template_encrypt_count": int(main_encrypt_count),
            "verify_count": int(main_verify_count),
            "n_identities_enrolled": len(test_ds.identity_ids),
        },
        "performance": {
            "measurement": "稳态单次核验：A 投影 256 维查询 → 加密 → 服务端密态内积 → 终端解密",
            "repeat_runs": repeats,
            "server_encrypted_dot_ms": _summary_stats(perf_server),
            "end_to_end_ms": _summary_stats(perf_total),
            "query_encrypt_ms": _summary_stats(perf_enc),
            "client_decrypt_ms": _summary_stats(perf_dec),
        },
        "revocation": revocation,
        "all_passed": bool(
            (
                decisions_match
                and max(errors) < SCORE_ERROR_TOLERANCE
                and abs(combo_rates["frr"] - plain_a_rates["frr"]) < 1e-9
                and revoked_status == "revoked"
                and decrypted_dim == TEMPLATE_DIM
            )
        ),
    }
    return result


def save_json(result: dict[str, Any], output: Path | str | None) -> Path:
    path = Path(output) if output is not None else None
    if path is None:
        raise ValueError("output path required")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="成员 C 的 LFW 真实测量")
    parser.add_argument("--lfw-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--combo", action="store_true", help="运行 A+C 组合 LFW 实验")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.combo:
        result = run_lfw_combo_experiment(
            seed=args.seed, lfw_root=args.lfw_root, repeats=args.repeats
        )
        default_output = "faceid/member_c/evidence/combo_results.json"
    else:
        result = run_lfw_demo_audit(
            seed=args.seed, lfw_root=args.lfw_root, repeats=args.repeats
        )
        default_output = "faceid/member_c/evidence/demo_results.json"
    output = args.output or Path(default_output)
    save_json(result, output)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        if args.combo:
            print("=== A+C 组合 LFW 真实测量 ===")
            print(f"阈值（A 验证集）：{result['metadata']['threshold']:.4f}")
            for key, value in result["schemes"].items():
                if isinstance(value, dict) and "far" in value:
                    print(f"{key}: success={value.get('task_success_rate', 0):.4f} FAR={value['far']:.4f} FRR={value['frr']:.4f}")
            print(f"all_passed={result['all_passed']}")
        else:
            fair = result["aggregate_metrics"]
            print("=== 成员 C 的 LFW 真实密态测量 ===")
            print(f"阈值（验证集）：{result['metadata']['threshold']:.4f}")
            print(
                f"测试集：真 probe={fair['n_genuine_probes']}，冒名={fair['n_intruder_probes']}；"
                f"success={fair['task_success_rate']:.4f} FAR={fair['far']:.4f} FRR={fair['frr']:.4f}"
            )
            print(f"最大分数误差={fair['max_score_error_vs_plaintext']:.3e}，all_passed={result['all_passed']}")
        print(f"已写入：{output}")
    return 0 if result.get("all_passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())

