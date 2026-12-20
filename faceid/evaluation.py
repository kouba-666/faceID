"""统一比较：原方案、方案 A、方案 B、方案 C 使用同一批合成数据与阈值。

本脚本当前产出的是“框架冒烟测试/演示数据”的结果，不能冒充真实 LFW
或真实模型实验结果。成员 A 接入真实公开数据与模型后，只需保持
DemoDataset 的接口（gallery/probes/intruder_probes），本文件即可复用。
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import time
from typing import Any

import numpy as np

from .baseline import BaselineMatcher
from .config import DEFAULT_THRESHOLD, DEMO_SEED
from .demo_data import DemoDataset, Probe, build_demo_dataset
from .member_a import CancelableTemplateEngine
from .member_b import GateVerifier
from .member_c import get_matcher
from .metrics import auc_score, binary_rates
from .similarity import cosine_similarity


def _condition_failures(
    probes: tuple[Probe, ...],
    accepted_flags: list[bool],
) -> dict[str, float]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for probe, accepted in zip(probes, accepted_flags):
        buckets[probe.condition].append(0.0 if accepted else 1.0)
    return {condition: float(np.mean(values)) for condition, values in buckets.items()}


def _fairness_summary(failures: dict[str, float]) -> dict[str, float]:
    normal = failures.get("normal", 0.0)
    low = failures.get("low_quality", 0.0)
    return {
        "normal_frr": normal,
        "low_quality_frr": low,
        "frr_gap": abs(low - normal),
    }


def _claimed_intruder_ids(ds: DemoDataset) -> list[str]:
    n = len(ds.identity_ids)
    return [ds.identity_ids[i % n] for i in range(len(ds.intruder_probes))]


def _evaluate_baseline(ds: DemoDataset, threshold: float) -> dict[str, Any]:
    matcher = BaselineMatcher(threshold=threshold)
    for uid, emb in ds.gallery.items():
        matcher.enroll(uid, emb)

    latencies: list[float] = []
    genuine_scores: list[float] = []
    accepted_flags: list[bool] = []
    rank1_hits = 0

    for probe in ds.probes:
        t0 = time.perf_counter()
        result = matcher.identify(probe.embedding)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        true_score = next(score for uid, score in result.ranking if uid == probe.user_id)
        genuine_scores.append(true_score)
        success = result.predicted_user_id == probe.user_id and result.accepted
        accepted_flags.append(success)
        rank1_hits += int(result.predicted_user_id == probe.user_id)

    intruder_scores: list[float] = []
    intruder_accepted: list[bool] = []
    for probe in ds.intruder_probes:
        t0 = time.perf_counter()
        result = matcher.identify(probe.embedding)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        intruder_scores.append(result.top_score)
        intruder_accepted.append(result.accepted)

    rates = binary_rates(genuine_scores, intruder_scores, threshold)
    fairness = _fairness_summary(_condition_failures(ds.probes, accepted_flags))
    template_bytes = int(np.mean([v.nbytes for v in matcher.templates.values()]))

    return {
        "label": "原方案：1:N 明文识别",
        "task_effect": {
            "task_success_rate": float(rates["accuracy"]),
            "balanced_accuracy": float(rates["balanced_accuracy"]),
            "far": float(np.mean(intruder_accepted)),
            "frr": float(1.0 - np.mean(accepted_flags)),
            "rank1_accuracy": rank1_hits / len(ds.probes),
        },
        "privacy": {
            "raw_enrollment_stored": True,
            "server_sees_plaintext_template": True,
            "revocable_by_key_destroy": False,
            "identification_scope": "1:N（全校检索）",
        },
        "fairness": fairness,
        "cost": {
            "avg_latency_ms": float(np.mean(latencies)),
            "template_bytes": template_bytes,
            "operation": "一次 1:N 全库比较",
        },
    }


def _evaluate_scheme_a(ds: DemoDataset, threshold: float) -> dict[str, Any]:
    engine = CancelableTemplateEngine(threshold=threshold, deterministic_key_seed=b"exp5-demo-eval-v1")
    for uid, emb in ds.gallery.items():
        engine.enroll(uid, emb)

    latencies: list[float] = []
    genuine_scores: list[float] = []
    accepted_flags: list[bool] = []

    for probe in ds.probes:
        t0 = time.perf_counter()
        result = engine.verify(probe.user_id, probe.embedding)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        genuine_scores.append(float(result.score) if result.score is not None else -1.0)
        accepted_flags.append(result.accepted)

    impostor_scores: list[float] = []
    impostor_accepted: list[bool] = []
    for claimed_uid, probe in zip(_claimed_intruder_ids(ds), ds.intruder_probes):
        t0 = time.perf_counter()
        result = engine.verify(claimed_uid, probe.embedding)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        impostor_scores.append(float(result.score) if result.score is not None else -1.0)
        impostor_accepted.append(result.accepted)

    rates = binary_rates(genuine_scores, impostor_scores, threshold)
    fairness = _fairness_summary(_condition_failures(ds.probes, accepted_flags))

    # 可撤销/密钥销毁验证
    test_uid = ds.identity_ids[0]
    test_probe = next(p for p in ds.probes if p.user_id == test_uid)
    before_revoke = engine.verify(test_uid, test_probe.embedding)
    revoked = engine.revoke(test_uid)
    after_revoke = engine.verify(test_uid, test_probe.embedding)
    reissued_record = engine.reissue(test_uid, ds.gallery[test_uid])
    after_reissue = engine.verify(test_uid, test_probe.embedding)

    # 同一原始样本使用两把独立随机密钥，验证变换后模板不可直接关联
    key_a = bytes([7]) * 32
    key_b = bytes([19]) * 32
    t_a = engine.transform(ds.gallery[test_uid], "link-test", key_a, 1)
    t_b = engine.transform(ds.gallery[test_uid], "link-test", key_b, 1)
    cross_key_similarity = abs(cosine_similarity(t_a, t_b))

    template_bytes = int(np.mean([r.vector.nbytes for r in engine.templates.values()]))
    key = engine.vault.get(test_uid, reissued_record.key_version)

    return {
        "label": "方案 A：可撤销模板 + 密钥销毁",
        "task_effect": {
            "task_success_rate": float(rates["accuracy"]),
            "balanced_accuracy": float(rates["balanced_accuracy"]),
            "far": float(rates["far"]),
            "frr": float(rates["frr"]),
            "rank1_accuracy": None,
        },
        "privacy": {
            "raw_enrollment_stored": False,
            "server_sees_plaintext_template": False,
            "revocable_by_key_destroy": True,
            "revocation_verified": bool(
                revoked
                and before_revoke.accepted
                and not after_revoke.accepted
                and after_revoke.status == "revoked"
                and after_reissue.accepted
            ),
            "archived_backup_template_count": engine.archived_template_count(test_uid),
            "cross_key_similarity_abs": float(cross_key_similarity),
        },
        "fairness": fairness,
        "cost": {
            "avg_latency_ms": float(np.mean(latencies)),
            "template_bytes": template_bytes,
            "key_bytes": len(key),
            "operation": "每个候选身份一次带密钥投影 + 相似度",
        },
    }


def _evaluate_scheme_b(ds: DemoDataset, threshold: float) -> dict[str, Any]:
    verifier = GateVerifier(ds.gallery, threshold=threshold)

    latencies: list[float] = []
    genuine_scores: list[float] = []
    accepted_flags: list[bool] = []
    for probe in ds.probes:
        t0 = time.perf_counter()
        result = verifier.verify_1to1(probe.user_id, probe.embedding)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        genuine_scores.append(float(result.score) if result.score is not None else -1.0)
        accepted_flags.append(result.granted)

    impostor_scores: list[float] = []
    impostor_accepted: list[bool] = []
    for claimed_uid, probe in zip(_claimed_intruder_ids(ds), ds.intruder_probes):
        t0 = time.perf_counter()
        result = verifier.verify_1to1(claimed_uid, probe.embedding)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        impostor_scores.append(float(result.score) if result.score is not None else -1.0)
        impostor_accepted.append(result.granted)

    rates = binary_rates(genuine_scores, impostor_scores, threshold)
    fairness = _fairness_summary(_condition_failures(ds.probes, accepted_flags))

    refusal = verifier.attempt(
        ds.identity_ids[0], ds.gallery[ds.identity_ids[0]], allow_face=False
    )
    alternative = verifier.alternative_access(ds.identity_ids[0])
    template_bytes = int(np.mean([v.nbytes for v in verifier.templates.values()]))

    return {
        "label": "方案 B：1:1 声明式核验 + 替代通道",
        "task_effect": {
            "task_success_rate": float(rates["accuracy"]),
            "balanced_accuracy": float(rates["balanced_accuracy"]),
            "far": float(rates["far"]),
            "frr": float(rates["frr"]),
            "rank1_accuracy": None,
        },
        "privacy": {
            "raw_enrollment_stored": True,
            "server_sees_plaintext_template": True,
            "revocable_by_key_destroy": False,
            "identification_scope": "1:1（只核验声明身份）",
            "alternative_channel_verified": bool(
                refusal.granted
                and refusal.route == "card_or_manual"
                and alternative.granted
            ),
        },
        "fairness": fairness,
        "cost": {
            "avg_latency_ms": float(np.mean(latencies)),
            "template_bytes": template_bytes,
            "operation": "一次 1:1 比对；需要校园卡/二维码声明身份",
        },
    }


def _evaluate_scheme_c(
    ds: DemoDataset,
    threshold: float,
    matcher: Any | None = None,
) -> dict[str, Any]:
    matcher = matcher or get_matcher()

    genuine_scores: list[float] = []
    accepted_flags: list[bool] = []
    server_times: list[float] = []
    total_times: list[float] = []
    artifact_sizes: list[int] = []
    score_errors: list[float] = []
    preview = b""

    for probe in ds.probes:
        ref_template = ds.gallery[probe.user_id]
        artifact = matcher.compare(ref_template, probe.embedding)
        genuine_scores.append(artifact.score)
        accepted_flags.append(artifact.score >= threshold)
        server_times.append(artifact.server_ms)
        total_times.append(artifact.total_ms)
        artifact_sizes.append(artifact.artifact_bytes)
        score_errors.append(abs(artifact.score - cosine_similarity(ref_template, probe.embedding)))
        preview = preview or artifact.preview_bytes

    impostor_scores: list[float] = []
    impostor_accepted: list[bool] = []
    for claimed_uid, probe in zip(_claimed_intruder_ids(ds), ds.intruder_probes):
        artifact = matcher.compare(ds.gallery[claimed_uid], probe.embedding)
        impostor_scores.append(artifact.score)
        impostor_accepted.append(artifact.score >= threshold)
        server_times.append(artifact.server_ms)
        total_times.append(artifact.total_ms)
        artifact_sizes.append(artifact.artifact_bytes)

    rates = binary_rates(genuine_scores, impostor_scores, threshold)
    fairness = _fairness_summary(_condition_failures(ds.probes, accepted_flags))

    return {
        "label": "方案 C：CKKS 密态相似度",
        "task_effect": {
            "task_success_rate": float(rates["accuracy"]),
            "balanced_accuracy": float(rates["balanced_accuracy"]),
            "far": float(rates["far"]),
            "frr": float(rates["frr"]),
            "rank1_accuracy": None,
            "max_score_error_vs_plaintext": float(max(score_errors)),
            "auc": auc_score(genuine_scores, impostor_scores),
        },
        "privacy": {
            "raw_enrollment_stored": not matcher.is_secure,
            "server_sees_plaintext_template": not matcher.is_secure,
            "revocable_by_key_destroy": False,
            "real_encryption_evidence": bool(matcher.is_secure),
            "backend": matcher.name,
            "note": (
                "真实 CKKS 密态计算"
                if matcher.is_secure
                else "当前为本地模拟视图（明文计算），安装 TenSEAL 后重新评测才可作为隐私证据"
            ),
        },
        "fairness": fairness,
        "cost": {
            "avg_latency_ms": float(np.mean(server_times)),
            "total_roundtrip_ms": float(np.mean(total_times)),
            "template_bytes": int(np.mean(artifact_sizes)),
            # 降级时不能沿用密态流程的描述，否则模拟器结果会被误读为加密证据
            "operation": (
                "客户端加密 + 服务端密文内积 + 客户端/闸机解密"
                if matcher.is_secure
                else "本地明文余弦（模拟器降级，未发生任何加密）"
            ),
        },
        # 模拟器的 preview 是随机外观字节，不是密文；降级时不写入以免被当成密文样本
        "preview_hex": preview.hex() if matcher.is_secure else "",
    }


def evaluate_all(
    seed: int = DEMO_SEED,
    threshold: float = DEFAULT_THRESHOLD,
    include_encrypted: bool = True,
) -> dict[str, Any]:
    ds = build_demo_dataset(seed=seed)
    schemes: dict[str, Any] = {
        "baseline": _evaluate_baseline(ds, threshold),
        "scheme_a": _evaluate_scheme_a(ds, threshold),
        "scheme_b": _evaluate_scheme_b(ds, threshold),
    }
    if include_encrypted:
        schemes["scheme_c"] = _evaluate_scheme_c(ds, threshold)

    return {
        "metadata": {
            "project": "EXP5 T1 校园人脸识别门禁系统",
            "dataset": "synthetic-demo-embeddings",
            "is_synthetic": True,
            "warning": "合成演示数据仅用于验证框架和指标口径，不可作为正式实验结论。",
            "seed": seed,
            "threshold": threshold,
            "n_identities": len(ds.identity_ids),
            "n_genuine_probes": len(ds.probes),
            "n_intruder_probes": len(ds.intruder_probes),
        },
        "schemes": schemes,
    }


def save_evaluation(result: dict[str, Any], path: str | Path) -> Path:
    import json

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


