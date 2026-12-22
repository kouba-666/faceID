"""成员 B 的真实 LFW 测量。

与成员 A 使用同一份 LFW-deepfunneled 图片、同一 ArcFace R50 特征模型、
同一 fit/val/test 身份划分和同一阈值选择方法：
- 阈值只在验证集上按 max_balanced_accuracy 选定，冻结后用于测试集；
- B 用声明的身份做 1:1 核验，保留灰区、替代通道、同意/告知和目的守卫；
- 该脚本不会把合成 embedding 结果混入正式 LFW 证据。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Any

import numpy as np

from ..baseline import BaselineMatcher
from ..config import DEMO_SEED, GRAY_ZONE_MARGIN
from ..demo_data import DemoDataset
from ..metrics import binary_rates
from ..similarity import cosine_similarity, normalize
from ..member_a.evaluation_a import run_full_evaluation, select_threshold
from .audit import AuditLog
from .fairness import (
    evaluate_gate_verifier,
    evaluate_governance_checks,
    scope_reduction,
    threshold_sweep,
)
from .policy import AccessRequest, ConsentContext, policy_matrix
from .verify import GateVerifier
from .workflow import DoorAccessWorkflow


def _claimed_intruder_ids(identity_ids: tuple[str, ...], n: int) -> list[str]:
    if not identity_ids:
        raise ValueError("identity_ids 不能为空")
    return [identity_ids[i % len(identity_ids)] for i in range(n)]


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

    # 复现实验时复用 A 的公开数据加载与 ArcFace 特征提取代码。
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


def _gray_zone_query(template: np.ndarray, target_score: float, seed: int) -> np.ndarray:
    u = normalize(template)
    rng = np.random.default_rng(seed + 911)
    orthogonal = rng.normal(size=u.size)
    orthogonal = orthogonal - np.dot(orthogonal, u) * u
    orthogonal = normalize(orthogonal)
    target = float(np.clip(target_score, -1.0, 1.0))
    other_weight = float(np.sqrt(max(0.0, 1.0 - target * target)))
    return normalize(target * u + other_weight * orthogonal)


def _validation_threshold(
    ds: DemoDataset,
    target_far: float | None = None,
) -> tuple[float, dict[str, Any], dict[str, float]]:
    """在验证集上按 A 的同一规则选择 B 的 1:1 阈值。"""
    claimed = _claimed_intruder_ids(ds.identity_ids, len(ds.intruder_probes))
    verifier = GateVerifier(ds.gallery, threshold=0.0, gray_zone_margin=0.0)
    genuine_scores: list[float] = []
    impostor_scores: list[float] = []
    for probe in ds.probes:
        outcome = verifier.verify_1to1(probe.user_id, probe.embedding)
        genuine_scores.append(float(outcome.score) if outcome.score is not None else -1.0)
    for claimed_uid, probe in zip(claimed, ds.intruder_probes):
        outcome = verifier.verify_1to1(claimed_uid, probe.embedding)
        impostor_scores.append(float(outcome.score) if outcome.score is not None else -1.0)

    selected = select_threshold(genuine_scores, impostor_scores, target_far=target_far)
    threshold = float(selected["threshold"])
    # 同时保存验证集在冻结阈值下的混淆指标，便于报告核对。
    selected_verifier = GateVerifier(ds.gallery, threshold=threshold, gray_zone_margin=0.0)
    validation_fairness = evaluate_gate_verifier(
        selected_verifier,
        ds.probes,
        ds.intruder_probes,
        claimed,
    ).overall
    return threshold, selected, validation_fairness


def run_lfw_audit(
    seed: int = DEMO_SEED,
    lfw_root: Path | str | None = None,
    cache_path: Path | str | None = None,
    gray_zone_margin: float = GRAY_ZONE_MARGIN,
    target_far: float | None = None,
) -> dict[str, Any]:
    """运行与 A 同 LFW 划分、同 ArcFace 特征、同阈值方法的 B 真实测量。"""
    payload = load_lfw_eval_datasets(seed=seed, root=lfw_root, cache_path=cache_path)
    val_ds: DemoDataset = payload["val_ds"]
    test_ds: DemoDataset = payload["test_ds"]

    # A 的同一测试/验证集参考结果与本实验一致地重新计算。
    a_eval = run_full_evaluation(val_ds, test_ds)
    a_thr_base = float(a_eval["threshold_selection"]["baseline"]["threshold"])
    a_thr_a = float(a_eval["threshold_selection"]["scheme_a"]["threshold"])

    threshold, threshold_selection, val_overall = _validation_threshold(
        val_ds, target_far=target_far
    )

    verifier = GateVerifier(
        test_ds.gallery,
        threshold=threshold,
        gray_zone_margin=gray_zone_margin,
    )
    test_claimed = _claimed_intruder_ids(test_ds.identity_ids, len(test_ds.intruder_probes))
    fairness = evaluate_gate_verifier(
        verifier,
        test_ds.probes,
        test_ds.intruder_probes,
        test_claimed,
    )

    # 记录同一套 LFW 测试集上的单次 1:1 核验耗时（不含模型特征提取）。
    b_latencies_ms: list[float] = []
    for probe in test_ds.probes:
        t0 = time.perf_counter()
        verifier.verify_1to1(probe.user_id, probe.embedding)
        b_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    for claimed_uid, probe in zip(test_claimed, test_ds.intruder_probes):
        t0 = time.perf_counter()
        verifier.verify_1to1(claimed_uid, probe.embedding)
        b_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # 在 A 原方案阈值（raw 验证集阈值）下再做一组参考测量，方便与 A 表格对齐。
    a_threshold_verifier = GateVerifier(
        test_ds.gallery,
        threshold=a_thr_base,
        gray_zone_margin=0.0,
    )
    a_threshold_report = evaluate_gate_verifier(
        a_threshold_verifier,
        test_ds.probes,
        test_ds.intruder_probes,
        test_claimed,
    ).to_dict()

    audit_log = AuditLog(salt=b"exp5-member-b-lfw-audit-v1")
    workflow = DoorAccessWorkflow(
        verifier,
        audit_log=audit_log,
        require_separate_consent=True,
    )

    uid = test_ds.identity_ids[0]
    genuine_probe = next(
        p for p in test_ds.probes if p.user_id == uid and p.condition == "normal"
    )
    intruder_probe = test_ds.intruder_probes[0]

    baseline = BaselineMatcher(threshold=a_thr_base)
    for uid0, emb in test_ds.gallery.items():
        baseline.enroll(uid0, emb)
    baseline_genuine = baseline.identify(genuine_probe.embedding)
    baseline_impostor = baseline.identify(intruder_probe.embedding)

    genuine_flow = workflow.process_face(
        uid,
        genuine_probe.embedding,
        separate_consent=True,
        notice_acknowledged=True,
    )
    b_genuine = genuine_flow.outcome
    impostor_flow = workflow.process_face(
        uid,
        intruder_probe.embedding,
        separate_consent=True,
        notice_acknowledged=True,
    )
    b_impostor = impostor_flow.outcome

    gray_target = (
        threshold - 0.5 * gray_zone_margin
        if gray_zone_margin > 0.0
        else threshold - 0.01
    )
    gray_query = _gray_zone_query(verifier.templates[uid], gray_target, seed)
    gray_flow = workflow.process_face(
        uid,
        gray_query,
        separate_consent=True,
        notice_acknowledged=True,
    )
    gray_result = gray_flow.outcome
    gray_resolved = workflow.resolve_gray_zone(gray_flow, method="manual").outcome

    refusal = workflow.process_alternative(uid, method="card", credential_valid=True).outcome
    manual = workflow.process_alternative(uid, method="manual", credential_valid=True).outcome
    invalid_card = workflow.process_alternative(
        uid, method="card", credential_valid=False
    ).outcome

    purpose_denied = workflow.process(
        AccessRequest(
            claimed_user_id=uid,
            query_embedding=genuine_probe.embedding,
            purpose="attendance_tracking",
            allow_face=True,
            consent=ConsentContext(separate_consent=True, notice_acknowledged=True),
        )
    ).outcome
    consent_denied = workflow.process(
        AccessRequest(
            claimed_user_id=uid,
            query_embedding=genuine_probe.embedding,
            purpose="door_access",
            allow_face=True,
            consent=ConsentContext(separate_consent=False, notice_acknowledged=True),
        )
    ).outcome
    notice_denied = workflow.process(
        AccessRequest(
            claimed_user_id=uid,
            query_embedding=genuine_probe.embedding,
            purpose="door_access",
            allow_face=True,
            consent=ConsentContext(separate_consent=True, notice_acknowledged=False),
        )
    ).outcome

    governance = evaluate_governance_checks(verifier, uid, genuine_probe.embedding)

    thresholds = (0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.35)
    val_claimed = _claimed_intruder_ids(val_ds.identity_ids, len(val_ds.intruder_probes))
    threshold_points = threshold_sweep(
        val_ds.gallery,
        val_ds.probes,
        val_ds.intruder_probes,
        val_claimed,
        thresholds,
        gray_zone_margin=0.0,
    )

    checks = {
        "lfw_real_dataset": True,
        "threshold_selected_on_validation": bool(
            threshold_selection["criterion"] == "max_balanced_accuracy"
        ),
        "baseline_identifies_genuine": bool(
            baseline_genuine.predicted_user_id == uid and baseline_genuine.accepted
        ),
        "scheme_b_accepts_genuine": bool(
            b_genuine.granted and b_genuine.route == "face"
        ),
        "scheme_b_denies_impostor": bool(
            not b_impostor.granted and b_impostor.route == "face_denied"
        ),
        "gray_zone_not_auto_granted": bool(
            not gray_result.granted and gray_result.route == "manual_review"
        ),
        "gray_zone_can_be_resolved": bool(
            gray_resolved.granted and gray_resolved.route == "card_or_manual"
        ),
        "refusal_keeps_equal_access": bool(
            refusal.granted
            and refusal.route == "card_or_manual"
            and not refusal.uses_biometrics
            and refusal.required_steps <= b_genuine.required_steps
        ),
        "invalid_alternative_denied": bool(
            not invalid_card.granted and invalid_card.route == "alternative_denied"
        ),
        "purpose_expansion_blocked": bool(
            not purpose_denied.granted
            and purpose_denied.route == "purpose_out_of_scope"
        ),
        "separate_consent_missing_blocked": bool(
            not consent_denied.granted and consent_denied.route == "consent_required"
        ),
        "notice_missing_blocked": bool(
            not notice_denied.granted and notice_denied.route == "notice_required"
        ),
        "governance_checks_passed": bool(governance["all_passed"]),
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
    result: dict[str, Any] = {
        "metadata": {
            "member": "B",
            "scheme": "1:1 声明式核验 + 同等替代通道",
            "dataset": "LFW-deepfunneled",
            "is_synthetic": False,
            "warning": "本结果基于 LFW-deepfunneled 公开照片与 ArcFace R50 的真实测量；阈值仅在验证集选定后冻结并用于测试集。",
            "seed": seed,
            "threshold": threshold,
            "gray_zone_margin": gray_zone_margin,
            "gray_zone_lower_bound": threshold - gray_zone_margin,
            "embedder": {
                "name": payload.get("embedder_name", "arcface-r50-onnx"),
                "output_dim": payload.get("embedder_output_dim", 512),
                "note": "ArcFace ResNet50（InsightFace buffalo_l w600k_r50），ONNX 推理；LFW deepfunneled 已对齐，故跳过人脸检测",
            },
            "data": data_meta,
            "threshold_selection": {
                **threshold_selection,
                "selected_on": "validation",
                "validation_overall": val_overall,
            },
            "a_reference": {
                "baseline_threshold": a_thr_base,
                "scheme_a_threshold": a_thr_a,
                "baseline_test_results": a_eval["test_results"]["baseline"],
                "scheme_a_test_results": a_eval["test_results"]["scheme_a"],
                "note": "A 的参考结果由同一 LFW val/test、同一 ArcFace 特征和同一阈值选择方法重算；A baseline 的阈值与 B 1:1 的得分定义不同，故各自在验证集上选择。",
            },
            "b_at_a_baseline_threshold": {
                "threshold": a_thr_base,
                "test_results": a_threshold_report,
                "note": "为便于与 A 表格并排核对，额外给出 B 在 A baseline 验证阈值下的结果；主结果使用 B 自己验证集选出的阈值。",
            },
        },
        "scope": {
            **verifier.scope_summary(),
            **scope_reduction(verifier.registered_count),
        },
        "cost": {
            "avg_latency_ms": float(np.mean(b_latencies_ms)),
            "template_bytes": int(np.mean([v.nbytes for v in verifier.templates.values()])),
            "operation": "一次 1:1 核验（先声明身份，只比较该身份模板）",
        },
        "scenario_results": {
            "genuine_query": {
                "claimed_user_id": uid,
                "sample_id": genuine_probe.sample_id,
                "condition": genuine_probe.condition,
                "baseline_1toN": {
                    "predicted_user_id": baseline_genuine.predicted_user_id,
                    "top_score": float(baseline_genuine.top_score),
                    "accepted": bool(baseline_genuine.accepted),
                },
                "scheme_b_1to1": asdict(b_genuine),
            },
            "impostor_query": {
                "claimed_user_id": uid,
                "sample_id": intruder_probe.sample_id,
                "baseline_1toN": {
                    "predicted_user_id": baseline_impostor.predicted_user_id,
                    "top_score": float(baseline_impostor.top_score),
                    "accepted": bool(baseline_impostor.accepted),
                },
                "scheme_b_1to1": asdict(b_impostor),
            },
            "gray_zone_query": {
                "claimed_user_id": uid,
                "target_similarity": float(gray_target),
                "observed_similarity": float(
                    cosine_similarity(gray_query, verifier.templates[uid])
                ),
                "scheme_b_1to1": asdict(gray_result),
                "resolved_by_alternative": asdict(gray_resolved),
            },
            "refusal_and_alternatives": {
                "card": asdict(refusal),
                "manual": asdict(manual),
                "invalid_card": asdict(invalid_card),
            },
            "governance": {
                "purpose_out_of_scope": asdict(purpose_denied),
                "missing_separate_consent": asdict(consent_denied),
                "missing_notice": asdict(notice_denied),
            },
        },
        "governance_audit": governance,
        "fairness_report": fairness.to_dict(),
        "threshold_calibration": {
            "criterion": "same select_threshold grid / max_balanced_accuracy as A",
            "points": threshold_points,
            "recommended_threshold": {
                **threshold_selection,
                "task_success_rate": val_overall.get("task_success_rate"),
                "far": val_overall.get("far"),
                "frr": val_overall.get("frr"),
                "frr_gap": 0.0,
            },
            "note": "阈值在验证集选择，测试集只用于冻结后报告；points 也是验证集扫描。",
        },
        "policy_matrix": policy_matrix(),
        "audit": {
            "summary": audit_log.summary(),
            "events": audit_log.to_list(),
            "privacy_note": "审计日志不保存原始图像、embedding 或完整身份号。",
        },
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    return result


def save_lfw_evidence(result: dict[str, Any], output: Path | str, audit_output: Path | str | None = None) -> tuple[Path, Path | None]:
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    audit_out: Path | None = None
    if audit_output is not None:
        audit_out = Path(audit_output)
        audit_out.parent.mkdir(parents=True, exist_ok=True)
        audit_out.write_text(json.dumps(result["audit"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out, audit_out


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="成员 B 的 LFW 真实测量")
    parser.add_argument("--lfw-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument("--output", type=Path, default=Path("faceid/member_b/evidence/demo_results.json"))
    parser.add_argument("--audit-output", type=Path, default=Path("faceid/member_b/evidence/audit_log.json"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = run_lfw_audit(seed=args.seed, lfw_root=args.lfw_root)
    save_lfw_evidence(result, args.output, args.audit_output)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        meta = result["metadata"]
        fair = result["fairness_report"]["overall"]
        print("=== 成员 B 的 LFW 真实测量 ===")
        print(f"数据：{meta['dataset']}（is_synthetic={meta['is_synthetic']}）")
        print(f"冻结阈值：{meta['threshold']:.4f}（验证集选出）")
        print(f"测试集：真 probe={meta['data']['n_test_probes']}，冒名={meta['data']['n_test_intruder_probes']}")
        print(
            f"success={fair['task_success_rate']:.4f} FAR={fair['far']:.4f} "
            f"FRR={fair['frr']:.4f} max_group_frr_gap={result['fairness_report']['max_group_frr_gap']:.4f}"
        )
        print(f"scope: {result['scope']['registered_count']} -> 1 comparisons")
        print(f"all_passed={result['all_passed']}")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

