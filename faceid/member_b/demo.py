"""成员 B 的一键实操演示、合规自检和证据导出。

运行：
    python -m faceid.member_b
    python -m faceid.member_b --json
    python -m faceid.member_b --output faceid/member_b/evidence/demo_results.json
    python -m faceid.member_b --audit-output faceid/member_b/evidence/audit_log.json

说明：默认使用仓库现有的合成 embedding 做工程验证，结果不能当作正式实验结论。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from ..baseline import BaselineMatcher
from ..config import DEMO_SEED, DEFAULT_THRESHOLD, GRAY_ZONE_MARGIN
from ..demo_data import Probe, build_demo_dataset
from ..similarity import cosine_similarity, normalize
from .audit import AuditLog
from .fairness import (
    choose_threshold,
    evaluate_gate_verifier,
    evaluate_governance_checks,
    scope_reduction,
    threshold_sweep,
)
from .policy import AccessRequest, ConsentContext, policy_matrix
from .verify import GateVerifier
from .workflow import DoorAccessWorkflow


def _gray_zone_query(template: np.ndarray, target_score: float, seed: int) -> np.ndarray:
    """构造与模板余弦相似度约为 target_score 的探测向量。"""
    u = normalize(template)
    rng = np.random.default_rng(seed + 911)
    orthogonal = rng.normal(size=u.size)
    orthogonal = orthogonal - np.dot(orthogonal, u) * u
    orthogonal = normalize(orthogonal)
    target = float(np.clip(target_score, -1.0, 1.0))
    other_weight = float(np.sqrt(max(0.0, 1.0 - target * target)))
    return normalize(target * u + other_weight * orthogonal)


def _claimed_intruder_ids(identity_ids: tuple[str, ...], n: int) -> list[str]:
    if not identity_ids:
        raise ValueError("identity_ids 不能为空")
    return [identity_ids[i % len(identity_ids)] for i in range(n)]


def run_demo_audit(
    seed: int = DEMO_SEED,
    threshold: float = DEFAULT_THRESHOLD,
    gray_zone_margin: float = GRAY_ZONE_MARGIN,
) -> dict[str, Any]:
    """运行成员 B 的一整套可复现演示，并返回 JSON 可序列化字典。"""
    ds = build_demo_dataset(seed=seed)
    verifier = GateVerifier(
        ds.gallery,
        threshold=threshold,
        gray_zone_margin=gray_zone_margin,
    )
    audit_log = AuditLog(salt=b"exp5-member-b-demo-audit-v1")
    workflow = DoorAccessWorkflow(
        verifier,
        audit_log=audit_log,
        require_separate_consent=True,
    )

    # 原方案基线（1:N）
    baseline = BaselineMatcher(threshold=threshold)
    for uid, embedding in ds.gallery.items():
        baseline.enroll(uid, embedding)

    uid = ds.identity_ids[0]
    genuine_probe: Probe = next(
        p for p in ds.probes if p.user_id == uid and p.condition == "normal"
    )
    intruder_probe = ds.intruder_probes[0]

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

    # 灰区：构造相似度落在 [threshold-margin, threshold) 的样本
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

    # 选择权：拒绝刷脸、人工替代、无效凭证
    refusal = workflow.process_alternative(uid, method="card", credential_valid=True).outcome
    manual = workflow.process_alternative(uid, method="manual", credential_valid=True).outcome
    invalid_card = workflow.process_alternative(uid, method="card", credential_valid=False).outcome

    # 目的限制、单独同意、告知确认
    purpose_denied = workflow.process(
        AccessRequest(
            claimed_user_id=uid,
            query_embedding=genuine_probe.embedding,
            purpose="attendance_tracking",
            allow_face=True,
            consent=ConsentContext(separate_consent=True, notice_acknowledged=True),
        )
    )
    consent_denied = workflow.process(
        AccessRequest(
            claimed_user_id=uid,
            query_embedding=genuine_probe.embedding,
            purpose="door_access",
            allow_face=True,
            consent=ConsentContext(separate_consent=False, notice_acknowledged=True),
        )
    )
    notice_denied = workflow.process(
        AccessRequest(
            claimed_user_id=uid,
            query_embedding=genuine_probe.embedding,
            purpose="door_access",
            allow_face=True,
            consent=ConsentContext(separate_consent=True, notice_acknowledged=False),
        )
    )

    fairness = evaluate_gate_verifier(
        verifier,
        ds.probes,
        ds.intruder_probes,
        _claimed_intruder_ids(ds.identity_ids, len(ds.intruder_probes)),
    )
    governance = evaluate_governance_checks(
        verifier,
        uid,
        genuine_probe.embedding,
    )

    thresholds = (0.55, 0.60, 0.65, 0.68, 0.70, 0.75, 0.80)
    threshold_points = threshold_sweep(
        ds.gallery,
        ds.probes,
        ds.intruder_probes,
        _claimed_intruder_ids(ds.identity_ids, len(ds.intruder_probes)),
        thresholds,
        gray_zone_margin=gray_zone_margin,
    )
    recommended_threshold = choose_threshold(
        threshold_points,
        max_far=0.01,
        min_tar=0.95,
    )

    checks = {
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
            not purpose_denied.outcome.granted
            and purpose_denied.outcome.route == "purpose_out_of_scope"
        ),
        "separate_consent_missing_blocked": bool(
            not consent_denied.outcome.granted
            and consent_denied.outcome.route == "consent_required"
        ),
        "notice_missing_blocked": bool(
            not notice_denied.outcome.granted
            and notice_denied.outcome.route == "notice_required"
        ),
        "governance_checks_passed": bool(governance["all_passed"]),
    }

    result: dict[str, Any] = {
        "metadata": {
            "member": "B",
            "scheme": "1:1 声明式核验 + 同等替代通道",
            "dataset": "synthetic-demo-embeddings",
            "is_synthetic": True,
            "warning": "合成演示结果仅用于验证成员 B 的流程与代码，不能作为正式实验结论。",
            "seed": seed,
            "threshold": threshold,
            "gray_zone_margin": gray_zone_margin,
            "formal_data_replacement": "把 DemoDataset 替换为 A 提供的正式 gallery/probes 后重跑",
        },
        "scope": {
            **verifier.scope_summary(),
            **scope_reduction(verifier.registered_count),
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
                "purpose_out_of_scope": asdict(purpose_denied.outcome),
                "missing_separate_consent": asdict(consent_denied.outcome),
                "missing_notice": asdict(notice_denied.outcome),
            },
        },
        "governance_audit": governance,
        "fairness_report": fairness.to_dict(),
        "threshold_calibration": {
            "constraints": {"max_far": 0.01, "min_tar": 0.95},
            "points": threshold_points,
            "recommended_threshold": recommended_threshold,
            "note": "正式报告应在验证集上选择阈值，再锁定测试集；当前点来自合成演示。",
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


def _print_human_summary(result: dict[str, Any]) -> None:
    meta = result["metadata"]
    print("=== 成员 B 一步到位演示：1:1 核验 + 替代通道 + 治理自检 ===")
    print(f"数据：{meta['dataset']}（合成演示，仅验证流程与代码）")
    print(f"统一阈值：{meta['threshold']:.2f} ｜ 灰区宽度：{meta['gray_zone_margin']:.2f}")
    print()

    genuine = result["scenario_results"]["genuine_query"]
    intr = result["scenario_results"]["impostor_query"]
    gray = result["scenario_results"]["gray_zone_query"]
    alternatives = result["scenario_results"]["refusal_and_alternatives"]
    governance_scenarios = result["scenario_results"]["governance"]

    print("[1] 真人正常样本：原方案 1:N vs 方案 B 1:1")
    print(
        f"  原方案：预测={genuine['baseline_1toN']['predicted_user_id']} "
        f"score={genuine['baseline_1toN']['top_score']:.3f} "
        f"accepted={genuine['baseline_1toN']['accepted']}"
    )
    print(
        f"  方案 B：claimed={genuine['claimed_user_id']} "
        f"score={genuine['scheme_b_1to1']['score']:.3f} "
        f"route={genuine['scheme_b_1to1']['route']} "
        f"granted={genuine['scheme_b_1to1']['granted']}"
    )
    print()

    print("[2] 冒名样本：即使声称自己是 S01，也不能通过 1:1 核验")
    print(
        f"  方案 B：score={intr['scheme_b_1to1']['score']:.3f} "
        f"route={intr['scheme_b_1to1']['route']} granted={intr['scheme_b_1to1']['granted']}"
    )
    print()

    print("[3] 低置信度灰区：不自动放行，转刷卡/人工复核")
    print(
        f"  目标分={gray['target_similarity']:.3f} 实际分={gray['observed_similarity']:.3f} "
        f"route={gray['scheme_b_1to1']['route']} granted={gray['scheme_b_1to1']['granted']}"
    )
    print(
        f"  复核后：route={gray['resolved_by_alternative']['route']} "
        f"granted={gray['resolved_by_alternative']['granted']}"
    )
    print()

    print("[4] 拒绝刷脸与替代通道：")
    print(
        f"  刷卡：route={alternatives['card']['route']} "
        f"granted={alternatives['card']['granted']} biometrics={alternatives['card']['uses_biometrics']}"
    )
    print(
        f"  人工：route={alternatives['manual']['route']} "
        f"granted={alternatives['manual']['granted']}"
    )
    print(
        f"  无效卡：route={alternatives['invalid_card']['route']} "
        f"granted={alternatives['invalid_card']['granted']}"
    )
    print()

    print("[5] 合规治理自检：")
    labels = {
        "face_1to1_granted": "正常 1:1 可放行",
        "refusal_uses_alternative": "拒绝刷脸走替代通道",
        "manual_alternative_supported": "人工替代通道可用",
        "equal_access_without_extra_steps": "替代通道不增加流程步骤",
        "invalid_alternative_credential_denied": "无效替代凭证被拒绝",
        "purpose_expansion_blocked": "目的外调用（如考勤）被阻断",
        "separate_consent_missing_blocked": "缺少单独同意被阻断",
        "notice_missing_blocked": "未确认告知被阻断",
    }
    for key, value in result["governance_audit"]["checks"].items():
        print(f"  [{'PASS' if value else 'FAIL'}] {labels.get(key, key)}")
    print(
        f"  目的外场景：{governance_scenarios['purpose_out_of_scope']['route']}；"
        f"无单独同意：{governance_scenarios['missing_separate_consent']['route']}；"
        f"无告知确认：{governance_scenarios['missing_notice']['route']}"
    )
    print()

    fair = result["fairness_report"]
    overall = fair["overall"]
    calibration = result["threshold_calibration"]
    print("[6] 统一指标（合成数据）：")
    print(
        f"  success={overall['task_success_rate']:.3f} "
        f"FAR={overall['far']:.3f} FRR={overall['frr']:.3f} "
        f"max_group_frr_gap={fair['max_group_frr_gap']:.3f}"
    )
    print(f"  route_counts={fair['route_counts']}")
    print(f"  1:N -> 1:1：{result['scope']['comparisons_in_1n']} 次比较 -> 1 次比较")
    print(f"  阈值可行点：{calibration['recommended_threshold']}")
    print(f"  审计摘要：{result['audit']['summary']}")
    print(f"  总体检查：{'全部通过' if result['all_passed'] else '存在失败项'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="成员 B 方案演示与自检")
    parser.add_argument("--json", action="store_true", help="只输出 JSON")
    parser.add_argument("--output", type=Path, help="可选：把完整结果写入 JSON 文件")
    parser.add_argument("--audit-output", type=Path, help="可选：单独导出最小化审计日志")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    result = run_demo_audit()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if not args.json:
            print(f"已写入：{args.output}")
    if args.audit_output is not None:
        audit_payload = result["audit"]
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(
            json.dumps(audit_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if not args.json:
            print(f"已写入：{args.audit_output}")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _print_human_summary(result)
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())



