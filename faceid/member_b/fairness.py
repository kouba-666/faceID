"""成员 B 的公平性、阈值校准与治理自检工具。"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .verify import GateVerifier


@dataclass(frozen=True)
class FairnessReport:
    overall: dict[str, float]
    by_condition: dict[str, dict[str, float]]
    route_counts: dict[str, int]
    max_group_frr_gap: float
    normal_vs_low_quality_gap: float | None
    gray_zone_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_gate_verifier(
    verifier: GateVerifier,
    probes: Sequence[Any],
    intruder_probes: Sequence[Any],
    claimed_intruder_ids: Sequence[str],
) -> FairnessReport:
    """在统一测试集上计算 B 方案的 FAR/FRR、条件公平性差距与路由分布。

    ``probes`` 与 ``intruder_probes`` 只需具备属性：``user_id, embedding, condition``。
    正式实验由全组冻结数据后，直接传入同一份 probes 即可复用。
    """
    genuine = list(probes)
    impostors = list(intruder_probes)
    claimed_ids = list(claimed_intruder_ids)
    if not genuine:
        raise ValueError("probes 不能为空")
    if len(impostors) != len(claimed_ids):
        raise ValueError("intruder_probes 与 claimed_intruder_ids 数量必须一致")

    route_counts: Counter[str] = Counter()
    condition_scores: dict[str, list[float]] = defaultdict(list)
    condition_accepted: dict[str, int] = defaultdict(int)

    genuine_accepted = 0
    gray_zone = 0
    for probe in genuine:
        outcome = verifier.verify_1to1(probe.user_id, probe.embedding)
        route_counts[outcome.route] += 1
        score = float(outcome.score) if outcome.score is not None else -1.0
        condition_scores[probe.condition].append(score)
        if outcome.granted:
            genuine_accepted += 1
            condition_accepted[probe.condition] += 1
        if outcome.route == "manual_review":
            gray_zone += 1

    impostor_accepted = 0
    for claimed_id, probe in zip(claimed_ids, impostors):
        outcome = verifier.verify_1to1(claimed_id, probe.embedding)
        route_counts[outcome.route] += 1
        if outcome.granted:
            impostor_accepted += 1

    n_genuine = len(genuine)
    n_impostor = len(impostors)
    far = impostor_accepted / n_impostor if n_impostor else 0.0
    frr = 1.0 - genuine_accepted / n_genuine
    tar = 1.0 - frr
    balanced_accuracy = 0.5 * (tar + (1.0 - far))
    task_success_rate = (
        (genuine_accepted + (n_impostor - impostor_accepted))
        / (n_genuine + n_impostor)
        if n_impostor
        else 1.0 - frr
    )

    by_condition: dict[str, dict[str, float]] = {}
    for condition, scores in sorted(condition_scores.items()):
        n = len(scores)
        accepted = condition_accepted[condition]
        by_condition[condition] = {
            "samples": float(n),
            "accepted": float(accepted),
            "tar": float(accepted / n),
            "frr": float(1.0 - accepted / n),
            "mean_score": float(np.mean(scores)),
            "min_score": float(np.min(scores)),
        }

    frr_values = [item["frr"] for item in by_condition.values()]
    max_group_frr_gap = float(max(frr_values) - min(frr_values)) if frr_values else 0.0
    normal_gap: float | None = None
    if "normal" in by_condition and "low_quality" in by_condition:
        normal_gap = float(
            abs(by_condition["low_quality"]["frr"] - by_condition["normal"]["frr"])
        )

    return FairnessReport(
        overall={
            "task_success_rate": float(task_success_rate),
            "balanced_accuracy": float(balanced_accuracy),
            "far": float(far),
            "frr": float(frr),
            "tar": float(tar),
            "gray_zone_rate": float(gray_zone / n_genuine),
        },
        by_condition=by_condition,
        route_counts=dict(sorted(route_counts.items())),
        max_group_frr_gap=max_group_frr_gap,
        normal_vs_low_quality_gap=normal_gap,
        gray_zone_rate=float(gray_zone / n_genuine),
    )


def evaluate_governance_checks(
    verifier: GateVerifier,
    claimed_user_id: str,
    genuine_query_embedding: np.ndarray,
    *,
    forbidden_purpose: str = "attendance_tracking",
) -> dict[str, Any]:
    """验证 B 方案的关键规则是否被代码真正落实。"""
    face = verifier.verify_1to1(claimed_user_id, genuine_query_embedding)
    refusal = verifier.attempt(
        claimed_user_id, genuine_query_embedding, allow_face=False
    )
    manual = verifier.attempt(
        claimed_user_id,
        genuine_query_embedding,
        allow_face=False,
        alternative_method="manual",
    )
    invalid_card = verifier.attempt(
        claimed_user_id,
        genuine_query_embedding,
        allow_face=False,
        credential_valid=False,
    )
    purpose_denied = verifier.attempt(
        claimed_user_id,
        genuine_query_embedding,
        allow_face=True,
        purpose=forbidden_purpose,
    )
    consent_denied = verifier.attempt(
        claimed_user_id,
        genuine_query_embedding,
        require_separate_consent=True,
        separate_consent=False,
    )
    notice_denied = verifier.attempt(
        claimed_user_id,
        genuine_query_embedding,
        notice_acknowledged=False,
    )

    checks = {
        "face_1to1_granted": bool(face.granted and face.route == "face"),
        "refusal_uses_alternative": bool(
            refusal.granted
            and refusal.route == "card_or_manual"
            and refusal.uses_biometrics is False
        ),
        "manual_alternative_supported": bool(
            manual.granted and manual.route == "card_or_manual"
        ),
        "equal_access_without_extra_steps": bool(
            face.granted
            and refusal.granted
            and refusal.required_steps <= face.required_steps
        ),
        "invalid_alternative_credential_denied": bool(
            not invalid_card.granted and invalid_card.route == "alternative_denied"
        ),
        "purpose_expansion_blocked": bool(
            not purpose_denied.granted
            and purpose_denied.route == "purpose_out_of_scope"
            and purpose_denied.uses_biometrics is False
        ),
        "separate_consent_missing_blocked": bool(
            not consent_denied.granted
            and consent_denied.route == "consent_required"
            and consent_denied.uses_biometrics is False
        ),
        "notice_missing_blocked": bool(
            not notice_denied.granted
            and notice_denied.route == "notice_required"
            and notice_denied.uses_biometrics is False
        ),
    }
    outcomes = {
        "face": asdict(face),
        "refusal": asdict(refusal),
        "manual": asdict(manual),
        "invalid_card": asdict(invalid_card),
        "forbidden_purpose": asdict(purpose_denied),
        "missing_separate_consent": asdict(consent_denied),
        "missing_notice": asdict(notice_denied),
    }
    return {"checks": checks, "all_passed": all(checks.values()), "outcomes": outcomes}


def threshold_sweep(
    templates: dict[str, np.ndarray],
    probes: Sequence[Any],
    intruder_probes: Sequence[Any],
    claimed_intruder_ids: Sequence[str],
    thresholds: Sequence[float],
    *,
    gray_zone_margin: float = 0.06,
) -> list[dict[str, float]]:
    """扫过多个阈值，避免报告里把 0.68 写成没有依据的“神奇阈值”。"""
    points: list[dict[str, float]] = []
    for threshold in thresholds:
        verifier = GateVerifier(
            templates,
            threshold=float(threshold),
            gray_zone_margin=gray_zone_margin,
        )
        report = evaluate_gate_verifier(
            verifier,
            probes,
            intruder_probes,
            claimed_intruder_ids,
        )
        points.append(
            {
                "threshold": float(threshold),
                "task_success_rate": report.overall["task_success_rate"],
                "balanced_accuracy": report.overall["balanced_accuracy"],
                "far": report.overall["far"],
                "frr": report.overall["frr"],
                "tar": report.overall["tar"],
                "gray_zone_rate": report.gray_zone_rate,
                "frr_gap": report.max_group_frr_gap,
            }
        )
    return points


def choose_threshold(
    points: Sequence[dict[str, float]],
    *,
    max_far: float = 0.01,
    min_tar: float = 0.95,
) -> dict[str, float] | None:
    """在约束下选择 balanced_accuracy 最高的阈值；无可行点则返回 None。"""
    feasible = [
        point
        for point in points
        if point["far"] <= max_far and point["tar"] >= min_tar
    ]
    if not feasible:
        return None
    return max(
        feasible,
        key=lambda point: (
            point["balanced_accuracy"],
            -point["frr_gap"],
            point["threshold"],
        ),
    )


def scope_reduction(registered_count: int) -> dict[str, float | int]:
    """量化 1:N -> 1:1 的检索范围变化。"""
    if registered_count < 1:
        raise ValueError("registered_count 必须至少为 1")
    n = int(registered_count)
    return {
        "registered_count": n,
        "comparisons_in_1n": n,
        "comparisons_in_1to1": 1,
        "comparison_reduction_count": n - 1,
        "comparison_reduction_ratio": float((n - 1) / n),
    }


