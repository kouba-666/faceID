"""成员 B 的独立实操演示与自检脚本。

运行：
    python -m faceid.member_b
    python -m faceid.member_b --json
    python -m faceid.member_b --output faceid/member_b/evidence/demo_results.json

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
from .fairness import evaluate_gate_verifier, evaluate_governance_checks
from .verify import GateVerifier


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
    b_genuine = verifier.verify_1to1(uid, genuine_probe.embedding)
    b_impostor = verifier.verify_1to1(uid, intruder_probe.embedding)

    # 灰区：构造相似度落在 [threshold-margin, threshold) 的样本
    gray_target = (
        threshold - 0.5 * gray_zone_margin
        if gray_zone_margin > 0.0
        else threshold - 0.01
    )
    gray_query = _gray_zone_query(verifier.templates[uid], gray_target, seed)
    gray_result = verifier.verify_1to1(uid, gray_query)

    fairness = evaluate_gate_verifier(
        verifier,
        ds.probes,
        ds.intruder_probes,
        _claimed_intruder_ids(ds.identity_ids, len(ds.intruder_probes)),
    )
    governance = evaluate_governance_checks(
        verifier, uid, genuine_probe.embedding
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
            },
        },
        "governance_audit": governance,
        "fairness_report": fairness.to_dict(),
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    return result


def _print_human_summary(result: dict[str, Any]) -> None:
    meta = result["metadata"]
    print("=== 成员 B 实操演示：1:1 声明式核验 + 同等替代通道 ===")
    print(f"数据：{meta['dataset']}（合成演示，仅验证流程与代码）")
    print(f"统一阈值：{meta['threshold']:.2f} ｜ 灰区宽度：{meta['gray_zone_margin']:.2f}")
    print()

    genuine = result["scenario_results"]["genuine_query"]
    intr = result["scenario_results"]["impostor_query"]
    gray = result["scenario_results"]["gray_zone_query"]

    print("[1] 真人正常样本：原方案 1:N vs 方案 B 1:1")
    print(
        f"  原方案：预测={genuine['baseline_1toN']['predicted_user_id']} "
        f"score={genuine['baseline_1toN']['top_score']:.3f} "
        f"accepted={genuine['baseline_1toN']['accepted']}"
    )
    print(
        f"  方案 B：claimed={genuine['claimed_user_id']} "
        f"score={genuine['scheme_b_1to1']['score']:.3f} "
        f"route={genuine['scheme_b_1to1']['route']} granted={genuine['scheme_b_1to1']['granted']}"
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
    print()

    print("[4] 治理自检：")
    checks = result["governance_audit"]["checks"]
    labels = {
        "face_1to1_granted": "正常 1:1 可放行",
        "refusal_uses_alternative": "拒绝刷脸走替代通道",
        "manual_alternative_supported": "人工替代通道可用",
        "equal_access_without_extra_steps": "替代通道不增加流程步骤",
        "invalid_alternative_credential_denied": "无效替代凭证被拒绝",
        "purpose_expansion_blocked": "目的外调用（如考勤）被阻断",
    }
    for key, value in checks.items():
        print(f"  [{'PASS' if value else 'FAIL'}] {labels.get(key, key)}")
    print()

    fair = result["fairness_report"]
    overall = fair["overall"]
    print("[5] 统一指标（合成数据）：")
    print(
        f"  success={overall['task_success_rate']:.3f} "
        f"FAR={overall['far']:.3f} FRR={overall['frr']:.3f} "
        f"max_group_frr_gap={fair['max_group_frr_gap']:.3f}"
    )
    print(f"  route_counts={fair['route_counts']}")
    print(f"  总体检查：{'全部通过' if result['all_passed'] else '存在失败项'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="成员 B 方案演示与自检")
    parser.add_argument("--json", action="store_true", help="只输出 JSON")
    parser.add_argument("--output", type=Path, help="可选：把 JSON 结果写入文件")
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
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _print_human_summary(result)
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


