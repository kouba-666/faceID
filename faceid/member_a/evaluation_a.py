"""方案 A 的阈值选定与指标评测（成员 A 主责）。

关键方法学约束
--------------
1. 阈值只在**验证集**上选，选完冻结，再去测试集上算最终指标。
   直接在测试集上挑阈值属于测试集泄露，报告里不能这么写。
2. 原方案与方案 A 用**同一批照片、同一个特征提取器、同一个阈值**，
   这样「可撤销模板的准确率代价」才是可比的。
3. 方案 A 的投影会改变相似度的分布，所以基线阈值和方案 A 阈值要各自在验证集上选，
   不能共用一个数。

为什么方案 A 会有准确率损失
---------------------------
随机投影把 512 维压到 256 维，会丢掉一部分信息（Johnson-Lindenstrauss 引理保证
相似度近似保持，但只是近似）。所以方案 A 的 FAR/FRR 通常略差于明文基线——
这个差值就是「为可撤销性付出的代价」，正是报告要如实呈现的取舍。
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from ..baseline import BaselineMatcher
from ..demo_data import DemoDataset
from ..metrics import auc_score, binary_rates
from ..similarity import cosine_similarity
from .template import CancelableTemplateEngine

# 阈值搜索网格：余弦相似度取值范围 [-1, 1]，取 0.01 步长足够精确
_THRESHOLD_GRID = np.arange(-1.0, 1.0001, 0.01)


def _claimed_intruder_ids(identity_ids: Sequence[str], n: int) -> list[str]:
    """把冒名样本轮流分配给已注册身份，模拟「冒名者声称自己是某人」。"""
    ids = list(identity_ids)
    if not ids:
        raise ValueError("identity_ids 不能为空")
    return [ids[i % len(ids)] for i in range(n)]


def _baseline_scores(
    ds: DemoDataset,
    threshold: float,
) -> dict[str, Any]:
    """原方案 1:N：返回真人/冒名得分与延迟。"""
    matcher = BaselineMatcher(threshold=threshold)
    for uid, emb in ds.gallery.items():
        matcher.enroll(uid, emb)

    latencies: list[float] = []
    genuine_scores: list[float] = []
    rank1_hits = 0
    for probe in ds.probes:
        t0 = time.perf_counter()
        result = matcher.identify(probe.embedding)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        genuine_scores.append(float(result.top_score))
        rank1_hits += int(result.predicted_user_id == probe.user_id)

    impostor_scores: list[float] = []
    impostor_scores_1to1: list[float] = []
    for claimed_uid, probe in zip(
        _claimed_intruder_ids(ds.identity_ids, len(ds.intruder_probes)),
        ds.intruder_probes,
    ):
        t0 = time.perf_counter()
        result = matcher.identify(probe.embedding)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        # 1:N 口径：对全部注册模板取最高分（N 次比较取最大）
        impostor_scores.append(float(result.top_score))
        # 1:1 口径：只与「声称的身份」比一次，用于和方案 A 公平对比
        impostor_scores_1to1.append(
            float(cosine_similarity(probe.embedding, matcher.templates[claimed_uid]))
        )

    return {
        "genuine_scores": genuine_scores,
        "impostor_scores": impostor_scores,
        "impostor_scores_1to1": impostor_scores_1to1,
        "latencies": latencies,
        "rank1_accuracy": rank1_hits / len(ds.probes) if ds.probes else 0.0,
        "template_bytes": int(
            np.mean([t.nbytes for t in matcher.templates.values()])
        ),
    }


def _scheme_a_scores(
    ds: DemoDataset,
    threshold: float,
    deterministic_key_seed: bytes | None = b"exp5-lfw-eval-v1",
) -> dict[str, Any]:
    """方案 A：注册可撤销模板，验证时用密钥投影后比对。"""
    engine = CancelableTemplateEngine(
        threshold=threshold, deterministic_key_seed=deterministic_key_seed
    )
    for uid, emb in ds.gallery.items():
        engine.enroll(uid, emb)

    latencies: list[float] = []
    genuine_scores: list[float] = []
    for probe in ds.probes:
        t0 = time.perf_counter()
        result = engine.verify(probe.user_id, probe.embedding)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        # 密钥已销毁时 score 为 None，此处记为 -1（必然被拒），保持与基线同口径
        genuine_scores.append(float(result.score) if result.score is not None else -1.0)

    impostor_scores: list[float] = []
    for claimed_uid, probe in zip(
        _claimed_intruder_ids(ds.identity_ids, len(ds.intruder_probes)),
        ds.intruder_probes,
    ):
        t0 = time.perf_counter()
        result = engine.verify(claimed_uid, probe.embedding)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        impostor_scores.append(
            float(result.score) if result.score is not None else -1.0
        )

    return {
        "genuine_scores": genuine_scores,
        "impostor_scores": impostor_scores,
        "latencies": latencies,
        "template_bytes": int(
            np.mean([r.vector.nbytes for r in engine.templates.values()])
        ),
        "key_bytes": 32,
        "engine": engine,
    }


def select_threshold(
    genuine_scores: Sequence[float],
    impostor_scores: Sequence[float],
    target_far: float | None = None,
) -> dict[str, Any]:
    """在验证集上选阈值。

    - `target_far` 为 None：选平衡准确率最高的阈值；
    - `target_far` 给定：选满足 FAR <= target_far 的最大阈值（门禁更看重不放错人）。
    """
    genuine = np.asarray(genuine_scores, dtype=float)
    impostor = np.asarray(impostor_scores, dtype=float)
    if genuine.size == 0 or impostor.size == 0:
        raise ValueError("验证集的真人和冒名得分都不能为空")

    candidates: list[dict[str, Any]] = []
    for thr in _THRESHOLD_GRID:
        rates = binary_rates(genuine, impostor, float(thr))
        candidates.append({"threshold": float(thr), **rates})

    if target_far is None:
        best = max(candidates, key=lambda c: c["balanced_accuracy"])
        criterion = "max_balanced_accuracy"
    else:
        feasible = [c for c in candidates if c["far"] <= target_far]
        if not feasible:
            best = min(candidates, key=lambda c: c["far"])
            criterion = "min_far_fallback"
        else:
            # 同样满足 FAR 约束时，取 FRR 最低的
            best = min(feasible, key=lambda c: c["frr"])
            criterion = f"far<={target_far}"

    return {
        "threshold": best["threshold"],
        "criterion": criterion,
        "val_far": best["far"],
        "val_frr": best["frr"],
        "val_balanced_accuracy": best["balanced_accuracy"],
        "val_auc": auc_score(genuine, impostor),
    }


def _condition_frr(
    ds: DemoDataset,
    genuine_scores: Sequence[float],
    threshold: float,
) -> dict[str, float]:
    """按条件统计 FRR。注意 low_quality 是清晰度代理指标，不是真实弱光标签。"""
    buckets: dict[str, list[float]] = {}
    for probe, score in zip(ds.probes, genuine_scores):
        buckets.setdefault(probe.condition, []).append(0.0 if score >= threshold else 1.0)
    result = {k: float(np.mean(v)) for k, v in buckets.items()}
    result["frr_gap"] = abs(result.get("low_quality", 0.0) - result.get("normal", 0.0))
    return result


def evaluate_on_dataset(
    ds: DemoDataset,
    threshold_baseline: float,
    threshold_scheme_a: float,
) -> dict[str, Any]:
    """在给定数据集上，用已冻结的两个阈值计算原方案与方案 A 的最终指标。"""
    base = _baseline_scores(ds, threshold_baseline)
    sch_a = _scheme_a_scores(ds, threshold_scheme_a)

    # 关键：与方案 A 对比时，基线必须用 1:1 口径的冒名得分。
    # 若用 1:N 口径（对 N 个模板取最高分），FAR 会被系统性高估，
    # 得出「方案 A 比明文基线更准」的错误结论。
    base_rates = binary_rates(
        base["genuine_scores"], base["impostor_scores_1to1"], threshold_baseline
    )
    base_rates_1toN = binary_rates(
        base["genuine_scores"], base["impostor_scores"], threshold_baseline
    )
    a_rates = binary_rates(
        sch_a["genuine_scores"], sch_a["impostor_scores"], threshold_scheme_a
    )

    engine: CancelableTemplateEngine = sch_a["engine"]

    # 可撤销性验证：撤销前通过 → 撤销后拒绝 → 重新签发后通过
    test_uid = ds.identity_ids[0]
    test_probe = next(p for p in ds.probes if p.user_id == test_uid)
    before = engine.verify(test_uid, test_probe.embedding)
    revoked = engine.revoke(test_uid)
    after = engine.verify(test_uid, test_probe.embedding)
    reissued = engine.reissue(test_uid, ds.gallery[test_uid])
    after_reissue = engine.verify(test_uid, test_probe.embedding)

    # 跨密钥不可关联：同一原始特征用两把独立密钥投影，相似度应接近 0
    key_a = bytes([7]) * 32
    key_b = bytes([19]) * 32
    t_a = engine.transform(ds.gallery[test_uid], "link-test", key_a, 1)
    t_b = engine.transform(ds.gallery[test_uid], "link-test", key_b, 1)
    cross_key_similarity = abs(cosine_similarity(t_a, t_b))

    # 旧模板与新模板的关联性：重新签发后，旧归档模板与新模板的相似度
    old_record = engine.archived[test_uid][-1]
    old_vs_new = abs(cosine_similarity(old_record.vector, reissued.vector))

    return {
        "baseline": {
            "threshold": threshold_baseline,
            "task_success_rate": base_rates["accuracy"],
            "far": base_rates["far"],
            "frr": base_rates["frr"],
            "balanced_accuracy": base_rates["balanced_accuracy"],
            "auc": auc_score(base["genuine_scores"], base["impostor_scores_1to1"]),
            "rank1_accuracy": base["rank1_accuracy"],
            "avg_latency_ms": float(np.mean(base["latencies"])),
            "template_bytes": base["template_bytes"],
            "stores_plaintext_template": True,
            "fairness": _condition_frr(ds, base["genuine_scores"], threshold_baseline),
            "impostor_scope": "1:1（与方案 A 同口径）",
            "reference_1toN": {
                "note": "1:N 口径：对全部注册模板取最高分，FAR 天然高于 1:1，仅供参考",
                "far": base_rates_1toN["far"],
                "frr": base_rates_1toN["frr"],
                "auc": auc_score(base["genuine_scores"], base["impostor_scores"]),
            },
        },
        "scheme_a": {
            "threshold": threshold_scheme_a,
            "task_success_rate": a_rates["accuracy"],
            "far": a_rates["far"],
            "frr": a_rates["frr"],
            "balanced_accuracy": a_rates["balanced_accuracy"],
            "auc": auc_score(sch_a["genuine_scores"], sch_a["impostor_scores"]),
            "avg_latency_ms": float(np.mean(sch_a["latencies"])),
            "template_bytes": sch_a["template_bytes"],
            "key_bytes": sch_a["key_bytes"],
            "stores_plaintext_template": False,
            "impostor_scope": "1:1（与基线同口径）",
            "fairness": _condition_frr(ds, sch_a["genuine_scores"], threshold_scheme_a),
            "revocation": {
                "before_revoke_accepted": bool(before.accepted),
                "before_revoke_score": before.score,
                "revoke_succeeded": bool(revoked),
                "after_revoke_accepted": bool(after.accepted),
                "after_revoke_status": after.status,
                "after_revoke_score": after.score,
                "archived_templates": engine.archived_template_count(test_uid),
                "reissued_key_version": reissued.key_version,
                "after_reissue_accepted": bool(after_reissue.accepted),
                "after_reissue_score": after_reissue.score,
                "revocation_verified": bool(
                    revoked
                    and before.accepted
                    and not after.accepted
                    and after_reissue.accepted
                ),
            },
            "unlinkability": {
                "cross_key_similarity_abs": float(cross_key_similarity),
                "old_vs_new_template_similarity_abs": float(old_vs_new),
                "note": "越接近 0 说明旧模板与新模板越不可关联",
            },
        },
    }


def run_full_evaluation(
    val_ds: DemoDataset,
    test_ds: DemoDataset,
    target_far: float | None = None,
) -> dict[str, Any]:
    """完整流程：验证集选阈值 → 冻结 → 测试集算最终指标。"""
    val_base = _baseline_scores(val_ds, threshold=0.0)
    val_a = _scheme_a_scores(val_ds, threshold=0.0)

    thr_base = select_threshold(
        val_base["genuine_scores"], val_base["impostor_scores_1to1"], target_far
    )
    thr_a = select_threshold(
        val_a["genuine_scores"], val_a["impostor_scores"], target_far
    )

    final = evaluate_on_dataset(
        test_ds, thr_base["threshold"], thr_a["threshold"]
    )

    return {
        "threshold_selection": {
            "note": "阈值只在验证集上选定，选定后冻结再用于测试集",
            "target_far": target_far,
            "baseline": thr_base,
            "scheme_a": thr_a,
        },
        "test_results": final,
    }
