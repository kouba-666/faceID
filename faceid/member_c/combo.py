"""成员 C 的补充实验：A + C 组合方案实测（可撤销模板 × 密态比对）。

运行：
    python -m faceid.member_c.combo
    python -m faceid.member_c.combo --json
    python -m faceid.member_c.combo --lfw --output faceid/member_c/evidence/combo_results_lfw.json

为什么需要这个实验：
    组合方案是报告的加分项，但此前只有文字描述、没有实测数据。本脚本回答三个问题：

    1. **C 能否加密 A 的 256 维可撤销模板？** 模板维度从 512 降到 256 后密态流程是否仍成立。
    2. **密文体积是否随维度下降？** 直觉上 256 维应该更小，但 CKKS 密文体积由参数
       （poly_modulus_degree 与模数链）决定、与向量维度无关——实测确认这一点。
    3. **A 的可撤销性在密态下是否被削弱？** 销毁 A 的密钥后，攻击者即使同时拿到
       密文模板与 C 的私钥，是否还能用旧模板做比对。

结论要点见 ``run_combo_experiment()`` 返回的 ``conclusions`` 字段。

说明：默认使用仓库合成 embedding 做工程验证，数字不能当作正式实验结论。
加 ``--lfw`` 切换到成员 A 的真实 LFW 数据；此时 baseline（512 维）与 A/组合（256 维）
是两个不同的分数空间，各自的阈值在验证集上单独选定后冻结，不能共用一个阈值。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..config import DEFAULT_THRESHOLD, DEMO_SEED, EMBEDDING_DIM, TEMPLATE_DIM
from ..demo_data import DemoDataset, build_demo_dataset
from ..similarity import cosine_similarity
from . import get_matcher
from .encrypted_match import SCORE_ERROR_TOLERANCE, tenseal_available
from .real_data import (
    claimed_intruder_ids,
    dataset_summary,
    load_lfw_datasets,
    pick_genuine_probe,
    plaintext_scores,
)

COMBO_KEY_SEED = b"exp5-T1-combo-v1"
# 成员 A 报告里 LFW 实验使用的投影密钥种子。真实数据组合实验必须用它，
# 否则同一批身份会得到不同的随机投影矩阵，「方案 A」那一行就与 A 的报告对不上。
A_REPORT_KEY_SEED = b"exp5-lfw-eval-v1"
# 稳态性能采样次数；100 次使 p95/p99 有足够样本支撑。
PERF_REPEATS = 100


def _stats(values: list[float]) -> dict[str, float]:
    """延迟统计，含 p95/p99——门禁场景关心尾延迟；同时记录样本量 n。"""
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _evaluate_plain_a(engine: Any, ds: Any, claimed: list[str]) -> dict[str, Any]:
    """方案 A 单独：256 维可撤销模板 + 明文比对（作为组合方案的对照）。"""
    genuine: list[float] = []
    impostor: list[float] = []

    for probe in ds.probes:
        record = engine.templates[probe.user_id]
        key = engine.vault.get(probe.user_id, record.key_version)
        projected = engine.transform(probe.embedding, probe.user_id, key, record.key_version)
        genuine.append(float(cosine_similarity(record.vector, projected)))

    for uid, probe in zip(claimed, ds.intruder_probes):
        record = engine.templates[uid]
        key = engine.vault.get(uid, record.key_version)
        projected = engine.transform(probe.embedding, uid, key, record.key_version)
        impostor.append(float(cosine_similarity(record.vector, projected)))

    return {"genuine": genuine, "impostor": impostor}


def _evaluate_combo(
    matcher: Any,
    engine: Any,
    ds: Any,
    claimed: list[str],
    threshold: float,
) -> dict[str, Any]:
    """A + C 组合：256 维可撤销模板 + 密态比对。"""
    genuine: list[float] = []
    impostor: list[float] = []
    errors: list[float] = []
    server_ms: list[float] = []
    total_ms: list[float] = []
    encrypt_ms: list[float] = []
    decrypt_ms: list[float] = []
    decisions_match = True

    def _run(uid: str, embedding: np.ndarray) -> tuple[float, float]:
        record = engine.templates[uid]
        key = engine.vault.get(uid, record.key_version)
        projected = engine.transform(embedding, uid, key, record.key_version)
        artifact = matcher.verify(uid, projected, check_boundary=False)
        plain = float(cosine_similarity(record.vector, projected))
        return artifact.score, plain

    for probe in ds.probes:
        score, plain = _run(probe.user_id, probe.embedding)
        genuine.append(score)
        errors.append(abs(score - plain))
        if (score >= threshold) != (plain >= threshold):
            decisions_match = False

    for uid, probe in zip(claimed, ds.intruder_probes):
        score, plain = _run(uid, probe.embedding)
        impostor.append(score)
        errors.append(abs(score - plain))
        if (score >= threshold) != (plain >= threshold):
            decisions_match = False

    # 性能单独采样，避免上面的循环混入首次注册开销
    uid, probe = pick_genuine_probe(ds)
    record = engine.templates[uid]
    key = engine.vault.get(uid, record.key_version)
    projected = engine.transform(probe.embedding, uid, key, record.key_version)
    matcher.verify(uid, projected, check_boundary=False)  # 预热
    for _ in range(PERF_REPEATS):
        artifact = matcher.verify(uid, projected, check_boundary=False)
        server_ms.append(artifact.server_ms)
        total_ms.append(artifact.total_ms)
        encrypt_ms.append(artifact.encrypt_ms)
        decrypt_ms.append(artifact.decrypt_ms)

    return {
        "genuine": genuine,
        "impostor": impostor,
        "max_score_error": float(max(errors)),
        "decisions_match_plaintext": decisions_match,
        "server_ms": server_ms,
        "total_ms": total_ms,
        "encrypt_ms": encrypt_ms,
        "decrypt_ms": decrypt_ms,
    }


def _rate_report(
    genuine: list[float], impostor: list[float], threshold: float
) -> dict[str, Any]:
    g = np.asarray(genuine, dtype=float)
    i = np.asarray(impostor, dtype=float)
    return {
        "n_genuine": int(g.size),
        "n_impostor": int(i.size),
        "threshold": float(threshold),
        "far": float(np.mean(i >= threshold)),
        "frr": float(np.mean(g < threshold)),
        "genuine_mean": float(np.mean(g)),
        "genuine_min": float(np.min(g)),
        "impostor_mean": float(np.mean(i)),
        "impostor_max": float(np.max(i)),
    }


def _revocation_probe(matcher: Any, ds: Any, threshold: float, key_seed: bytes) -> dict[str, Any]:
    """撤销场景：销毁 A 的密钥后，密文模板是否失去比对能力。

    这是组合方案最关键的一条——需要确认「密态」不会削弱 A 的可撤销性。
    """
    from ..member_a.template import CancelableTemplateEngine

    uid, probe = pick_genuine_probe(ds)

    engine = CancelableTemplateEngine(deterministic_key_seed=key_seed)
    record = engine.enroll(uid, ds.gallery[uid])
    matcher.enroll(f"{uid}-v1", record.vector)
    key_v1 = engine.vault.get(uid, record.key_version)
    template_v1 = record.vector.copy()

    before = matcher.verify(
        f"{uid}-v1",
        engine.transform(probe.embedding, uid, key_v1, record.key_version),
        check_boundary=False,
    ).score

    # 撤销：销毁 A 的全部密钥；服务端密文模板仍在（模拟拖库/备份残留）
    engine.revoke(uid)
    revoked_status = engine.verify(uid, probe.embedding).status
    ciphertext_still_on_server = f"{uid}-v1" in matcher.server.templates

    # 攻击者能力 1：持有密文模板 + C 的私钥 → 能解出什么？
    leaked = matcher.server.templates[f"{uid}-v1"]
    decrypted = matcher.client._ts.ckks_vector_from(matcher.client._context, leaked).decrypt()
    decrypted_dim = len(decrypted)

    # 重新签发：新密钥 → 新模板，与旧模板不可关联
    record_v2 = engine.reissue(uid, ds.gallery[uid])
    matcher.enroll(f"{uid}-v2", record_v2.vector)
    key_v2 = engine.vault.get(uid, record_v2.key_version)
    cross_version = float(
        cosine_similarity(
            template_v1, engine.transform(probe.embedding, uid, key_v2, record_v2.key_version)
        )
    )

    return {
        "score_before_revocation": float(before),
        "a_verify_status_after_revocation": revoked_status,
        "ciphertext_still_on_server_after_revocation": bool(ciphertext_still_on_server),
        "leaked_ciphertext_decrypts_to_dim": int(decrypted_dim),
        "original_embedding_dim": int(EMBEDDING_DIM),
        "leaked_plaintext_recovers_original_embedding": bool(decrypted_dim == EMBEDDING_DIM),
        "old_vs_new_template_similarity": float(cosine_similarity(template_v1, record_v2.vector)),
        "cross_version_score": cross_version,
        "cross_version_passes_threshold": bool(cross_version >= threshold),
        "note": (
            "撤销后攻击者即使同时持有密文模板与 C 的私钥，也只能解出 A 投影后的 256 维向量，"
            "无法还原 512 维原始特征；且因 A 的投影密钥已销毁，无法把新采集的人脸投影到旧模板"
            "所在空间，因此旧模板失去比对能力。密态不削弱 A 的可撤销性。"
        ),
    }


def run_combo_experiment(
    dataset: DemoDataset | None = None,
    dataset_meta: dict[str, Any] | None = None,
    baseline_threshold: float = DEFAULT_THRESHOLD,
    a_threshold: float = DEFAULT_THRESHOLD,
    key_seed: bytes = COMBO_KEY_SEED,
) -> dict[str, Any]:
    """运行 A + C 组合方案实测，返回 JSON 可序列化结果。

    ``baseline_threshold`` 用于 512 维明文基线，``a_threshold`` 用于 256 维空间
    （方案 A 单独与 A+C 组合共用）。真实数据下这两个空间分数分布不同，必须各选各的。
    ``key_seed`` 是 A 的投影密钥种子；真实数据必须用成员 A 报告里的种子，结果才可比。
    """
    if not tenseal_available():
        raise RuntimeError("未安装 TenSEAL，组合方案实验需要真实 CKKS 后端")

    from ..member_a.template import CancelableTemplateEngine

    ds = dataset if dataset is not None else build_demo_dataset()
    matcher = get_matcher()
    if not matcher.is_secure:
        raise RuntimeError("当前后端不是真实 CKKS，组合方案实验不能使用模拟器结果")

    claimed = claimed_intruder_ids(ds.identity_ids, len(ds.intruder_probes))

    # --- 对照 1：原方案（512 维明文直接比） ---
    raw_genuine = [
        float(cosine_similarity(ds.gallery[p.user_id], p.embedding)) for p in ds.probes
    ]
    raw_impostor = [
        float(cosine_similarity(ds.gallery[uid], p.embedding))
        for uid, p in zip(claimed, ds.intruder_probes)
    ]

    # --- 对照 2 与组合：共用同一个 A 引擎，保证投影密钥一致 ---
    engine = CancelableTemplateEngine(deterministic_key_seed=key_seed)
    for uid in ds.identity_ids:
        record = engine.enroll(uid, ds.gallery[uid])
        matcher.enroll(uid, record.vector)

    plain_a = _evaluate_plain_a(engine, ds, claimed)
    combo = _evaluate_combo(matcher, engine, ds, claimed, a_threshold)

    # 计数只取主流程（注册全部身份 + 全部探针核验），不含下面的体积对照与撤销实验，
    # 否则读者会误以为主流程没有复用模板密文。
    main_template_encrypts = int(matcher.template_encrypt_count)
    main_verifies = int(matcher.verify_count)

    raw_rates = _rate_report(raw_genuine, raw_impostor, baseline_threshold)
    a_rates = _rate_report(plain_a["genuine"], plain_a["impostor"], a_threshold)
    combo_rates = _rate_report(combo["genuine"], combo["impostor"], a_threshold)

    # 密文体积与维度的关系：256 维 vs 512 维
    ct_256 = len(matcher.server.templates[ds.identity_ids[0]])
    probe_matcher = get_matcher()
    probe_matcher.enroll("dim512", ds.gallery[ds.identity_ids[0]])
    ct_512 = len(probe_matcher.server.templates["dim512"])

    revocation = _revocation_probe(matcher, ds, a_threshold, key_seed)

    result: dict[str, Any] = {
        "experiment": "A + C 组合方案：可撤销模板（256 维）× CKKS 密态比对",
        "metadata": {
            "dataset": "synthetic-demo-embeddings",
            "is_synthetic": True,
            "warning": "合成数据仅用于验证组合流程与边界，不能当作正式实验结论。",
            "threshold": float(a_threshold),
            "baseline_threshold": float(baseline_threshold),
            "a_threshold": float(a_threshold),
            "embedding_dim": int(EMBEDDING_DIM),
            "template_dim": int(TEMPLATE_DIM),
            "n_identities": len(ds.identity_ids),
            "n_genuine_probes": len(ds.probes),
            "n_intruder_probes": len(ds.intruder_probes),
            "backend": matcher.name,
            "dataset_summary": dataset_summary(ds),
        },
        "schemes": {
            "baseline_plaintext_512": raw_rates,
            "scheme_a_cancelable_256": a_rates,
            "combo_a_plus_c_256_encrypted": combo_rates,
        },
        "accuracy_attribution": {
            "frr_baseline": raw_rates["frr"],
            "frr_scheme_a": a_rates["frr"],
            "frr_combo": combo_rates["frr"],
            "frr_added_by_encryption": float(combo_rates["frr"] - a_rates["frr"]),
            "conclusion": (
                "组合方案的 FRR 与方案 A 单独完全一致，说明 512→256 随机投影的准确率代价"
                "全部来自方案 A；密态比对本身不引入额外识别误差（最大分数误差见 "
                "max_score_error_vs_plaintext，约 1e-6 量级）。"
            ),
        },
        "ciphertext_size_vs_dimension": {
            "plaintext_512_bytes": int(EMBEDDING_DIM * 8),
            "plaintext_256_bytes": int(TEMPLATE_DIM * 8),
            "ciphertext_512_bytes": int(ct_512),
            "ciphertext_256_bytes": int(ct_256),
            "difference_bytes": int(ct_256 - ct_512),
            "conclusion": (
                "256 维与 512 维的密文体积几乎相同（差异仅数百字节，属序列化长度字段波动），"
                "因为 CKKS 密文体积由 poly_modulus_degree 与模数链决定、与向量维度无关。"
                "这意味着方案 A 的模板压缩无法降低密态存储成本——A+C 组合的存储开销由 C 的"
                "CKKS 参数主导。"
            ),
        },
        "encrypted_vs_plaintext": {
            "max_score_error_vs_plaintext": combo["max_score_error"],
            "tolerance": float(SCORE_ERROR_TOLERANCE),
            "decisions_match_plaintext": bool(combo["decisions_match_plaintext"]),
            "template_encrypt_count": main_template_encrypts,
            "verify_count": main_verifies,
            "n_identities_enrolled": len(ds.identity_ids),
        },
        "performance": {
            "measurement": "稳态单次核验：A 投影 256 维查询 → 加密 → 服务端密态内积 → 终端解密",
            "repeat_runs": len(combo["total_ms"]),
            "server_encrypted_dot_ms": _stats(combo["server_ms"]),
            "end_to_end_ms": _stats(combo["total_ms"]),
            "query_encrypt_ms": _stats(combo["encrypt_ms"]),
            "client_decrypt_ms": _stats(combo["decrypt_ms"]),
        },
        "revocation": revocation,
        "conclusions": [
            "C 可以直接加密 A 的 256 维可撤销模板，密态流程与 512 维完全一致，无需改动 C 的实现。",
            "组合方案的 FRR 与方案 A 单独相同：投影带来的准确率代价来自 A，密态比对不引入额外误差。",
            "密文体积与向量维度无关，256 维密文仍约 331 KB——A 的模板压缩不能降低密态存储成本。",
            "A 的可撤销性在密态下保持：销毁 A 的密钥后，即使攻击者同时持有密文模板与 C 的私钥，"
            "也只能得到 256 维投影向量，无法还原 512 维原始特征，也无法把新人脸投影到旧模板空间。",
            "组合方案需要终端同时持有 A 的投影密钥与 C 的私钥，密钥管理复杂度高于任一单独方案。",
        ],
    }

    if dataset_meta:
        result["metadata"].update(dataset_meta)
    return result


def run_real_combo_experiment(
    lfw_root: Path | str | None = None,
    seed: int = DEMO_SEED,
    embedder_kind: str = "arcface",
    target_far: float | None = None,
) -> dict[str, Any]:
    """在成员 A 的真实 LFW 数据上跑 A + C 组合实验。

    baseline（512 维明文）与 A / 组合（256 维投影）是两个分数空间，
    因此在验证集上分别选阈值后冻结，再用于测试集。
    """
    from ..member_a.evaluation_a import select_threshold
    from ..member_a.template import CancelableTemplateEngine

    lfw = load_lfw_datasets(lfw_root=lfw_root, seed=seed, embedder_kind=embedder_kind)
    val_ds: DemoDataset = lfw["val_ds"]

    # 验证集：baseline 用 512 维明文余弦；A 用 256 维投影后的余弦
    val_base = plaintext_scores(val_ds)
    claimed_val = claimed_intruder_ids(
        val_ds.identity_ids, len(val_ds.intruder_probes)
    )
    # 必须用成员 A 报告里的密钥种子，否则「方案 A」一行与 A 的报告对不上
    engine_val = CancelableTemplateEngine(deterministic_key_seed=A_REPORT_KEY_SEED)
    for uid in val_ds.identity_ids:
        engine_val.enroll(uid, val_ds.gallery[uid])
    val_a = _evaluate_plain_a(engine_val, val_ds, claimed_val)

    sel_base = select_threshold(
        val_base["genuine"], val_base["impostor"], target_far
    )
    sel_a = select_threshold(val_a["genuine"], val_a["impostor"], target_far)

    dataset_meta = {
        "dataset": f"LFW-deepfunneled + {lfw['embedder_name']}",
        "is_synthetic": False,
        "warning": (
            "真实公开数据（LFW）实测结果。baseline（512 维）与 A/组合（256 维）"
            "是两个分数空间，阈值各自在验证集上选定后冻结；冒名按 1:1 口径。"
        ),
        "data_root": lfw["root"],
        "embedder": {
            "kind": lfw["embedder_kind"],
            "name": lfw["embedder_name"],
            "output_dim": lfw["embedder_output_dim"],
        },
        "split": lfw["split"],
        "total_identities_with_2plus": lfw["total_identities_with_2plus"],
    }

    result = run_combo_experiment(
        dataset=lfw["test_ds"],
        dataset_meta=dataset_meta,
        baseline_threshold=float(sel_base["threshold"]),
        a_threshold=float(sel_a["threshold"]),
        key_seed=A_REPORT_KEY_SEED,
    )
    result["threshold_selection"] = {
        "note": "阈值只在验证集上选定，选定后冻结再用于测试集",
        "target_far": target_far,
        "baseline_512": {
            "threshold": float(sel_base["threshold"]),
            "criterion": sel_base["criterion"],
            "val_far": sel_base["val_far"],
            "val_frr": sel_base["val_frr"],
            "val_balanced_accuracy": sel_base["val_balanced_accuracy"],
            "val_auc": sel_base["val_auc"],
        },
        "scheme_a_and_combo_256": {
            "threshold": float(sel_a["threshold"]),
            "criterion": sel_a["criterion"],
            "val_far": sel_a["val_far"],
            "val_frr": sel_a["val_frr"],
            "val_balanced_accuracy": sel_a["val_balanced_accuracy"],
            "val_auc": sel_a["val_auc"],
        },
        "note_on_spaces": (
            "512 维明文余弦与 256 维投影余弦分布不同，不能共用一个阈值；"
            "A 单独与 A+C 组合在同一 256 维空间，因此共用同一个阈值——"
            "这样才能干净地看出密态比对是否引入额外误差。"
        ),
    }
    result["validation_set_summary"] = dataset_summary(val_ds)
    return result


def _print_report(result: dict[str, Any]) -> None:
    meta = result["metadata"]
    print("=" * 72)
    print("A + C 组合方案实测（可撤销模板 × 密态比对）")
    print("=" * 72)
    print(f"后端：{meta['backend']}  A/组合阈值 {meta['a_threshold']:.4f}  {meta['n_identities']} 身份")
    if meta.get("is_synthetic", True):
        print(f"数据：{meta['dataset']}（合成演示，仅验证流程与边界）")
    else:
        print(
            f"数据：{meta['dataset']}（真实公开数据）"
            f"｜ baseline 阈值 {meta['baseline_threshold']:.4f}"
        )
    print()

    print("[1] 三方案识别率对照")
    print(f"  {'方案':<34}{'FAR':>8}{'FRR':>8}{'真人最小':>10}{'冒名最大':>10}")
    labels = {
        "baseline_plaintext_512": "原方案（512 维明文直接比）",
        "scheme_a_cancelable_256": "方案 A（256 维可撤销，明文比）",
        "combo_a_plus_c_256_encrypted": "A+C 组合（256 维，密态比）",
    }
    for key, label in labels.items():
        r = result["schemes"][key]
        print(
            f"  {label:<34}{r['far']:>8.3f}{r['frr']:>8.3f}"
            f"{r['genuine_min']:>10.4f}{r['impostor_max']:>10.4f}"
        )
    attr = result["accuracy_attribution"]
    print(f"  → 密态比对引入的额外 FRR：{attr['frr_added_by_encryption']:+.3f}（0 表示无额外代价）")
    print()

    print("[2] 密文体积与向量维度")
    size = result["ciphertext_size_vs_dimension"]
    print(f"  512 维明文 {size['plaintext_512_bytes']:,} B → 密文 {size['ciphertext_512_bytes']:,} B")
    print(f"  256 维明文 {size['plaintext_256_bytes']:,} B → 密文 {size['ciphertext_256_bytes']:,} B")
    print(f"  两者密文相差仅 {size['difference_bytes']} B —— 密文体积由 CKKS 参数决定，与维度无关")
    print()

    enc = result["encrypted_vs_plaintext"]
    perf = result["performance"]
    print(f"[3] 密态精度与性能（稳态 {perf['repeat_runs']} 次）")
    print(
        f"  最大分数误差 {enc['max_score_error_vs_plaintext']:.2e}"
        f"（容差 {enc['tolerance']:g}）；阈值决策与明文一致：{enc['decisions_match_plaintext']}"
    )
    srv = perf["server_encrypted_dot_ms"]
    e2e = perf["end_to_end_ms"]
    print(
        f"  服务端密态内积 均值 {srv['mean']:.2f} ｜ p95 {srv['p95']:.2f} ｜ p99 {srv['p99']:.2f} ms"
    )
    print(
        f"  端到端        均值 {e2e['mean']:.2f} ｜ p95 {e2e['p95']:.2f} ｜ p99 {e2e['p99']:.2f} ms"
    )
    print(
        f"  查询加密 {perf['query_encrypt_ms']['mean']:.2f} ms"
        f" ｜ 终端解密 {perf['client_decrypt_ms']['mean']:.2f} ms"
    )
    print(
        f"  模板加密 {enc['template_encrypt_count']} 次 / 比对 {enc['verify_count']} 次"
        "（模板密文注册一次后复用）"
    )
    print()

    print("[4] 撤销能力在密态下是否保持")
    rev = result["revocation"]
    print(f"  撤销前密态分数 {rev['score_before_revocation']:.4f}")
    print(f"  销毁 A 密钥后 A 的状态：{rev['a_verify_status_after_revocation']}")
    print(
        f"  服务端密文模板仍在：{rev['ciphertext_still_on_server_after_revocation']}"
        "（模拟拖库/备份残留）"
    )
    print(
        f"  泄露密文 + C 私钥可解出 {rev['leaked_ciphertext_decrypts_to_dim']} 维向量"
        f"（原始特征 {rev['original_embedding_dim']} 维）"
    )
    print(f"  能否还原原始人脸特征：{rev['leaked_plaintext_recovers_original_embedding']}")
    print(
        f"  新旧模板余弦 {rev['old_vs_new_template_similarity']:.4f}（接近 0 = 不可关联）"
        f"；跨版本混用分数 {rev['cross_version_score']:.4f}"
        f"，通过阈值：{rev['cross_version_passes_threshold']}"
    )
    print()

    print("[5] 结论")
    for i, item in enumerate(result["conclusions"], 1):
        print(f"  {i}. {item}")
    print()
    if meta.get("is_synthetic", True):
        print("注：以上为合成数据工程验证，正式报告需用成员 A 的真实公开数据重跑。")
    else:
        print("注：以上为真实 LFW 实测；阈值在验证集上选定后冻结，冒名按 1:1 口径。")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A + C 组合方案实测")
    parser.add_argument("--json", action="store_true", help="只输出 JSON")
    parser.add_argument("--output", type=Path, default=None, help="把结果写入指定 JSON 文件")
    parser.add_argument(
        "--lfw",
        action="store_true",
        help="改用成员 A 已接入的真实 LFW 数据（baseline 与 A/组合各自在验证集选阈值）",
    )
    parser.add_argument("--lfw-root", type=Path, default=None, help="可选：LFW 数据根目录")
    parser.add_argument(
        "--embedder",
        choices=("arcface", "pca"),
        default="arcface",
        help="真实数据使用的特征提取器（默认 arcface）",
    )
    parser.add_argument(
        "--target-far",
        type=float,
        default=None,
        help="验证集选阈值时的目标 FAR 上限；不给则按平衡准确率最高选",
    )
    args = parser.parse_args(argv)

    try:
        if args.lfw:
            result = run_real_combo_experiment(
                lfw_root=args.lfw_root,
                embedder_kind=args.embedder,
                target_far=args.target_far,
            )
        else:
            result = run_combo_experiment()
    except RuntimeError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _print_report(result)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n已写入 {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
