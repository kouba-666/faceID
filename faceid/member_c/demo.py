"""成员 C 的独立实操演示与边界自检脚本。

运行：
    python -m faceid.member_c
    python -m faceid.member_c --json
    python -m faceid.member_c --output faceid/member_c/evidence/demo_results.json
    python -m faceid.member_c --lfw --output faceid/member_c/evidence/demo_results_lfw.json

说明：默认使用仓库现有的合成 embedding 做工程验证，结果不能当作正式实验结论。
加 ``--lfw`` 切换到成员 A 已接入的真实 LFW 数据（同一划分、同一 ArcFace 特征），
阈值在验证集上选定后冻结用于测试集，证据请另存为 ``*_lfw.json``，不要覆盖合成版。
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..config import DEMO_SEED, DEFAULT_THRESHOLD, EMBEDDING_DIM
from ..demo_data import DemoDataset, build_demo_dataset
from ..similarity import cosine_similarity
from . import get_matcher
from .encrypted_match import (
    DEFAULT_COEFF_MOD_BIT_SIZES,
    DEFAULT_GLOBAL_SCALE_BITS,
    DEFAULT_POLY_MODULUS_DEGREE,
    SCORE_ERROR_TOLERANCE,
)
from .real_data import (
    claimed_intruder_ids,
    dataset_summary,
    encrypted_scores,
    load_lfw_datasets,
    pick_genuine_probe,
    plaintext_scores,
    top1_genuine_scores,
)

# 与数据无关的实现正确性检查；这些必须全部通过，否则说明 C 的实现或环境有问题。
SECURITY_CHECK_KEYS = (
    "real_ckks_backend",
    "client_has_secret_key",
    "server_has_no_secret_key",
    "server_cannot_decrypt_score",
    "client_can_decrypt_score",
    "server_holds_no_plaintext",
    "ciphertext_larger_than_plaintext",
    "decisions_match_plaintext",
    "score_error_within_tolerance",
)

# 取决于数据与阈值的结果性检查。合成数据下恒为真，真实数据下可能出现
# 真人被拒或冒名被放行——那是数据与阈值的性质，不是 C 的实现缺陷。
ACCURACY_OUTCOME_KEYS = (
    "genuine_query_accepted",
    "impostor_query_denied",
)


def _summary_stats(values: list[float]) -> dict[str, float]:
    """延迟统计。除均值/中位数外给出 p95/p99——门禁场景关心尾延迟而非均值。

    样本量不足时 p99 会被少数极值主导，因此同时记录 ``n`` 供读者判断可信度。
    """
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


def _steady_state_benchmark(matcher: Any, template_vec: np.ndarray, query_vec: np.ndarray, repeats: int) -> dict[str, Any]:
    """稳态单次查询：模板密文已入库，只计「查询加密 → 服务端密文内积 → 终端解密」。

    直接走 ``enroll`` / ``verify``：模板只加密一次并登记进服务端密文库，之后每次
    ``verify`` 都从密文库取回模板密文，因此耗时口径与真实门禁流程一致，也避免
    「声称模板已入库、实际每次重新加密」造成的虚高。
    """
    # 计数取本基准内的增量：matcher 上的计数是整个演示流程的累计值，
    # 直接读会把前面各身份的注册也算进来，误导「模板只加密一次」的结论。
    # 快照必须在 enroll 之前，否则模板加密那一次会被漏掉。
    encrypt_before = int(matcher.template_encrypt_count)
    verify_before = int(matcher.verify_count)

    matcher.enroll("bench", template_vec)
    # 真正从服务端密文库取回模板密文，而不是复用本地变量
    template_ct = matcher.server.templates["bench"]

    # 预热一次，排除首次调用抖动
    matcher.verify("bench", query_vec, check_boundary=False)

    enc_ms: list[float] = []
    server_ms: list[float] = []
    dec_ms: list[float] = []
    e2e_ms: list[float] = []
    last = None
    for _ in range(repeats):
        last = matcher.verify("bench", query_vec, check_boundary=False)
        enc_ms.append(last.encrypt_ms)
        server_ms.append(last.server_ms)
        dec_ms.append(last.decrypt_ms)
        e2e_ms.append(last.total_ms)

    return {
        "measurement": "稳态单次查询：模板密文已注册，统计查询加密→服务端密态内积→终端解密",
        "repeat_runs": repeats,
        "query_encrypt_ms": _summary_stats(enc_ms),
        "server_encrypted_dot_ms": _summary_stats(server_ms),
        "client_decrypt_ms": _summary_stats(dec_ms),
        "end_to_end_ms": _summary_stats(e2e_ms),
        "template_ciphertext_bytes": len(template_ct),
        "query_ciphertext_bytes": int(last.query_ciphertext_bytes),
        "score_ciphertext_bytes": int(last.score_ciphertext_bytes),
        "client_public_context_bytes": int(matcher.server.context_bytes),
        "decrypted_score_of_bench_query": float(last.score),
        "template_encrypt_count": int(matcher.template_encrypt_count - encrypt_before),
        "verify_count": int(matcher.verify_count - verify_before),
        "count_scope": "本稳态基准内的增量（1 次注册 + 1 次预热 + repeats 次核验）",
    }


def run_demo_audit(
    seed: int = DEMO_SEED,
    threshold: float = DEFAULT_THRESHOLD,
    repeats: int = 100,
    dataset: DemoDataset | None = None,
    dataset_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """运行成员 C 的一整套可复现演示，并返回 JSON 可序列化字典。

    ``dataset`` 给定时使用外部数据集（真实 LFW），否则使用合成演示数据。
    ``dataset_meta`` 覆盖 metadata 里的数据来源描述。
    """
    ds = dataset if dataset is not None else build_demo_dataset(seed=seed)
    matcher = get_matcher()
    secure = bool(matcher.is_secure)

    identity_ids = ds.identity_ids
    uid, genuine_probe = pick_genuine_probe(ds)
    intruder_probe = ds.intruder_probes[0]
    claimed_intruder = claimed_intruder_ids(identity_ids, len(ds.intruder_probes))[0]
    # 维度取实际值：真实数据的特征维度由特征提取器决定，不一定是配置里的常量
    embedding_dim = int(np.asarray(ds.gallery[uid]).size)

    # --- 场景 1：真人样本 ---
    genuine_artifact = matcher.compare(ds.gallery[uid], genuine_probe.embedding)
    genuine_plain = float(cosine_similarity(ds.gallery[uid], genuine_probe.embedding))

    # --- 场景 2：冒名样本（声称是 S01） ---
    intruder_artifact = matcher.compare(ds.gallery[claimed_intruder], intruder_probe.embedding)
    intruder_plain = float(
        cosine_similarity(ds.gallery[claimed_intruder], intruder_probe.embedding)
    )

    # --- 全部探针汇总（与 evaluation.py 的 scheme_c 口径一致） ---
    errors: list[float] = []
    genuine_scores: list[float] = []
    intruder_scores: list[float] = []
    server_times: list[float] = []
    total_times: list[float] = []
    encrypt_times: list[float] = []
    decrypt_times: list[float] = []
    template_sizes: list[int] = []
    decisions_match_plaintext = True

    for probe in ds.probes:
        ref = ds.gallery[probe.user_id]
        artifact = matcher.compare(ref, probe.embedding)
        plain = float(cosine_similarity(ref, probe.embedding))
        errors.append(abs(artifact.score - plain))
        genuine_scores.append(artifact.score)
        server_times.append(artifact.server_ms)
        total_times.append(artifact.total_ms)
        encrypt_times.append(artifact.encrypt_ms)
        decrypt_times.append(artifact.decrypt_ms)
        template_sizes.append(artifact.artifact_bytes)
        if (artifact.score >= threshold) != (plain >= threshold):
            decisions_match_plaintext = False

    for claimed_uid, probe in zip(
        claimed_intruder_ids(identity_ids, len(ds.intruder_probes)), ds.intruder_probes
    ):
        ref = ds.gallery[claimed_uid]
        artifact = matcher.compare(ref, probe.embedding)
        plain = float(cosine_similarity(ref, probe.embedding))
        errors.append(abs(artifact.score - plain))
        intruder_scores.append(artifact.score)
        server_times.append(artifact.server_ms)
        total_times.append(artifact.total_ms)
        encrypt_times.append(artifact.encrypt_ms)
        decrypt_times.append(artifact.decrypt_ms)
        template_sizes.append(artifact.artifact_bytes)
        if (artifact.score >= threshold) != (plain >= threshold):
            decisions_match_plaintext = False

    genuine_accepted = int(np.sum(np.asarray(genuine_scores) >= threshold))
    intruder_accepted = int(np.sum(np.asarray(intruder_scores) >= threshold))
    n_genuine = len(genuine_scores)
    n_intruder = len(intruder_scores)
    far = intruder_accepted / n_intruder if n_intruder else 0.0
    frr = 1.0 - genuine_accepted / n_genuine if n_genuine else 0.0
    task_success_rate = (
        genuine_accepted + (n_intruder - intruder_accepted)
    ) / (n_genuine + n_intruder)
    max_error = float(max(errors))

    # --- 加密/解密边界自检 ---
    plaintext_bytes = int(np.asarray(ds.gallery[uid], dtype=np.float64).nbytes)
    boundary: dict[str, Any] = {
        "client_has_secret_key": None,
        "server_has_secret_key": None,
        "server_can_decrypt_score": None,
        "server_stored_template_count": None,
        "public_context_bytes": None,
        "ciphertext_vs_plaintext_size_ratio": None,
        "server_template_ciphertext_bytes": None,
        "whitebox_audit": None,
    }
    checks: dict[str, bool] = {
        "real_ckks_backend": secure,
    }

    if secure and hasattr(matcher, "client") and hasattr(matcher, "server"):
        client = matcher.client
        server = matcher.server

        template_ct = client.encrypt(ds.gallery[uid])
        query_ct = client.encrypt(genuine_probe.embedding)
        score_ct, _ = server.encrypted_dot(template_ct, query_ct)

        server_can_decrypt = server.try_decrypt(score_ct)
        client_decoded = client.decrypt_score(score_ct)
        client_reference = float(
            cosine_similarity(ds.gallery[uid], genuine_probe.embedding)
        )
        server_stored = server.register_template(uid, template_ct)
        # 白盒审计：逐属性确认服务端对象自身不含任何明文特征
        audit = server.audit_no_plaintext(embedding_dim=embedding_dim)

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
        checks.update(
            {
                "client_has_secret_key": bool(client.has_secret_key),
                "server_has_no_secret_key": not bool(server.has_secret_key),
                "server_cannot_decrypt_score": not bool(server_can_decrypt),
                "client_can_decrypt_score": abs(client_decoded - client_reference)
                < SCORE_ERROR_TOLERANCE,
                "server_holds_no_plaintext": not audit["contains_plaintext"],
                "ciphertext_larger_than_plaintext": bool(len(template_ct) > plaintext_bytes),
            }
        )
    else:
        checks.update(
            {
                "client_has_secret_key": False,
                "server_has_no_secret_key": False,
                "server_cannot_decrypt_score": False,
                "client_can_decrypt_score": False,
                "server_holds_no_plaintext": False,
                "ciphertext_larger_than_plaintext": False,
            }
        )

    checks.update(
        {
            "decisions_match_plaintext": bool(decisions_match_plaintext),
            "score_error_within_tolerance": bool(max_error < SCORE_ERROR_TOLERANCE),
            "genuine_query_accepted": bool(genuine_artifact.score >= threshold),
            "impostor_query_denied": bool(intruder_artifact.score < threshold),
        }
    )

    # --- 稳态性能基准 ---
    if secure and hasattr(matcher, "client") and hasattr(matcher, "server"):
        performance: dict[str, Any] = _steady_state_benchmark(
            matcher, ds.gallery[uid], genuine_probe.embedding, repeats
        )
    else:
        performance = {
            "measurement": "模拟器后端无真实密文，无法测量密态性能",
            "repeat_runs": 0,
            "note": getattr(matcher, "reason", "TenSEAL 不可用"),
        }

    ckks_params: dict[str, Any] | None = None
    if secure and hasattr(matcher, "client"):
        ckks_params = {
            "scheme": "CKKS",
            "poly_modulus_degree": int(getattr(matcher, "poly_modulus_degree", DEFAULT_POLY_MODULUS_DEGREE)),
            "coeff_mod_bit_sizes": list(getattr(matcher.client, "coeff_mod_bit_sizes", DEFAULT_COEFF_MOD_BIT_SIZES)),
            "global_scale_bits": int(
                getattr(matcher.client, "global_scale_bits", DEFAULT_GLOBAL_SCALE_BITS)
            ),
        }

    result: dict[str, Any] = {
        "metadata": {
            "member": "C",
            "scheme": "CKKS 密态相似度（服务端只算密文）",
            "dataset": "synthetic-demo-embeddings",
            "is_synthetic": True,
            "warning": "合成演示结果仅用于验证成员 C 的实现与流程，不能作为正式实验结论；正式数据待成员 A 接入公开人脸数据与模型后重跑。",
            "seed": seed,
            "threshold": threshold,
            "embedding_dim": embedding_dim,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "backend": matcher.name,
            "is_secure_backend": secure,
            "tenseal_version": getattr(matcher, "tenseal_version", None),
            "ckks": ckks_params,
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
        "checks": checks,
        "all_passed": bool(all(checks.values())),
        "aggregate_metrics": {
            "n_genuine_probes": n_genuine,
            "n_intruder_probes": n_intruder,
            "task_success_rate": float(task_success_rate),
            "far": float(far),
            "frr": float(frr),
            "max_score_error_vs_plaintext": max_error,
            "mean_score_error_vs_plaintext": float(np.mean(errors)),
            "mean_server_ms": float(np.mean(server_times)),
            "mean_total_ms": float(np.mean(total_times)),
            "mean_encrypt_ms": float(np.mean(encrypt_times)),
            "mean_decrypt_ms": float(np.mean(decrypt_times)),
            "template_ciphertext_bytes": int(round(float(np.mean(template_sizes)))),
        },
        "performance_steady_state": performance,
    }

    # --- 把自检拆成「实现正确性」与「数据结果」两类 ---
    # checks 保持原有 11 项不变（下游 HTML/报告页按这个结构读取），
    # 但退出码只看实现正确性：真实数据下真人被拒、冒名被放行是数据与阈值的
    # 性质，不应该让整份自检显示成 FAIL。
    result["security_checks"] = {k: bool(checks[k]) for k in SECURITY_CHECK_KEYS if k in checks}
    result["security_all_passed"] = bool(all(result["security_checks"].values()))
    result["accuracy_outcomes"] = {
        k: bool(checks[k]) for k in ACCURACY_OUTCOME_KEYS if k in checks
    }
    result["accuracy_outcomes_all_passed"] = bool(all(result["accuracy_outcomes"].values()))
    result["check_scope_note"] = (
        "security_checks 与数据无关，必须全部通过；accuracy_outcomes 取决于数据与阈值，"
        "合成数据下恒为真，真实数据下如实记录 FAR/FRR 对应的单样本结果。"
    )

    if dataset_meta:
        result["metadata"].update(dataset_meta)
    result["metadata"]["dataset_summary"] = dataset_summary(ds)
    return result


def run_real_data_audit(
    lfw_root: Path | str | None = None,
    seed: int = DEMO_SEED,
    embedder_kind: str = "arcface",
    repeats: int = 100,
    target_far: float | None = None,
) -> dict[str, Any]:
    """在成员 A 的真实 LFW 数据上跑成员 C 的整套演示与自检。

    流程与成员 A 的 ``run_full_evaluation`` 一致：**验证集选阈值 → 冻结 → 测试集算指标**。
    阈值用 C 自己的密态解密分数在验证集上选，冒名按 1:1 口径。
    """
    from ..member_a.evaluation_a import select_threshold

    lfw = load_lfw_datasets(lfw_root=lfw_root, seed=seed, embedder_kind=embedder_kind)

    probe_matcher = get_matcher()
    if not probe_matcher.is_secure:
        raise RuntimeError("真实数据评测需要真实 CKKS 后端，模拟器结果不能作为隐私证据")

    val_scores = encrypted_scores(probe_matcher, lfw["val_ds"])
    selection = select_threshold(
        val_scores["genuine"], val_scores["impostor"], target_far
    )
    frozen_threshold = float(selection["threshold"])

    dataset_meta = {
        "dataset": f"LFW-deepfunneled + {lfw['embedder_name']}",
        "is_synthetic": False,
        "warning": (
            "真实公开数据（LFW）实测结果。阈值在验证集上选定后冻结用于测试集；"
            "冒名得分按 1:1 口径计算。FAR/FRR 为真实精度，不是合成数据的 0。"
        ),
        "data_root": lfw["root"],
        "embedder": {
            "kind": lfw["embedder_kind"],
            "name": lfw["embedder_name"],
            "output_dim": lfw["embedder_output_dim"],
        },
        "split": lfw["split"],
        "total_identities_with_2plus": lfw["total_identities_with_2plus"],
        "threshold_selection": {
            "note": "阈值只在验证集上选定，选定后冻结再用于测试集",
            "criterion": selection["criterion"],
            "target_far": target_far,
            "selected_threshold": frozen_threshold,
            "val_far": selection["val_far"],
            "val_frr": selection["val_frr"],
            "val_balanced_accuracy": selection["val_balanced_accuracy"],
            "val_auc": selection["val_auc"],
            "val_n_genuine": len(val_scores["genuine"]),
            "val_n_impostor": len(val_scores["impostor"]),
            "score_source": "成员 C 的密态解密分数（1:1 冒名口径）",
        },
    }

    result = run_demo_audit(
        seed=seed,
        threshold=frozen_threshold,
        repeats=repeats,
        dataset=lfw["test_ds"],
        dataset_meta=dataset_meta,
    )
    result["validation_set_summary"] = dataset_summary(lfw["val_ds"])
    result["caliber_comparison"] = _caliber_comparison(lfw, target_far)
    return result


def _caliber_comparison(lfw: dict[str, Any], target_far: float | None) -> dict[str, Any]:
    """两种真人分数口径的对照：为什么 C 的阈值与 A 报告里的原方案阈值不同。

    成员 A 的「原方案（明文）」真人分数取 1:N 检索的 top-1（对全部注册模板取最大），
    而 C 是 1:1 核验（只与声称身份的密文模板比一次）。两者不可直接比较，
    这里把两种口径各自的验证集选阈值结果与测试集指标都列出来，避免读者误以为
    C 的 FAR 更高是实现问题。
    """
    from ..member_a.evaluation_a import select_threshold
    from ..metrics import auc_score, binary_rates

    val_ds: DemoDataset = lfw["val_ds"]
    test_ds: DemoDataset = lfw["test_ds"]

    val_1to1 = plaintext_scores(val_ds)
    val_top1 = top1_genuine_scores(val_ds)
    test_1to1 = plaintext_scores(test_ds)
    test_top1 = top1_genuine_scores(test_ds)

    def _one(genuine_val: list[float], genuine_test: list[float]) -> dict[str, Any]:
        sel = select_threshold(genuine_val, val_1to1["impostor"], target_far)
        thr = float(sel["threshold"])
        rates = binary_rates(
            np.asarray(genuine_test, dtype=float),
            np.asarray(test_1to1["impostor"], dtype=float),
            thr,
        )
        return {
            "threshold": thr,
            "criterion": sel["criterion"],
            "val_far": sel["val_far"],
            "val_frr": sel["val_frr"],
            "test_far": rates["far"],
            "test_frr": rates["frr"],
            "test_auc": auc_score(genuine_test, test_1to1["impostor"]),
        }

    c_caliber = _one(val_1to1["genuine"], test_1to1["genuine"])
    a_caliber = _one(val_top1, test_top1)

    return {
        "note": (
            "C 是 1:1 核验（只与声称身份的密文模板比一次），成员 A 报告里的「原方案」"
            "真人分数取 1:N 检索的 top-1（对全部注册模板取最大值）。1:N 取最大会系统性"
            "抬高真人分数，因此选出更高的阈值、得到更低的 FAR。两者是口径差异，不是实现差异；"
            "本文件的 FAR/FRR 一律按 1:1 口径。"
        ),
        "c_1to1_genuine": c_caliber,
        "a_baseline_1toN_top1_genuine": a_caliber,
        "genuine_score_shift_on_val": {
            "mean_1to1": float(np.mean(val_1to1["genuine"])),
            "mean_top1": float(np.mean(val_top1)),
            "mean_shift": float(np.mean(val_top1) - np.mean(val_1to1["genuine"])),
            "min_1to1": float(np.min(val_1to1["genuine"])),
            "min_top1": float(np.min(val_top1)),
            "n_probes_where_top1_is_higher": int(
                np.sum(
                    np.asarray(val_top1, dtype=float)
                    > np.asarray(val_1to1["genuine"], dtype=float) + 1e-12
                )
            ),
            "n_probes": len(val_top1),
        },
        "implication": (
            "真人 1:1 分数的最小值远低于 1:N top-1 的最小值，说明「本人刷脸」在 1:1 口径下"
            "确实存在被拒风险；1:N 检索取最大值会掩盖这一点。这正是方案 B 把流程约束为"
            "1:1 声明式核验的价值所在。"
        ),
    }


def _print_human_summary(result: dict[str, Any]) -> None:
    meta = result["metadata"]
    print("=== 成员 C 实操演示：CKKS 密态相似度（服务端只算密文） ===")
    backend_text = (
        f"{meta['backend']}（真实加密）"
        if meta["is_secure_backend"]
        else f"{meta['backend']}（非加密模拟器，不能作为隐私证据）"
    )
    print(f"后端：{backend_text} ｜ TenSEAL {meta.get('tenseal_version') or '未安装'} ｜ Python {meta['python_version']}")
    data_note = "合成演示，仅验证流程与代码" if meta["is_synthetic"] else "真实公开数据实测"
    print(f"数据：{meta['dataset']}（{data_note}）")
    print(f"统一阈值：{meta['threshold']:.4f} ｜ 特征维度：{meta['embedding_dim']}")
    selection = meta.get("threshold_selection")
    if selection:
        print(
            f"阈值来源：验证集选定后冻结（准则 {selection['criterion']}；"
            f"val FAR {selection['val_far']:.3f} / val FRR {selection['val_frr']:.3f} / "
            f"val AUC {selection['val_auc']:.3f}）"
        )
    print()

    gen = result["scenario_results"]["genuine_query"]
    imp = result["scenario_results"]["impostor_query"]
    print("[1] 密态相似度 vs 明文余弦分数")
    print(
        f"  真人样本 {gen['sample_id']}：明文={gen['plaintext_score']:.4f} "
        f"密文={gen['ciphertext_score']:.4f} 误差={gen['abs_score_error']:.2e} 决策={gen['decision']}"
    )
    print(
        f"  冒名样本（声称 {imp['claimed_user_id']}）：明文={imp['plaintext_score']:.4f} "
        f"密文={imp['ciphertext_score']:.4f} 误差={imp['abs_score_error']:.2e} 决策={imp['decision']}"
    )
    print()

    print("[2] 加密/解密边界自检：")
    labels = {
        "real_ckks_backend": "后端为真实 CKKS（非模拟器）",
        "client_has_secret_key": "终端/客户端持有私钥",
        "server_has_no_secret_key": "服务端上下文不含私钥",
        "server_cannot_decrypt_score": "服务端尝试解密失败",
        "client_can_decrypt_score": "客户端可用私钥解出分数",
        "server_holds_no_plaintext": "白盒审计：服务端对象不含任何明文特征",
        "ciphertext_larger_than_plaintext": "密文体积远大于明文特征",
        "decisions_match_plaintext": "密态决策与明文阈值决策一致",
        "score_error_within_tolerance": "密态分数误差在容差内",
        "genuine_query_accepted": "真人样本放行",
        "impostor_query_denied": "冒名样本拒绝",
    }
    for key, value in result["checks"].items():
        print(f"  [{'PASS' if value else 'FAIL'}] {labels.get(key, key)}")
    security_ok = result.get("security_all_passed", result["all_passed"])
    accuracy_ok = result.get("accuracy_outcomes_all_passed", True)
    print(f"  → 实现正确性自检：{'全部通过' if security_ok else '存在失败项'}")
    if not accuracy_ok:
        print(
            "  → 数据结果项未全部通过（真人放行 / 冒名拒绝）：这是真实数据与阈值的性质，"
            "不是实现缺陷，详见下方 FAR/FRR"
        )
    boundary = result["key_boundary_audit"]
    if boundary.get("public_context_bytes"):
        print(
            f"  公开上下文（含计算密钥）约 {boundary['public_context_bytes'] / (1024 * 1024):.1f} MB；"
            f"密文/明文体积比约 {boundary['ciphertext_vs_plaintext_size_ratio']:.1f}×"
        )
    audit = boundary.get("whitebox_audit")
    if audit:
        print(f"  白盒审计对象 {audit['audited_object']}，共 {len(audit['attributes'])} 个属性：")
        for item in audit["attributes"]:
            detail = ""
            if "entries" in item:
                detail = f"（{item['entries']} 条，值类型 {item['value_types']}）"
            elif "has_secret_key" in item:
                detail = f"（含私钥：{item['has_secret_key']}）"
            elif "value" in item:
                detail = f"= {item['value']}"
            print(f"    - {item['name']}: {item['type']}{detail}")
        if audit["plaintext_findings"]:
            print("  审计发现疑似明文：")
            for finding in audit["plaintext_findings"]:
                print(f"    ! {finding}")
        else:
            print("  审计结论：未发现任何明文特征")
    print()

    perf = result["performance_steady_state"]
    print("[3] 性能三指标（稳态单次查询，模板密文已入库）：")
    if meta["is_secure_backend"] and "server_encrypted_dot_ms" in perf:
        srv = perf["server_encrypted_dot_ms"]
        e2e = perf["end_to_end_ms"]
        print(
            f"  服务端密文内积耗时：均值 {srv['mean']:.2f} ms ｜ 中位数 {srv['median']:.2f} ms "
            f"｜ p95 {srv['p95']:.2f} ms ｜ p99 {srv['p99']:.2f} ms"
        )
        print(
            f"  端到端耗时：均值 {e2e['mean']:.2f} ms ｜ 中位数 {e2e['median']:.2f} ms "
            f"｜ p95 {e2e['p95']:.2f} ms ｜ p99 {e2e['p99']:.2f} ms"
        )
        print(
            f"  密文载荷：模板 {perf['template_ciphertext_bytes']} B ｜ 查询 {perf['query_ciphertext_bytes']} B "
            f"｜ 分数密文 {perf['score_ciphertext_bytes']} B"
        )
        print(
            f"  其中查询加密 {perf['query_encrypt_ms']['mean']:.2f} ms ｜ 客户端解密 {perf['client_decrypt_ms']['mean']:.2f} ms "
            f"｜ 重复 {perf['repeat_runs']} 次"
        )
        print(
            f"  模板密文加密 {perf.get('template_encrypt_count', 0)} 次 / 核验 {perf.get('verify_count', 0)} 次"
            "（注册一次、复用多次）"
        )
    else:
        print(f"  当前为模拟器后端：{perf.get('note', 'TenSEAL 不可用')}")
    print()

    agg = result["aggregate_metrics"]
    print(f"[4] 全部探针汇总（{'合成数据' if meta['is_synthetic'] else '真实 LFW 测试集'}）：")
    print(
        f"  success={agg['task_success_rate']:.3f} FAR={agg['far']:.3f} FRR={agg['frr']:.3f} "
        f"max_score_error={agg['max_score_error_vs_plaintext']:.2e}"
    )
    print(
        f"  探针数：真人 {agg['n_genuine_probes']} / 冒名 {agg['n_intruder_probes']}"
    )
    print(
        f"  平均加密 {agg['mean_encrypt_ms']:.2f} ms ｜ 平均服务端 {agg['mean_server_ms']:.2f} ms ｜ "
        f"平均解密 {agg['mean_decrypt_ms']:.2f} ms ｜ 平均端到端 {agg['mean_total_ms']:.2f} ms ｜ "
        f"模板密文 {agg['template_ciphertext_bytes']} B"
    )
    print(f"  总体检查：{'全部通过' if result['all_passed'] else '存在未通过项（见上）'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="成员 C 方案演示与边界自检")
    parser.add_argument("--json", action="store_true", help="只输出 JSON")
    parser.add_argument("--output", type=Path, help="可选：把 JSON 结果写入文件")
    parser.add_argument(
        "--repeats",
        type=int,
        default=100,
        help="稳态性能基准重复次数（默认 100，使 p95/p99 有足够样本支撑）",
    )
    parser.add_argument(
        "--lfw",
        action="store_true",
        help="改用成员 A 已接入的真实 LFW 数据（验证集选阈值 → 冻结 → 测试集）",
    )
    parser.add_argument("--lfw-root", type=Path, default=None, help="可选：LFW 数据根目录")
    parser.add_argument(
        "--embedder",
        choices=("arcface", "pca"),
        default="arcface",
        help="真实数据使用的特征提取器（默认 arcface，与成员 A 报告一致）",
    )
    parser.add_argument(
        "--target-far",
        type=float,
        default=None,
        help="验证集选阈值时的目标 FAR 上限；不给则按平衡准确率最高选",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.lfw:
        result = run_real_data_audit(
            lfw_root=args.lfw_root,
            embedder_kind=args.embedder,
            repeats=args.repeats,
            target_far=args.target_far,
        )
    else:
        result = run_demo_audit(repeats=args.repeats)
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
    # 退出码只看实现正确性：真实数据下 FAR/FRR 非 0 不代表 C 的实现有问题
    return 0 if result.get("security_all_passed", result["all_passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())