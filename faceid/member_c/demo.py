"""成员 C 的独立实操演示与边界自检脚本。

运行：
    python -m faceid.member_c
    python -m faceid.member_c --json
    python -m faceid.member_c --output faceid/member_c/evidence/demo_results.json

说明：默认使用仓库现有的合成 embedding 做工程验证，结果不能当作正式实验结论。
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
from ..demo_data import build_demo_dataset
from ..similarity import cosine_similarity
from . import get_matcher
from .encrypted_match import (
    DEFAULT_COEFF_MOD_BIT_SIZES,
    DEFAULT_GLOBAL_SCALE_BITS,
    DEFAULT_POLY_MODULUS_DEGREE,
    SCORE_ERROR_TOLERANCE,
)


def _claimed_intruder_ids(identity_ids: tuple[str, ...], n: int) -> list[str]:
    if not identity_ids:
        raise ValueError("identity_ids 不能为空")
    return [identity_ids[i % len(identity_ids)] for i in range(n)]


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
) -> dict[str, Any]:
    """运行成员 C 的一整套可复现演示，并返回 JSON 可序列化字典。"""
    ds = build_demo_dataset(seed=seed)
    matcher = get_matcher()
    secure = bool(matcher.is_secure)

    identity_ids = ds.identity_ids
    uid = identity_ids[0]
    genuine_probe = next(
        p for p in ds.probes if p.user_id == uid and p.condition == "normal"
    )
    intruder_probe = ds.intruder_probes[0]
    claimed_intruder = _claimed_intruder_ids(identity_ids, len(ds.intruder_probes))[0]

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
        _claimed_intruder_ids(identity_ids, len(ds.intruder_probes)), ds.intruder_probes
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
        audit = server.audit_no_plaintext(embedding_dim=EMBEDDING_DIM)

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
            "embedding_dim": EMBEDDING_DIM,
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
    return result


def _print_human_summary(result: dict[str, Any]) -> None:
    meta = result["metadata"]
    print("=== 成员 C 实操演示：CKKS 密态相似度（服务端只算密文） ===")
    backend_text = (
        f"{meta['backend']}（真实加密）"
        if meta["is_secure_backend"]
        else f"{meta['backend']}（非加密模拟器，不能作为隐私证据）"
    )
    print(f"后端：{backend_text} ｜ TenSEAL {meta.get('tenseal_version') or '未安装'} ｜ Python {meta['python_version']}")
    print(f"数据：{meta['dataset']}（合成演示，仅验证流程与代码）")
    print(f"统一阈值：{meta['threshold']:.2f} ｜ 特征维度：{meta['embedding_dim']}")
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
    print("[4] 全部探针汇总（合成数据）：")
    print(
        f"  success={agg['task_success_rate']:.3f} FAR={agg['far']:.3f} FRR={agg['frr']:.3f} "
        f"max_score_error={agg['max_score_error_vs_plaintext']:.2e}"
    )
    print(
        f"  平均加密 {agg['mean_encrypt_ms']:.2f} ms ｜ 平均服务端 {agg['mean_server_ms']:.2f} ms ｜ "
        f"平均解密 {agg['mean_decrypt_ms']:.2f} ms ｜ 平均端到端 {agg['mean_total_ms']:.2f} ms ｜ "
        f"模板密文 {agg['template_ciphertext_bytes']} B"
    )
    print(f"  总体检查：{'全部通过' if result['all_passed'] else '存在失败项'}")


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
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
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
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())