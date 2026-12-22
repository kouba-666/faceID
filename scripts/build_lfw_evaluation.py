"""生成网站“综合评测”页面使用的真实 LFW 汇总快照。

读取 A/B/C 已落盘的真实 LFW evidence，统一整理为与旧 results/evaluation.json
相同的 schemes 结构；不重新运行模型/CKKS，也不修改任何成员证据。
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from faceid.metrics import auc_score
from faceid.similarity import cosine_similarity


def _load(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _norm_fairness(raw: dict[str, Any]) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    if "normal_frr" in raw or "low_quality_frr" in raw:
        return {
            "normal_frr": float(raw.get("normal_frr", 0.0)),
            "low_quality_frr": float(raw.get("low_quality_frr", 0.0)),
            "frr_gap": float(raw.get("frr_gap", 0.0)),
        }
    return {
        "normal_frr": float(raw.get("normal", 0.0)),
        "low_quality_frr": float(raw.get("low_quality", 0.0)),
        "frr_gap": float(raw.get("frr_gap", 0.0)),
    }


def _raw_auc() -> float | None:
    cache = ROOT / "data" / "processed" / "lfw_arcface_eval_seed20261215.pkl"
    if not cache.is_file():
        return None
    try:
        with cache.open("rb") as handle:
            payload = pickle.load(handle)
        ds = payload["test_ds"]
        ids = list(ds.identity_ids)
        claimed = [ids[i % len(ids)] for i in range(len(ds.intruder_probes))]
        genuine = [cosine_similarity(ds.gallery[p.user_id], p.embedding) for p in ds.probes]
        impostor = [
            cosine_similarity(ds.gallery[uid], p.embedding)
            for uid, p in zip(claimed, ds.intruder_probes)
        ]
        return float(auc_score(genuine, impostor))
    except Exception:
        return None


def build() -> dict[str, Any]:
    a = _load("faceid/member_a/evidence/demo_results.json")
    b = _load("faceid/member_b/evidence/demo_results.json")
    c = _load("faceid/member_c/evidence/demo_results.json")
    for name, payload in (("A", a), ("B", b), ("C", c)):
        meta = payload.get("metadata", {}) or {}
        if meta.get("dataset") != "LFW-deepfunneled" or meta.get("is_synthetic") is not False:
            raise SystemExit(f"{name} evidence 不是 LFW 真实测量：{meta}")

    a_test = a["evaluation"]["test_results"]
    base = a_test["baseline"]
    sa = a_test["scheme_a"]
    b_fair = b["fairness_report"]["overall"]
    b_cost = b.get("cost", {}) or {}
    c_agg = c["aggregate_metrics"]
    c_fair = c["fairness"]
    raw_auc = _raw_auc()
    a_meta = a["metadata"]
    b_meta = b["metadata"]
    c_meta = c["metadata"]

    result = {
        "metadata": {
            "project": "EXP5 T1 校园人脸识别门禁系统",
            "dataset": "LFW-deepfunneled",
            "is_synthetic": False,
            "warning": "LFW-deepfunneled 公开照片 + ArcFace R50 的真实测量；各方案阈值仅在验证集上选择后冻结，测试集为 120 个已注册身份（460 真人 probes）+ 60 个冒名身份（293 冒名 probes）；方案 C 使用真实 TenSEAL-CKKS。",
            "seed": 20261215,
            "threshold": None,
            "threshold_summary": "基线 0.28 · A 0.23 · B 0.22 · C 0.22",
            "threshold_note": "各方案阈值在各自验证集上按 max_balanced_accuracy 选择后冻结",
            "thresholds": {
                "baseline": float(base["threshold"]),
                "scheme_a": float(sa["threshold"]),
                "scheme_b": float(b_meta["threshold"]),
                "scheme_c": float(c_meta["threshold"]),
            },
            "n_identities": 120,
            "n_intruder_identities": 60,
            "n_genuine_probes": int(c_agg["n_genuine_probes"]),
            "n_intruder_probes": int(c_agg["n_intruder_probes"]),
            "data_split": {
                "fit_identities": 400,
                "val_enrolled_identities": 60,
                "val_intruder_identities": 30,
                "test_enrolled_identities": 120,
                "test_intruder_identities": 60,
                "n_val_probes": 166,
                "n_val_intruder_probes": 177,
            },
            "embedder": {
                "name": "arcface-r50-onnx",
                "output_dim": 512,
                "note": "InsightFace buffalo_l w600k_r50，ONNX Runtime CPU",
            },
            "sources": [
                "faceid/member_a/evidence/demo_results.json",
                "faceid/member_b/evidence/demo_results.json",
                "faceid/member_c/evidence/demo_results.json",
            ],
            "protocol": "同一 LFW val/test 划分；阈值验证集选择后冻结；A baseline 1:1、A 可撤销模板、B 声明式 1:1、C 原始 512 维 CKKS 密态比对。",
        },
        "schemes": {
            "baseline": {
                "label": "原方案：1:N 明文识别（LFW）",
                "task_effect": {
                    "task_success_rate": float(base["task_success_rate"]),
                    "balanced_accuracy": float(base["balanced_accuracy"]),
                    "far": float(base["far"]),
                    "frr": float(base["frr"]),
                    "rank1_accuracy": float(base["rank1_accuracy"]),
                    "auc": float(base["auc"]),
                },
                "privacy": {
                    "raw_enrollment_stored": True,
                    "server_sees_plaintext_template": True,
                    "revocable_by_key_destroy": False,
                    "identification_scope": "1:N（全校检索）",
                },
                "fairness": _norm_fairness(base.get("fairness", {})),
                "cost": {
                    "avg_latency_ms": float(base["avg_latency_ms"]),
                    "template_bytes": int(base["template_bytes"]),
                    "operation": "一次 1:N 全库比较（A 表格按 1:1 冒名口径报告）",
                },
            },
            "scheme_a": {
                "label": "方案 A：可撤销模板 + 密钥销毁（LFW）",
                "task_effect": {
                    "task_success_rate": float(sa["task_success_rate"]),
                    "balanced_accuracy": float(sa["balanced_accuracy"]),
                    "far": float(sa["far"]),
                    "frr": float(sa["frr"]),
                    "rank1_accuracy": None,
                    "auc": float(sa["auc"]),
                },
                "privacy": {
                    "raw_enrollment_stored": False,
                    "server_sees_plaintext_template": False,
                    "revocable_by_key_destroy": True,
                    "revocation_verified": bool(sa["revocation"]["revocation_verified"]),
                    "archived_backup_template_count": int(sa["revocation"]["archived_templates"]),
                    "cross_key_similarity_abs": float(sa["unlinkability"]["cross_key_similarity_abs"]),
                    "identification_scope": "1:1（声明身份 + 256 维保护模板）",
                },
                "fairness": _norm_fairness(sa.get("fairness", {})),
                "cost": {
                    "avg_latency_ms": float(sa["avg_latency_ms"]),
                    "template_bytes": int(sa["template_bytes"]),
                    "key_bytes": int(sa.get("key_bytes", 32)),
                    "operation": "一次 256 维可撤销模板比较",
                },
            },
            "scheme_b": {
                "label": "方案 B：1:1 声明式核验 + 替代通道（LFW）",
                "task_effect": {
                    "task_success_rate": float(b_fair["task_success_rate"]),
                    "balanced_accuracy": float(b_fair["balanced_accuracy"]),
                    "far": float(b_fair["far"]),
                    "frr": float(b_fair["frr"]),
                    "rank1_accuracy": None,
                    "auc": raw_auc,
                },
                "privacy": {
                    "raw_enrollment_stored": True,
                    "server_sees_plaintext_template": True,
                    "revocable_by_key_destroy": False,
                    "identification_scope": "1:1（只核验声明身份）",
                    "alternative_channel_verified": True,
                },
                "fairness": _norm_fairness({
                    "normal_frr": b["fairness_report"]["by_condition"]["normal"]["frr"],
                    "low_quality_frr": b["fairness_report"]["by_condition"]["low_quality"]["frr"],
                    "frr_gap": b["fairness_report"]["max_group_frr_gap"],
                }),
                "cost": {
                    "avg_latency_ms": float(b_cost.get("avg_latency_ms", 0.0)),
                    "template_bytes": int(b_cost.get("template_bytes", 4096)),
                    "operation": "一次 1:1 比较；需要先声明身份",
                },
            },
            "scheme_c": {
                "label": "方案 C：CKKS 密态相似度（LFW）",
                "task_effect": {
                    "task_success_rate": float(c_agg["task_success_rate"]),
                    "balanced_accuracy": float(c_agg["balanced_accuracy"]),
                    "far": float(c_agg["far"]),
                    "frr": float(c_agg["frr"]),
                    "rank1_accuracy": None,
                    "auc": raw_auc,
                    "max_score_error_vs_plaintext": float(c_agg["max_score_error_vs_plaintext"]),
                },
                "privacy": {
                    "raw_enrollment_stored": False,
                    "server_sees_plaintext_template": False,
                    "revocable_by_key_destroy": False,
                    "real_encryption_evidence": True,
                    "backend": "TenSEAL-CKKS",
                    "identification_scope": "1:1（声明身份 + 512 维密态比对）",
                    "note": "真实 LFW 原始 512 维特征 + 真实 TenSEAL-CKKS",
                },
                "fairness": {
                    "normal_frr": float(c_fair["by_condition"]["normal"]["frr"]),
                    "low_quality_frr": float(c_fair["by_condition"]["low_quality"]["frr"]),
                    "frr_gap": float(c_fair["max_group_frr_gap"]),
                },
                "cost": {
                    "avg_latency_ms": float(c_agg["mean_server_ms"]),
                    "total_roundtrip_ms": float(c_agg["mean_total_ms"]),
                    "template_bytes": int(c_agg["template_ciphertext_bytes"]),
                    "operation": "终端加密 + 服务端密文内积 + 终端解密",
                },
            },
        },
    }
    return result


def main() -> int:
    result = build()
    out = ROOT / "results" / "lfw_evaluation.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    snap = ROOT / "HTML" / "js" / "snapshot.js"
    snap.parent.mkdir(parents=True, exist_ok=True)
    snap.write_text(
        "/* Offline preview only: copied from results/lfw_evaluation.json at build time.\n"
        "   Live mode reads GET /api/evaluation instead; this file never feeds calculations. */\n"
        "window.FACEID_SNAPSHOT = " + json.dumps(result, ensure_ascii=False, indent=2) + ";\n",
        encoding="utf-8",
    )
    print("written:", out)
    print("updated:", snap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

