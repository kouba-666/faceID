/* Offline preview only: copied from results/evaluation.json at build time.
   Live mode reads GET /api/evaluation instead; this file never feeds calculations. */
window.FACEID_SNAPSHOT = {
  "metadata": {
    "project": "EXP5 T1 校园人脸识别门禁系统",
    "dataset": "synthetic-demo-embeddings",
    "is_synthetic": true,
    "warning": "合成演示数据仅用于验证框架和指标口径，不可作为正式实验结论。",
    "seed": 20261215,
    "threshold": 0.68,
    "n_identities": 6,
    "n_genuine_probes": 24,
    "n_intruder_probes": 4
  },
  "schemes": {
    "baseline": {
      "label": "原方案：1:N 明文识别",
      "task_effect": {
        "task_success_rate": 1.0,
        "balanced_accuracy": 1.0,
        "far": 0.0,
        "frr": 0.0,
        "rank1_accuracy": 1.0
      },
      "privacy": {
        "raw_enrollment_stored": true,
        "server_sees_plaintext_template": true,
        "revocable_by_key_destroy": false,
        "identification_scope": "1:N（全校检索）"
      },
      "fairness": {
        "normal_frr": 0.0,
        "low_quality_frr": 0.0,
        "frr_gap": 0.0
      },
      "cost": {
        "avg_latency_ms": 0.037853574862570634,
        "template_bytes": 4096,
        "operation": "一次 1:N 全库比较"
      }
    },
    "scheme_a": {
      "label": "方案 A：可撤销模板 + 密钥销毁",
      "task_effect": {
        "task_success_rate": 0.9285714285714286,
        "balanced_accuracy": 0.9583333333333333,
        "far": 0.0,
        "frr": 0.08333333333333333,
        "rank1_accuracy": null
      },
      "privacy": {
        "raw_enrollment_stored": false,
        "server_sees_plaintext_template": false,
        "revocable_by_key_destroy": true,
        "revocation_verified": true,
        "archived_backup_template_count": 1,
        "cross_key_similarity_abs": 0.1303020184552468
      },
      "fairness": {
        "normal_frr": 0.0,
        "low_quality_frr": 0.16666666666666666,
        "frr_gap": 0.16666666666666666
      },
      "cost": {
        "avg_latency_ms": 0.028946428626243557,
        "template_bytes": 2048,
        "key_bytes": 32,
        "operation": "每个候选身份一次带密钥投影 + 相似度"
      }
    },
    "scheme_b": {
      "label": "方案 B：1:1 声明式核验 + 替代通道",
      "task_effect": {
        "task_success_rate": 1.0,
        "balanced_accuracy": 1.0,
        "far": 0.0,
        "frr": 0.0,
        "rank1_accuracy": null
      },
      "privacy": {
        "raw_enrollment_stored": true,
        "server_sees_plaintext_template": true,
        "revocable_by_key_destroy": false,
        "identification_scope": "1:1（只核验声明身份）",
        "alternative_channel_verified": true
      },
      "fairness": {
        "normal_frr": 0.0,
        "low_quality_frr": 0.0,
        "frr_gap": 0.0
      },
      "cost": {
        "avg_latency_ms": 0.008271427109970577,
        "template_bytes": 4096,
        "operation": "一次 1:1 比对；需要校园卡/二维码声明身份"
      }
    },
    "scheme_c": {
      "label": "方案 C：CKKS 密态相似度",
      "task_effect": {
        "task_success_rate": 1.0,
        "balanced_accuracy": 1.0,
        "far": 0.0,
        "frr": 0.0,
        "rank1_accuracy": null,
        "max_score_error_vs_plaintext": 1.1953072857062708e-06,
        "auc": 1.0
      },
      "privacy": {
        "raw_enrollment_stored": false,
        "server_sees_plaintext_template": false,
        "revocable_by_key_destroy": false,
        "real_encryption_evidence": true,
        "backend": "TenSEAL-CKKS",
        "note": "真实 CKKS 密态计算"
      },
      "fairness": {
        "normal_frr": 0.0,
        "low_quality_frr": 0.0,
        "frr_gap": 0.0
      },
      "cost": {
        "avg_latency_ms": 11.554560713453352,
        "total_roundtrip_ms": 16.40292857025218,
        "template_bytes": 331416,
        "operation": "客户端加密 + 服务端密文内积 + 客户端/闸机解密"
      },
      "preview_hex": "0a02800412ed9e145ea11004030200006d0f05000000000028b52ffda0610006"
    }
  }
};
