/* Offline preview only: copied from results/lfw_evaluation.json at build time.
   Live mode reads GET /api/evaluation instead; this file never feeds calculations. */
window.FACEID_SNAPSHOT = {
  "metadata": {
    "project": "EXP5 T1 校园人脸识别门禁系统",
    "dataset": "LFW-deepfunneled",
    "is_synthetic": false,
    "warning": "LFW-deepfunneled 公开照片 + ArcFace R50 的真实测量；各方案阈值仅在验证集上选择后冻结，测试集为 120 个已注册身份（460 真人 probes）+ 60 个冒名身份（293 冒名 probes）；方案 C 使用真实 TenSEAL-CKKS。",
    "seed": 20261215,
    "threshold": null,
    "threshold_summary": "基线 0.28 · A 0.23 · B 0.22 · C 0.22",
    "threshold_note": "各方案阈值在各自验证集上按 max_balanced_accuracy 选择后冻结",
    "thresholds": {
      "baseline": 0.28000000000000114,
      "scheme_a": 0.2300000000000011,
      "scheme_b": 0.22000000000000108,
      "scheme_c": 0.22000000000000108
    },
    "n_identities": 120,
    "n_intruder_identities": 60,
    "n_genuine_probes": 460,
    "n_intruder_probes": 293,
    "data_split": {
      "fit_identities": 400,
      "val_enrolled_identities": 60,
      "val_intruder_identities": 30,
      "test_enrolled_identities": 120,
      "test_intruder_identities": 60,
      "n_val_probes": 166,
      "n_val_intruder_probes": 177
    },
    "embedder": {
      "name": "arcface-r50-onnx",
      "output_dim": 512,
      "note": "InsightFace buffalo_l w600k_r50，ONNX Runtime CPU"
    },
    "sources": [
      "faceid/member_a/evidence/demo_results.json",
      "faceid/member_b/evidence/demo_results.json",
      "faceid/member_c/evidence/demo_results.json"
    ],
    "protocol": "同一 LFW val/test 划分；阈值验证集选择后冻结；A baseline 1:1、A 可撤销模板、B 声明式 1:1、C 原始 512 维 CKKS 密态比对。"
  },
  "schemes": {
    "baseline": {
      "label": "原方案：1:N 明文识别（LFW）",
      "task_effect": {
        "task_success_rate": 0.9707835325365206,
        "balanced_accuracy": 0.9736088440421428,
        "far": 0.013651877133105802,
        "frr": 0.0391304347826087,
        "rank1_accuracy": 0.7347826086956522,
        "auc": 0.9951253895236682
      },
      "privacy": {
        "raw_enrollment_stored": true,
        "server_sees_plaintext_template": true,
        "revocable_by_key_destroy": false,
        "identification_scope": "1:N（全校检索）"
      },
      "fairness": {
        "normal_frr": 0.018115942028985508,
        "low_quality_frr": 0.07065217391304347,
        "frr_gap": 0.05253623188405797
      },
      "cost": {
        "avg_latency_ms": 1.0952531208154643,
        "template_bytes": 4096,
        "operation": "一次 1:N 全库比较（A 表格按 1:1 冒名口径报告）"
      }
    },
    "scheme_a": {
      "label": "方案 A：可撤销模板 + 密钥销毁（LFW）",
      "task_effect": {
        "task_success_rate": 0.8764940239043825,
        "balanced_accuracy": 0.8691756937231043,
        "far": 0.16382252559726962,
        "frr": 0.09782608695652174,
        "rank1_accuracy": null,
        "auc": 0.9532942573082059
      },
      "privacy": {
        "raw_enrollment_stored": false,
        "server_sees_plaintext_template": false,
        "revocable_by_key_destroy": true,
        "revocation_verified": true,
        "archived_backup_template_count": 1,
        "cross_key_similarity_abs": 0.06051363333483917,
        "identification_scope": "1:1（声明身份 + 256 维保护模板）"
      },
      "fairness": {
        "normal_frr": 0.09057971014492754,
        "low_quality_frr": 0.10869565217391304,
        "frr_gap": 0.018115942028985504
      },
      "cost": {
        "avg_latency_ms": 0.04301726429444224,
        "template_bytes": 2048,
        "key_bytes": 32,
        "operation": "一次 256 维可撤销模板比较"
      }
    },
    "scheme_b": {
      "label": "方案 B：1:1 声明式核验 + 替代通道（LFW）",
      "task_effect": {
        "task_success_rate": 0.9083665338645418,
        "balanced_accuracy": 0.9033165158035317,
        "far": 0.11945392491467577,
        "frr": 0.07391304347826089,
        "rank1_accuracy": null,
        "auc": 0.9722362368303903
      },
      "privacy": {
        "raw_enrollment_stored": true,
        "server_sees_plaintext_template": true,
        "revocable_by_key_destroy": false,
        "identification_scope": "1:1（只核验声明身份）",
        "alternative_channel_verified": true
      },
      "fairness": {
        "normal_frr": 0.061594202898550776,
        "low_quality_frr": 0.09239130434782605,
        "frr_gap": 0.030797101449275277
      },
      "cost": {
        "avg_latency_ms": 0.007629614298022878,
        "template_bytes": 4096,
        "operation": "一次 1:1 比较；需要先声明身份"
      }
    },
    "scheme_c": {
      "label": "方案 C：CKKS 密态相似度（LFW）",
      "task_effect": {
        "task_success_rate": 0.9083665338645418,
        "balanced_accuracy": 0.9033165158035317,
        "far": 0.11945392491467577,
        "frr": 0.07391304347826087,
        "rank1_accuracy": null,
        "auc": 0.9722362368303903,
        "max_score_error_vs_plaintext": 2.189388565332351e-06
      },
      "privacy": {
        "raw_enrollment_stored": false,
        "server_sees_plaintext_template": false,
        "revocable_by_key_destroy": false,
        "real_encryption_evidence": true,
        "backend": "TenSEAL-CKKS",
        "identification_scope": "1:1（声明身份 + 512 维密态比对）",
        "note": "真实 LFW 原始 512 维特征 + 真实 TenSEAL-CKKS"
      },
      "fairness": {
        "normal_frr": 0.06159420289855073,
        "low_quality_frr": 0.09239130434782608,
        "frr_gap": 0.030797101449275353
      },
      "cost": {
        "avg_latency_ms": 10.433467994456441,
        "total_roundtrip_ms": 14.763361355104294,
        "template_bytes": 331360,
        "operation": "终端加密 + 服务端密文内积 + 终端解密"
      }
    }
  }
};
