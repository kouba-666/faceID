"""成员 A 的独立实操演示与自检脚本。

运行：
    python -m faceid.member_a                    # 自动：有 LFW 用 LFW，没有则用合成数据
    python -m faceid.member_a --json             # 只输出 JSON
    python -m faceid.member_a --output faceid/member_a/evidence/demo_results.json
    python -m faceid.member_a --lfw-root D:\\data\\lfw-deepfunneled

演示内容对应 `docs/ROLES_AND_TASKS.md` 要求的 5 步实操展示：
1. 展示一个学生的原始特征与保护模板；
2. 销毁密钥（毕业/撤回同意）；
3. 旧模板仍在归档但核验被拒绝；
4. 重新采集并签发新模板，恢复通行；
5. 数据证据：准确率变化、模板字节、销毁前后结果、跨密钥不可关联相似度。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

from ..config import DEFAULT_THRESHOLD, DEMO_SEED, TEMPLATE_DIM
from ..demo_data import DemoDataset, build_demo_dataset
from ..similarity import cosine_similarity
from .evaluation_a import evaluate_on_dataset, run_full_evaluation
from .lfw_data import default_lfw_root, scan_lfw, split_identities, build_dataset
from .lfw_embedder import LFWPCAEmbedder
from .template import CancelableTemplateEngine


def _load_lfw_splits(root: Path | None, seed: int, embedder_kind: str = "arcface") -> dict[str, Any] | None:
    """尝试加载 LFW 并准备特征提取器；数据不在就返回 None。"""
    try:
        identities = scan_lfw(root)
    except (FileNotFoundError, ValueError) as exc:
        return {"available": False, "reason": str(exc)}

    split = split_identities(identities, seed=seed)

    from .lfw_data import load_image
    from .lfw_embedder import ArcFaceEmbedder, LFWPCAEmbedder

    if embedder_kind == "arcface":
        embedder = ArcFaceEmbedder()
        try:
            embedder._ensure_session()
        except (RuntimeError, FileNotFoundError) as exc:
            return {"available": False, "reason": str(exc)}
    else:
        fit_images = [
            load_image(p) for identity in split.fit for p in identity.image_paths
        ]
        embedder = LFWPCAEmbedder(seed=seed).fit(fit_images)

    val_ds = build_dataset(split.val_enrolled, split.val_intruders, embedder)
    test_ds = build_dataset(split.test_enrolled, split.test_intruders, embedder)

    return {
        "available": True,
        "root": str(root or default_lfw_root()),
        "total_identities_with_2plus": len(identities),
        "split": split.summary(),
        "embedder": embedder,
        "val_ds": val_ds,
        "test_ds": test_ds,
    }


def run_demo_audit(
    seed: int = DEMO_SEED,
    threshold: float = DEFAULT_THRESHOLD,
    lfw_root: Path | None = None,
    embedder_kind: str = "arcface",
) -> dict[str, Any]:
    """运行成员 A 的一整套可复现演示，返回 JSON 可序列化字典。"""
    lfw = _load_lfw_splits(lfw_root, seed, embedder_kind)

    if lfw and lfw["available"]:
        data_source = "LFW-deepfunneled"
        is_synthetic = False
        embedder = lfw["embedder"]
        val_ds: DemoDataset = lfw["val_ds"]
        test_ds: DemoDataset = lfw["test_ds"]
        evaluation = run_full_evaluation(val_ds, test_ds)
        # 用验证集选出的阈值做 5 步演示
        demo_threshold = evaluation["threshold_selection"]["scheme_a"]["threshold"]
        demo_ds = test_ds
        embedder_meta = {
            "name": embedder.name,
            "output_dim": embedder.output_dim,
            "note": (
                "ArcFace ResNet50（InsightFace buffalo_l w600k_r50），ONNX 推理；"
                "LFW deepfunneled 已对齐，故跳过人脸检测"
                if embedder_kind == "arcface"
                else "⚠️ PCA 白化，实测 AUC 仅 0.63，不可用于报告指标"
            ),
        }
        data_meta = {
            "root": lfw["root"],
            "identities_with_2plus_images": lfw["total_identities_with_2plus"],
            "split": lfw["split"],
        }
    else:
        data_source = "synthetic-demo-embeddings"
        is_synthetic = True
        demo_ds = build_demo_dataset(seed=seed)
        val_ds = demo_ds
        test_ds = demo_ds
        evaluation = evaluate_on_dataset(demo_ds, threshold, threshold)
        demo_threshold = threshold
        embedder_meta = {
            "name": "none (synthetic)",
            "note": "合成 embedding，未使用任何真实照片或特征提取器",
        }
        data_meta = {"reason": lfw["reason"] if lfw else "未指定 LFW 路径"}
    # ---- 5 步实操演示（始终在真实/合成数据上跑一遍，保证流程可验证）----
    engine = CancelableTemplateEngine(
        template_dim=TEMPLATE_DIM,
        threshold=demo_threshold,
        deterministic_key_seed=b"exp5-demo-audit-v1",
    )
    for uid, emb in demo_ds.gallery.items():
        engine.enroll(uid, emb)

    uid = demo_ds.identity_ids[0]
    probe = next(
        p for p in demo_ds.probes if p.user_id == uid and p.condition == "normal"
    )
    raw_embedding = demo_ds.gallery[uid]
    record = engine.templates[uid]

    step1 = {
        "user_id": uid,
        "sample_id": probe.sample_id,
        "raw_embedding_preview": [round(float(x), 4) for x in raw_embedding[:8]],
        "raw_embedding_dim": int(raw_embedding.size),
        "protected_template_preview": [round(float(x), 4) for x in record.vector[:8]],
        "protected_template_dim": int(record.vector.size),
        "key_version": record.key_version,
        "note": "数据库只保存投影后的模板；原始特征不落库",
    }

    before = engine.verify(uid, probe.embedding)

    # 步骤 2：销毁密钥
    revoked = engine.revoke(uid)
    after_revoke = engine.verify(uid, probe.embedding)

    # 步骤 3：旧模板仍在归档
    archived_count = engine.archived_template_count(uid)
    archived_vector_norm = float(np.linalg.norm(engine.archived[uid][-1].vector))

    # 步骤 4：重新签发
    reissued = engine.reissue(uid, demo_ds.gallery[uid])
    after_reissue = engine.verify(uid, probe.embedding)

    # 步骤 5：跨密钥不可关联
    key_a = bytes([7]) * 32
    key_b = bytes([19]) * 32
    t_a = engine.transform(raw_embedding, "link-test", key_a, 1)
    t_b = engine.transform(raw_embedding, "link-test", key_b, 1)
    cross_key_similarity = abs(cosine_similarity(t_a, t_b))

    # 同一把密钥下，同一人的两个样本应保持高相似（证明模板仍可用）
    same_key_similarity = abs(cosine_similarity(
        engine.transform(raw_embedding, "link-test", key_a, 1),
        engine.transform(probe.embedding, "link-test", key_a, 1),
    ))

    step5 = {
        "cross_key_similarity_abs": float(cross_key_similarity),
        "same_key_similarity_abs": float(same_key_similarity),
        "note": "跨密钥接近 0 说明旧模板与新模板不可关联；同密钥高说明模板仍可比对",
    }

    checks = {
        "template_is_not_raw": bool(record.vector.size != raw_embedding.size),
        "verify_before_revoke_accepted": bool(before.accepted),
        "revoke_succeeded": bool(revoked),
        "verify_after_revoke_rejected": bool(not after_revoke.accepted),
        "archived_template_still_exists": bool(archived_count >= 1),
        "reissue_uses_new_key_version": bool(reissued.key_version > record.key_version),
        "verify_after_reissue_accepted": bool(after_reissue.accepted),
        "cross_key_not_linkable": bool(cross_key_similarity < 0.35),
    }

    result: dict[str, Any] = {
        "metadata": {
            "member": "A",
            "scheme": "可撤销模板 + 密钥销毁",
            "dataset": data_source,
            "is_synthetic": is_synthetic,
            "warning": (
                "合成演示结果仅用于验证成员 A 的流程与代码，不能作为正式实验结论。"
                if is_synthetic
                else "本结果基于 LFW 公开照片的真实测量。"
            ),
            "seed": seed,
            "demo_threshold": demo_threshold,
            "template_dim": TEMPLATE_DIM,
            "embedder": embedder_meta,
            "data": data_meta,
        },
        "step1_raw_vs_protected": step1,
        "step2_revoke": {
            "revoked": bool(revoked),
            "before_score": before.score,
            "before_accepted": bool(before.accepted),
        },
        "step3_archived_template": {
            "archived_count": archived_count,
            "after_revoke_score": after_revoke.score,
            "after_revoke_accepted": bool(after_revoke.accepted),
            "after_revoke_status": after_revoke.status,
            "archived_vector_norm": round(archived_vector_norm, 6),
            "note": "归档备份里旧模板向量仍完整存在，但因密钥已销毁而无法参与比对",
        },
        "step4_reissue": {
            "new_key_version": reissued.key_version,
            "after_reissue_score": after_reissue.score,
            "after_reissue_accepted": bool(after_reissue.accepted),
        },
        "step5_evidence": step5,
        "evaluation": evaluation,
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    return result


def _print_human_summary(result: dict[str, Any]) -> None:
    meta = result["metadata"]
    print("=== 成员 A 实操演示：可撤销模板 + 密钥销毁 ===")
    print(f"数据：{meta['dataset']}（{'合成演示' if meta['is_synthetic'] else '真实照片'}）")
    print(f"阈值：{meta['demo_threshold']:.2f} ｜ 模板维度：{meta['template_dim']}")
    print(f"特征提取器：{meta['embedder']['name']}")
    print()

    s1 = result["step1_raw_vs_protected"]
    print("[1] 原始特征 vs 保护模板")
    print(f"  原始特征前 8 维（{s1['raw_embedding_dim']} 维）：{s1['raw_embedding_preview']}")
    print(f"  保护模板前 8 维（{s1['protected_template_dim']} 维）：{s1['protected_template_preview']}")
    print(f"  密钥版本：v{s1['key_version']}")
    print()

    s2 = result["step2_revoke"]
    s3 = result["step3_archived_template"]
    print("[2] 销毁密钥（毕业/撤回同意）")
    print(f"  撤销前：score={s2['before_score']:.3f} accepted={s2['before_accepted']}")
    print(f"  撤销后：score={s3['after_revoke_score']} accepted={s3['after_revoke_accepted']} "
          f"status={s3['after_revoke_status']}")
    print(f"  归档中旧模板数：{s3['archived_count']}（向量仍完整，模长={s3['archived_vector_norm']}）")
    print()

    s4 = result["step4_reissue"]
    print("[3] 重新采集并签发新模板")
    print(f"  新密钥版本：v{s4['new_key_version']}")
    print(f"  重发后：score={s4['after_reissue_score']:.3f} accepted={s4['after_reissue_accepted']}")
    print()

    s5 = result["step5_evidence"]
    print("[4] 不可关联性证据")
    print(f"  跨密钥相似度：{s5['cross_key_similarity_abs']:.4f}（应接近 0）")
    print(f"  同密钥相似度：{s5['same_key_similarity_abs']:.4f}（应较高）")
    print()

    ev = result["evaluation"].get("test_results", result["evaluation"])
    print("[5] 指标对比（原方案 vs 方案 A）")
    b, a = ev["baseline"], ev["scheme_a"]
    print(f"  原方案：阈值={b['threshold']:.2f} FAR={b['far']:.3f} FRR={b['frr']:.3f} "
          f"success={b['task_success_rate']:.3f} 模板={b['template_bytes']}B")
    print(f"  方案A ：阈值={a['threshold']:.2f} FAR={a['far']:.3f} FRR={a['frr']:.3f} "
          f"success={a['task_success_rate']:.3f} 模板={a['template_bytes']}B "
          f"密钥={a['key_bytes']}B")
    rev = a["revocation"]
    print(f"  撤销验证：{rev['before_revoke_accepted']} → {rev['after_revoke_accepted']} "
          f"→ {rev['after_reissue_accepted']} "
          f"（verified={rev['revocation_verified']}）")
    print()

    print("[6] 自检：")
    for key, value in result["checks"].items():
        print(f"  [{'PASS' if value else 'FAIL'}] {key}")
    print(f"  总体：{'全部通过' if result['all_passed'] else '存在失败项'}")

    if meta["is_synthetic"]:
        print()
        print("⚠️ 当前为合成数据自检。正式实验请把 LFW 解压到 data/raw/ 后重跑。")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="成员 A 方案演示与自检")
    parser.add_argument("--json", action="store_true", help="只输出 JSON")
    parser.add_argument("--output", type=Path, help="可选：把 JSON 结果写入文件")
    parser.add_argument("--lfw-root", type=Path, help="可选：LFW 数据根目录")
    parser.add_argument(
        "--embedder",
        choices=("arcface", "pca"),
        default="arcface",
        help="特征提取器：arcface（默认，需 onnxruntime）或 pca（对照实验，AUC 仅 0.63）",
    )
    parser.add_argument("--seed", type=int, default=DEMO_SEED, help="随机种子")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    result = run_demo_audit(
        seed=args.seed, lfw_root=args.lfw_root, embedder_kind=args.embedder
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        if not args.json:
            print(f"已写入：{args.output}")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        _print_human_summary(result)
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
