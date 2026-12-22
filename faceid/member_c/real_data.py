"""成员 C 的真实数据接入：复用成员 A 的 LFW 划分与 ArcFace 特征。

为什么单独一个模块：
    C 的密态比对本身不关心数据来源（``TenSEALMatcher`` 的构造不依赖向量维度，
    512 维与 256 维都能直接加密），因此真实数据接入只需要「把 A 已经做好的
    ``DemoDataset`` 拿过来」。这里把加载、1:1 冒名分配、密态打分与探针挑选
    集中起来，供 ``demo.py``（C 单独）与 ``combo.py``（A+C 组合）共用，
    避免两处各写一份导致口径漂移。

口径约定（与成员 A 的报告保持一致）：
    - 阈值只在验证集上选，选定后冻结再用于测试集；
    - 冒名得分按 **1:1** 口径计算：冒名者只与声称的身份比一次，
      而不是对全部注册模板取最大值（1:N 会系统性抬高 FAR）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..config import DEMO_SEED
from ..demo_data import DemoDataset, Probe
from ..similarity import cosine_similarity


def claimed_intruder_ids(identity_ids: Sequence[str], n: int) -> list[str]:
    """把 n 个冒名样本轮流分配给已注册身份，模拟「冒名者声称自己是某人」。

    这是 1:1 口径的实现：每个冒名样本只与一个声称身份比对一次。
    """
    ids = list(identity_ids)
    if not ids:
        raise ValueError("identity_ids 不能为空")
    return [ids[i % len(ids)] for i in range(n)]


def pick_genuine_probe(ds: DemoDataset) -> tuple[str, Probe]:
    """挑一个用于场景演示与性能基准的真人探针，返回 ``(user_id, probe)``。

    优先选「有 normal 样本」的身份，这样演示场景与合成数据一致。
    真实 LFW 数据下不能假设第一个身份一定有 normal 探针——``build_dataset``
    按清晰度分位数划分 normal / low_quality，照片少的身份可能全部落在
    low_quality，直接 ``next(...)`` 会抛 ``StopIteration``。
    """
    if not ds.probes:
        raise ValueError("数据集没有任何真人探针")

    for uid in ds.identity_ids:
        for probe in ds.probes:
            if probe.user_id == uid and probe.condition == "normal":
                return uid, probe

    # 全部身份都只有 low_quality 探针时退而求其次
    first = ds.probes[0]
    return first.user_id, first


def load_lfw_datasets(
    lfw_root: Path | str | None = None,
    seed: int = DEMO_SEED,
    embedder_kind: str = "arcface",
) -> dict[str, Any]:
    """加载 LFW 并返回与合成数据完全同构的 val / test ``DemoDataset``。

    划分与特征提取全部复用成员 A 的实现，保证 C 的真实结果与 A 的报告
    用的是同一批身份、同一套划分与同一个特征提取器，可以横向比较。
    """
    from ..member_a.lfw_data import (
        build_dataset,
        default_lfw_root,
        load_image,
        scan_lfw,
        split_identities,
    )

    identities = scan_lfw(lfw_root)
    split = split_identities(identities, seed=seed)

    if embedder_kind == "arcface":
        from ..member_a.lfw_embedder import ArcFaceEmbedder

        embedder: Any = ArcFaceEmbedder()
        # 与成员 A 的 demo 保持一致：提前建好 ONNX 会话，缺权重时立刻报错
        embedder._ensure_session()
    elif embedder_kind == "pca":
        from ..member_a.lfw_embedder import LFWPCAEmbedder

        fit_images = [
            load_image(path) for identity in split.fit for path in identity.image_paths
        ]
        embedder = LFWPCAEmbedder(seed=seed).fit(fit_images)
    else:
        raise ValueError(f"未知的特征提取器：{embedder_kind}")

    val_ds = build_dataset(split.val_enrolled, split.val_intruders, embedder)
    test_ds = build_dataset(split.test_enrolled, split.test_intruders, embedder)

    return {
        "root": str(lfw_root if lfw_root is not None else default_lfw_root()),
        "total_identities_with_2plus": len(identities),
        "split": split.summary(),
        "embedder_kind": embedder_kind,
        "embedder_name": str(getattr(embedder, "name", embedder_kind)),
        # output_dim 在两个提取器上都是 @property，不是方法
        "embedder_output_dim": int(getattr(embedder, "output_dim", 0)),
        "val_ds": val_ds,
        "test_ds": test_ds,
    }


def encrypted_scores(matcher: Any, ds: DemoDataset) -> dict[str, list[float]]:
    """对整个数据集跑一遍密态比对，返回真人 / 冒名（1:1）的密文分数。

    用于在验证集上选阈值。分数取自 **密态解密结果** 而不是明文余弦，
    这样选出的阈值就是 C 自己的口径（密文与明文误差在 1e-6 量级，
    两者选出的阈值实际上相同，但用密文分数更诚实）。
    """
    genuine: list[float] = []
    for probe in ds.probes:
        artifact = matcher.compare(ds.gallery[probe.user_id], probe.embedding)
        genuine.append(float(artifact.score))

    impostor: list[float] = []
    for uid, probe in zip(
        claimed_intruder_ids(ds.identity_ids, len(ds.intruder_probes)),
        ds.intruder_probes,
    ):
        artifact = matcher.compare(ds.gallery[uid], probe.embedding)
        impostor.append(float(artifact.score))

    return {"genuine": genuine, "impostor": impostor}


def plaintext_scores(ds: DemoDataset) -> dict[str, list[float]]:
    """明文余弦口径的真人 / 冒名（1:1）分数，用于对照与阈值选择。"""
    genuine = [
        float(cosine_similarity(ds.gallery[p.user_id], p.embedding)) for p in ds.probes
    ]
    impostor = [
        float(cosine_similarity(ds.gallery[uid], p.embedding))
        for uid, p in zip(
            claimed_intruder_ids(ds.identity_ids, len(ds.intruder_probes)),
            ds.intruder_probes,
        )
    ]
    return {"genuine": genuine, "impostor": impostor}


def top1_genuine_scores(ds: DemoDataset) -> list[float]:
    """1:N 口径的真人 top-1 分数：对该探针与全部注册模板取最高分。

    这是成员 A 报告里「原方案（明文）」的真人分数口径（``BaselineMatcher.identify``
    返回的 ``top_score``）。与 C 的 1:1 口径不能直接比较——对 N 个模板取最大值会
    系统性抬高真人分数（实测验证集上均值高约 0.03，最小值从 0.02 抬到 0.15），
    从而选出更高的阈值、得到更低的 FAR。两种口径的差异本身就是方案 B
    「1:1 声明式核验」价值的直接证据。
    """
    return [
        max(float(cosine_similarity(p.embedding, t)) for t in ds.gallery.values())
        for p in ds.probes
    ]


def dataset_summary(ds: DemoDataset) -> dict[str, Any]:
    """数据集规模摘要，写进证据 JSON 便于复查。"""
    dims = {int(np.asarray(v).size) for v in ds.gallery.values()}
    return {
        "n_identities": len(ds.identity_ids),
        "n_genuine_probes": len(ds.probes),
        "n_intruder_probes": len(ds.intruder_probes),
        "embedding_dim": sorted(dims)[0] if dims else 0,
        "conditions": sorted({p.condition for p in ds.probes}),
    }
