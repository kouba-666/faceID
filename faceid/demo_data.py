"""可重复的合成演示数据。

注意：这里直接构造模拟 embedding，是为了在未下载真实人脸数据/模型时
先跑通全链路；结果只能用于检查代码，不能作为正式实验精度写进报告。
正式实验由成员 A 替换成 LFW/CelebA 子集 + 真实人脸特征模型。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    DEMO_IDENTITIES,
    DEMO_INTRUDER_IDENTITIES,
    DEMO_INTRUDER_PROBES_PER_IDENTITY,
    DEMO_LOW_QUALITY_PROBES,
    DEMO_NORMAL_PROBES,
    DEMO_SEED,
    EMBEDDING_DIM,
)
from .similarity import normalize


@dataclass(frozen=True)
class Probe:
    user_id: str
    sample_id: str
    embedding: np.ndarray
    condition: str
    is_intruder: bool = False


@dataclass(frozen=True)
class DemoDataset:
    identity_ids: tuple[str, ...]
    gallery: dict[str, np.ndarray]
    probes: tuple[Probe, ...]
    intruder_probes: tuple[Probe, ...]


def build_demo_dataset(
    seed: int = DEMO_SEED,
    dim: int = EMBEDDING_DIM,
    n_identities: int = DEMO_IDENTITIES,
) -> DemoDataset:
    """构造 6 个已注册身份 + 2 个未注册冒名身份。"""
    rng = np.random.default_rng(seed)
    identity_ids = tuple(f"S{i:02d}" for i in range(1, n_identities + 1))

    bases = {uid: normalize(rng.normal(size=dim)) for uid in identity_ids}
    gallery: dict[str, np.ndarray] = {}
    probes: list[Probe] = []

    for uid in identity_ids:
        base = bases[uid]
        # 注册样本：轻微扰动
        gallery[uid] = normalize(base + 0.10 * normalize(rng.normal(size=dim)))

        for i in range(DEMO_NORMAL_PROBES):
            vec = normalize(base + 0.33 * normalize(rng.normal(size=dim)))
            probes.append(
                Probe(uid, f"{uid}-normal-{i + 1}", vec, "normal")
            )

        for i in range(DEMO_LOW_QUALITY_PROBES):
            # 模拟低质量/弱光条件：噪声更大，错误率更高
            vec = normalize(base + 0.98 * normalize(rng.normal(size=dim)))
            probes.append(
                Probe(uid, f"{uid}-low_quality-{i + 1}", vec, "low_quality")
            )

    intruders: list[Probe] = []
    for idx in range(DEMO_INTRUDER_IDENTITIES):
        fake_id = f"X{idx + 1:02d}"
        base = normalize(rng.normal(size=dim))
        for i in range(DEMO_INTRUDER_PROBES_PER_IDENTITY):
            vec = normalize(base + 0.25 * normalize(rng.normal(size=dim)))
            intruders.append(
                Probe(fake_id, f"{fake_id}-intruder-{i + 1}", vec, "intruder", True)
            )

    return DemoDataset(
        identity_ids=identity_ids,
        gallery=gallery,
        probes=tuple(probes),
        intruder_probes=tuple(intruders),
    )





