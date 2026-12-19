"""LFW 公开数据加载与实验划分（成员 A 主责）。

为什么需要这个模块
------------------
仓库自带的 `faceid/demo_data.py` 直接在内存里造合成 embedding，只能验证代码链路，
不能作为正式实验结论。本模块把 LFW 公开照片加载成同样的 `DemoDataset` 结构，
使 `evaluation.py` 与 `app.py` 无需重写即可复用。

数据来源与许可（报告必须原样引用，提交前请自行截图官方页面留证）
------------------------------------------------------------------
- 数据集：Labeled Faces in the Wild (LFW)，University of Massachusetts Amherst
- 官方页面：https://vis-www.cs.umass.edu/lfw/
- 官方声明：publicly available for research purposes，未提供正式许可证文本
- 规模：13,233 张 / 5,749 人；其中 1,680 人有 2 张以上照片
- 本项目只使用 deepfunneled 对齐版本（250x250）
- 注意：部分二手来源把 LFW 标注为 LGPL-3.0，与官方表述不一致，报告中不得引用二手来源

合规约束
--------
- 题目明确要求不得使用真实学生照片，LFW 为公开人物照片，符合要求；
- LFW 的人名是真实姓名，本模块对外只暴露合成编号（S001…），不把真实姓名写进
  任何输出文件或界面，避免在报告与演示中扩散真实身份；
- 原始照片只放在 `data/raw/`，该目录已被 .gitignore 排除，不会入库。

防泄露设计（报告「验证依据」第 2 条要求阈值只在验证集上选）
--------------------------------------------------------------
身份被切成三组，互不重叠：
- fit  ：只用于拟合特征提取器（PCA），不参与任何指标计算；
- val  ：只用于选择阈值；
- test ：只在阈值冻结后计算最终指标。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from ..config import DEMO_SEED
from ..demo_data import DemoDataset, Probe

# LFW deepfunneled 官方压缩包解压后的目录名
LFW_DIR_NAME = "lfw-deepfunneled"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# 身份数量下限：门禁场景需要「1 张注册 + 至少 1 张现场探测」
MIN_IMAGES_PER_IDENTITY = 2


@dataclass(frozen=True)
class LFWIdentity:
    """一个 LFW 身份。name 是真实姓名，仅内部使用，不进入任何输出。"""

    name: str
    image_paths: tuple[Path, ...]


@dataclass(frozen=True)
class LFWSplit:
    """互不重叠的三组身份。"""

    fit: tuple[LFWIdentity, ...]
    val_enrolled: tuple[LFWIdentity, ...]
    val_intruders: tuple[LFWIdentity, ...]
    test_enrolled: tuple[LFWIdentity, ...]
    test_intruders: tuple[LFWIdentity, ...]

    def summary(self) -> dict[str, int]:
        return {
            "fit_identities": len(self.fit),
            "fit_images": sum(len(i.image_paths) for i in self.fit),
            "val_enrolled_identities": len(self.val_enrolled),
            "val_intruder_identities": len(self.val_intruders),
            "test_enrolled_identities": len(self.test_enrolled),
            "test_intruder_identities": len(self.test_intruders),
        }


def default_lfw_root() -> Path:
    """默认数据根目录：<项目根>/data/raw/lfw-deepfunneled。"""
    return Path(__file__).resolve().parents[2] / "data" / "raw" / LFW_DIR_NAME


def scan_lfw(root: Path | str | None = None) -> list[LFWIdentity]:
    """扫描 LFW 目录，返回照片数 >= 2 的身份，按姓名排序保证可复现。"""
    base = Path(root) if root is not None else default_lfw_root()
    if not base.is_dir():
        raise FileNotFoundError(
            f"找不到 LFW 目录：{base}\n"
            "请下载 lfw-deepfunneled.tgz 并解压到 data/raw/，"
            "使最终路径为 data/raw/lfw-deepfunneled/<人名>/<人名>_0001.jpg\n"
            "官方地址：https://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz"
        )

    identities: list[LFWIdentity] = []
    for person_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        images = tuple(
            sorted(
                p for p in person_dir.iterdir()
                if p.suffix.lower() in IMAGE_SUFFIXES
            )
        )
        if len(images) >= MIN_IMAGES_PER_IDENTITY:
            identities.append(LFWIdentity(name=person_dir.name, image_paths=images))

    if not identities:
        raise ValueError(
            f"{base} 下没有找到任何含 {MIN_IMAGES_PER_IDENTITY} 张以上照片的身份，"
            "请确认解压完整。"
        )
    return identities


def split_identities(
    identities: Sequence[LFWIdentity],
    n_fit: int = 400,
    n_val_enrolled: int = 60,
    n_val_intruders: int = 30,
    n_test_enrolled: int = 120,
    n_test_intruders: int = 60,
    seed: int = DEMO_SEED,
) -> LFWSplit:
    """把身份切成 fit / val / test 三组，组间不重叠。

    默认规模（1,680 个可用身份）下：fit 400 + val 90 + test 180 = 670，
    剩余身份不使用。数量不足时按比例缩小，保证函数在小数据集上也能跑通。
    """
    pool = list(identities)
    total_needed = (
        n_fit + n_val_enrolled + n_val_intruders + n_test_enrolled + n_test_intruders
    )
    if len(pool) < total_needed:
        # 按比例缩小，优先保证 test 组规模最大
        ratio = len(pool) / total_needed
        n_test_enrolled = max(2, int(n_test_enrolled * ratio))
        n_test_intruders = max(1, int(n_test_intruders * ratio))
        n_val_enrolled = max(2, int(n_val_enrolled * ratio))
        n_val_intruders = max(1, int(n_val_intruders * ratio))
        n_fit = max(1, len(pool) - (
            n_test_enrolled + n_test_intruders + n_val_enrolled + n_val_intruders
        ))

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool))
    shuffled = [pool[i] for i in order]

    cursor = 0

    def take(n: int) -> tuple[LFWIdentity, ...]:
        nonlocal cursor
        chunk = tuple(shuffled[cursor:cursor + n])
        cursor += n
        return chunk

    return LFWSplit(
        fit=take(n_fit),
        val_enrolled=take(n_val_enrolled),
        val_intruders=take(n_val_intruders),
        test_enrolled=take(n_test_enrolled),
        test_intruders=take(n_test_intruders),
    )


def load_image(path: Path) -> Image.Image:
    """读入一张照片并转成灰度（人脸识别只需亮度信息）。"""
    with Image.open(path) as img:
        return img.convert("L")


def quality_score(image: Image.Image) -> float:
    """用拉普拉斯方差估计清晰度，作为「低质量条件」的代理指标。

    重要说明（必须写进报告）：LFW 官方不提供画质或人群分组标签，
    这里的 low_quality 是本项目自己用清晰度算出来的**代理指标**，
    不是真实场景的弱光/模糊标签，也不能当作人口学分组的公平性证据。
    成员 B 的正式公平性口径应另行确定。
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    centre = arr[1:-1, 1:-1]
    laplacian = (
        4.0 * centre
        - arr[:-2, 1:-1]
        - arr[2:, 1:-1]
        - arr[1:-1, :-2]
        - arr[1:-1, 2:]
    )
    return float(np.var(laplacian))


def build_dataset(
    enrolled: Sequence[LFWIdentity],
    intruders: Sequence[LFWIdentity],
    embedder,
    id_prefix: str = "S",
    low_quality_quantile: float = 0.4,
) -> DemoDataset:
    """把一组身份变成与合成数据完全同构的 DemoDataset。

    每个已注册身份：第 1 张照片做注册样本（gallery），其余做现场探测样本（probes）。
    冒名身份：全部照片作为 intruder_probes，且不进入 gallery。

    身份编号一律使用合成编号（S001…），真实姓名不进入返回值。
    """
    if not enrolled:
        raise ValueError("enrolled 不能为空")

    gallery: dict[str, np.ndarray] = {}
    raw_probes: list[tuple[str, str, np.ndarray, float]] = []

    for idx, identity in enumerate(enrolled, start=1):
        uid = f"{id_prefix}{idx:03d}"
        images = [load_image(p) for p in identity.image_paths]
        vectors = [embedder.embed(img) for img in images]

        gallery[uid] = vectors[0]
        for i, (vec, img) in enumerate(zip(vectors[1:], images[1:]), start=1):
            raw_probes.append(
                (uid, f"{uid}-probe-{i:02d}", vec, quality_score(img))
            )

    # 按清晰度分位数划分 normal / low_quality
    scores = np.array([s for _, _, _, s in raw_probes], dtype=np.float64)
    cutoff = float(np.quantile(scores, low_quality_quantile)) if scores.size else 0.0

    probes = tuple(
        Probe(
            user_id=uid,
            sample_id=sample_id,
            embedding=vec,
            condition="low_quality" if score <= cutoff else "normal",
            is_intruder=False,
        )
        for uid, sample_id, vec, score in raw_probes
    )

    intruder_probes: list[Probe] = []
    for idx, identity in enumerate(intruders, start=1):
        fake_id = f"X{idx:03d}"
        for i, path in enumerate(identity.image_paths, start=1):
            img = load_image(path)
            intruder_probes.append(
                Probe(
                    user_id=fake_id,
                    sample_id=f"{fake_id}-intruder-{i:02d}",
                    embedding=embedder.embed(img),
                    condition="intruder",
                    is_intruder=True,
                )
            )

    return DemoDataset(
        identity_ids=tuple(gallery.keys()),
        gallery=gallery,
        probes=probes,
        intruder_probes=tuple(intruder_probes),
    )
