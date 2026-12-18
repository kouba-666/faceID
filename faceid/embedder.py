"""特征提取接口与本地演示实现。

正式项目由成员 A 将 DemoProjectionEmbedder 替换为获准使用的
MobileFaceNet / ResNet + ArcFace 等轻量人脸特征模型；其余模块只依赖
embed(Image) -> 一维 L2 归一化 numpy 向量这一接口。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image

from .config import DEMO_SEED, EMBEDDING_DIM
from .similarity import normalize


class Embedder(Protocol):
    name: str

    def embed(self, image: Image.Image) -> np.ndarray:
        ...


@dataclass
class DemoProjectionEmbedder:
    """仅用于跑通工程链路的确定性像素投影，不是人脸识别模型。"""

    dim: int = EMBEDDING_DIM
    image_size: int = 32
    seed: int = DEMO_SEED
    name: str = "demo-pixel-projection"

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        input_dim = self.image_size * self.image_size
        self._projection = rng.normal(size=(self.dim, input_dim)) / np.sqrt(input_dim)

    def embed(self, image: Image.Image) -> np.ndarray:
        gray = image.convert("L").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        arr = np.asarray(gray, dtype=np.float64).reshape(-1) / 255.0
        arr = arr - arr.mean()
        return normalize(self._projection @ arr)

