"""LFW 真实照片的特征提取器（成员 A 主责）。

为什么必须用 ArcFace
--------------------
本模块最初实现的是无监督 PCA 白化投影（`LFWPCAEmbedder`），
在真实 LFW 上实测 **AUC 只有 0.63**（随机猜测是 0.5），
真人相似度均值 0.018、冒名 -0.008，两者几乎重叠，识别完全失效。

根本原因：PCA 保留的是**方差最大**的方向，而人脸识别需要的是**区分不同人**的方向。
LFW 是非约束人脸（姿态、光照、遮挡变化大），方差最大的方向恰恰是这些干扰因素，
身份信息被压到低方差维度里丢掉了。换成监督式 LDA 也只到 0.78，
提高分辨率到 125×125 也无改善——这是**线性方法的天花板**，不是调参能解决的。

因此本项目应使用 `ArcFaceEmbedder`（深度模型），实测 LFW 上 **AUC ≈ 0.98**。
`LFWPCAEmbedder` 仅作为「为什么不能用线性方法」的对照实验保留，
**不要用它产出报告里的任何指标**。

报告必须如实写明的局限
----------------------
- ArcFace 在 LFW 上的表现仍低于专门训练的 SOTA 模型；
- 本项目跳过人脸检测（依赖 LFW deepfunneled 已对齐的前提），
  真实门禁场景需要先做人脸检测与活体检测；
- 权重文件 167MB 超过 GitHub 单文件 100MB 限制，仓库以 20MB 分片
  （`w600k_r50.onnx.part00`…`part08`）分发，首次运行时由
  `ensure_model_file()` 自动拼接并校验 SHA256。

环境要求
--------
`onnxruntime` 只提供到 Python 3.13 的 wheel（实测 3.14 无 wheel）。
本项目用 conda 建了 Python 3.11 独立环境运行，见 README。
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from ..config import DEMO_SEED, EMBEDDING_DIM
from ..similarity import normalize

# 降采样尺寸：50x50 = 2500 维原始像素特征，PCA 后取 512 维
DEFAULT_IMAGE_SIZE = 50

# ArcFace R50 权重（InsightFace buffalo_l），大于 GitHub 100MB 单文件上限，
# 因此以 20MB 分片随仓库分发：models/w600k_r50.onnx.part00 … part08
MODEL_PATH = "models/w600k_r50.onnx"
MODEL_SIZE = 174_383_860
MODEL_SHA256 = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"


def ensure_model_file(model_path: str | Path = MODEL_PATH) -> Path:
    """确保 ArcFace 权重就位：缺失时用仓库里的分片自动拼接并校验 SHA256。

    仓库分片命名规则：`<model_path>.part00`、`.part01` …（按文件名排序拼接）。
    拼接先写到临时文件，校验通过后再原子替换，避免中途失败留下半截 onnx。
    """
    path = Path(model_path)
    if path.is_file():
        return path

    parts = sorted(path.parent.glob(path.name + ".part*"))
    if not parts:
        raise FileNotFoundError(
            f"找不到 ArcFace 权重：{path}，也没有分片文件 {path.name}.part*\n"
            "请确认已完整拉取仓库（git pull / git lfs 无需），或从\n"
            "https://hf-mirror.com/public-data/insightface 下载\n"
            "models/buffalo_l/w600k_r50.onnx 并放到 models/ 目录"
        )

    tmp = path.with_name(path.name + ".assembling")
    try:
        with open(tmp, "wb") as out:
            for part in parts:
                with open(part, "rb") as src:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
        size = tmp.stat().st_size
        if size != MODEL_SIZE:
            raise ValueError(
                f"拼接后的模型大小不符：{size} != {MODEL_SIZE} 字节，分片可能缺失或损坏"
            )
        digest = hashlib.sha256()
        with open(tmp, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise ValueError(
                f"拼接后的模型 SHA256 不符：{digest.hexdigest()} != {MODEL_SHA256}"
            )
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


def _to_pixel_vector(image: Image.Image, size: int) -> np.ndarray:
    """灰度图 → 居中化的像素向量（PCA 的输入）。"""
    gray = image.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float64).reshape(-1) / 255.0
    return arr - arr.mean()


@dataclass
class LFWPCAEmbedder:
    """PCA 白化投影 + L2 归一化。

    ⚠️ 实测 LFW 上 AUC 仅 0.63，不可用于产出报告指标。
    保留本类只为对照说明「为什么线性方法不够用」，以及在没装 onnxruntime 的
    环境里跑通流程。报告里的所有 FAR/FRR 必须来自 `ArcFaceEmbedder`。

    必须先 `fit()` 再 `embed()`。`fit()` 只能用 fit 组身份的照片，
    不能把 val/test 的照片放进来，否则特征提取器就泄露了测试集信息。
    """

    dim: int = EMBEDDING_DIM
    image_size: int = DEFAULT_IMAGE_SIZE
    seed: int = DEMO_SEED
    name: str = "lfw-pca-whitened"
    _mean: np.ndarray | None = field(default=None, init=False, repr=False)
    _components: np.ndarray | None = field(default=None, init=False, repr=False)
    _explained_variance: np.ndarray | None = field(default=None, init=False, repr=False)
    _fitted: bool = field(default=False, init=False, repr=False)

    def fit(self, images: list[Image.Image]) -> "LFWPCAEmbedder":
        """在给定的训练照片上拟合 PCA 白化投影。"""
        if len(images) < 2:
            raise ValueError("拟合 PCA 至少需要 2 张照片")

        matrix = np.vstack([_to_pixel_vector(img, self.image_size) for img in images])
        mean = matrix.mean(axis=0)
        centred = matrix - mean

        # 用 SVD 求主成分，避免 sklearn 版本差异
        _, singular_values, vt = np.linalg.svd(centred, full_matrices=False)
        n_components = min(self.dim, vt.shape[0])
        components = vt[:n_components]

        # 白化：除以各主成分的标准差，让每个维度贡献相当
        variances = (singular_values[:n_components] ** 2) / max(1, centred.shape[0] - 1)
        scales = np.sqrt(np.maximum(variances, 1e-12))

        self._mean = mean
        self._components = components / scales[:, None]
        self._explained_variance = variances
        self._fitted = True
        return self

    def embed(self, image: Image.Image) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("请先调用 fit() 再提取特征")
        vec = _to_pixel_vector(image, self.image_size)
        projected = self._components @ (vec - self._mean)
        return normalize(projected)

    def explained_variance_ratio(self) -> float:
        """前 dim 个主成分累计解释的方差比例，写进报告用。"""
        if not self._fitted or self._explained_variance is None:
            raise RuntimeError("请先调用 fit()")
        total = float(np.sum(self._explained_variance))
        return float(np.sum(self._explained_variance) / total) if total > 0 else 0.0

    @property
    def output_dim(self) -> int:
        return int(self._components.shape[0]) if self._components is not None else 0


@dataclass
class ArcFaceEmbedder:
    """ArcFace（ResNet50，InsightFace buffalo_l 的 w600k_r50）ONNX 推理。

    为什么直接用 onnxruntime 而不装 insightface
    --------------------------------------------
    insightface 在 Windows 上没有预编译 wheel，需要源码编译（依赖 Visual C++），
    很容易失败。而 LFW deepfunneled 是**已对齐裁剪**的人脸图，不需要人脸检测，
    因此可以跳过 insightface 的人脸检测管线，直接把 112×112 的图喂给识别模型。

    实测在 LFW 上 AUC ≈ 0.98（PCA 白化只有 0.63），是本项目应使用的特征提取器。

    依赖：onnxruntime（需 Python 3.10/3.11，3.14 无 wheel）+ 权重文件。
    权重获取：仓库已带 20MB 分片（`w600k_r50.onnx.part00`…`part08`），
             `ensure_model_file()` 首次运行自动拼接并校验 SHA256；
             原始来源 https://hf-mirror.com/public-data/insightface
    """

    model_path: str = MODEL_PATH
    name: str = "arcface-r50-onnx"
    _session: object = field(default=None, init=False, repr=False)
    _input_name: str = field(default="", init=False, repr=False)

    @staticmethod
    def available() -> bool:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return False
        return True

    def _ensure_session(self) -> None:
        if self._session is not None:
            return
        if not self.available():
            raise RuntimeError(
                "当前环境未安装 onnxruntime，无法使用 ArcFace 特征。\n"
                "请在 Python 3.10/3.11 环境中执行：pip install onnxruntime\n"
                "（Python 3.14 没有 onnxruntime 的 wheel）"
            )
        import onnxruntime as ort

        path = ensure_model_file(self.model_path)
        self._session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name

    def embed(self, image: Image.Image) -> np.ndarray:
        self._ensure_session()
        rgb = image.convert("RGB").resize((112, 112), Image.Resampling.BILINEAR)
        arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - 0.5) / 0.5
        tensor = arr.transpose(2, 0, 1)[None]
        out = self._session.run(None, {self._input_name: tensor})[0][0]
        return normalize(np.asarray(out, dtype=np.float64))

    def fit(self, images: list[Image.Image]) -> "ArcFaceEmbedder":
        """ArcFace 是预训练模型，不需要拟合；此方法仅为与 PCA 版接口一致。"""
        self._ensure_session()
        return self

    @property
    def output_dim(self) -> int:
        return 512

    def explained_variance_ratio(self) -> float:
        return 1.0


def build_embedder(kind: str = "arcface") -> object:
    """按名称返回特征提取器。默认用 ArcFace。"""
    if kind == "arcface":
        return ArcFaceEmbedder()
    if kind == "pca":
        return LFWPCAEmbedder()
    raise ValueError(f"未知的特征提取器：{kind}")
