"""成员 C 的独立优化方案：同态加密（CKKS）密态相似度。

流程：
1. 闸机终端把现场特征归一化后加密成 CKKS 密文；
2. 服务端只持有密文模板，并在密文上计算内积（L2 归一化后等于余弦相似度）；
3. 服务端返回密文分数，闸机端解密得到相似度并决定是否开门。

如果当前环境未安装 TenSEAL，SimulationMatcher 只用于跑通界面/流程，
它不是加密实现，结果会明确标记为 secure=False，绝不能当作隐私实验证据。
"""

from __future__ import annotations

import hashlib
import importlib.util
import time
from dataclasses import dataclass

import numpy as np

from ..similarity import cosine_similarity, normalize


@dataclass(frozen=True)
class MatchArtifact:
    score: float
    server_ms: float
    total_ms: float
    artifact_bytes: int
    preview_bytes: bytes
    backend: str
    is_secure: bool
    note: str


def tenseal_available() -> bool:
    return importlib.util.find_spec("tenseal") is not None


class TenSEALMatcher:
    name = "TenSEAL-CKKS"
    is_secure = True

    def __init__(self, poly_modulus_degree: int = 8192) -> None:
        try:
            import tenseal as ts
        except Exception as exc:  # pragma: no cover - 取决于用户环境
            raise RuntimeError(
                "未安装 TenSEAL。请在 Python 3.10/3.11 独立环境中安装 requirements-optional.txt"
            ) from exc

        self._ts = ts
        self._context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=[60, 40, 40, 60],
        )
        self._context.global_scale = 2**40
        self._context.generate_galois_keys()

    def compare(self, vec_a: np.ndarray, vec_b: np.ndarray) -> MatchArtifact:
        a = normalize(vec_a)
        b = normalize(vec_b)

        t0 = time.perf_counter()
        enc_a = self._ts.ckks_vector(self._context, a.tolist())
        enc_b = self._ts.ckks_vector(self._context, b.tolist())
        t1 = time.perf_counter()

        # 服务端只执行密文内积；理想边界下服务端不持有解密私钥
        encrypted_dot = enc_a.dot(enc_b)
        t2 = time.perf_counter()

        decrypted = encrypted_dot.decrypt()[0]
        t3 = time.perf_counter()

        cipher_blob = enc_a.serialize()
        return MatchArtifact(
            score=float(np.clip(decrypted, -1.0, 1.0)),
            server_ms=(t2 - t1) * 1000.0,
            total_ms=(t3 - t0) * 1000.0,
            artifact_bytes=len(cipher_blob),
            preview_bytes=cipher_blob[:32],
            backend=self.name,
            is_secure=True,
            note="真实 CKKS 密文比对；服务端只进行密文内积运算。",
        )


class SimulationMatcher:
    """仅用于没有 TenSEAL 时跑通 UI 和接口；不是隐私保护实现。"""

    name = "LocalSimulation-非加密"
    is_secure = False

    def __init__(self, reason: str = "TenSEAL 不可用") -> None:
        self.reason = reason

    def compare(self, vec_a: np.ndarray, vec_b: np.ndarray) -> MatchArtifact:
        a = normalize(vec_a)
        b = normalize(vec_b)
        t0 = time.perf_counter()
        score = cosine_similarity(a, b)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # 仅生成随机外观的“预览字节”，不宣称任何加密强度或真实密文体积。
        seed = hashlib.sha256(a.tobytes() + b.tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))
        preview = rng.integers(0, 256, size=32, dtype=np.uint8).tobytes()

        return MatchArtifact(
            score=score,
            server_ms=elapsed_ms,
            total_ms=elapsed_ms,
            artifact_bytes=0,
            preview_bytes=preview,
            backend=self.name,
            is_secure=False,
            note=(
                f"{self.reason}；当前仅计算明文余弦相似度并展示流程预览，"
                "不能作为密态隐私保护效果的实验证据。"
            ),
        )

