"""成员 C 的独立优化方案：同态加密（CKKS）密态相似度。

流程（真实 CKKS 后端）：
1. 注册时，闸机/终端侧（``CKKSClient``，持有含私钥的上下文）把注册特征加密，
   只把模板密文上传给计算服务端保存；
2. 通行时，终端把现场特征加密成查询密文，连同声明身份发给服务端；
3. 服务端（``CKKSServer``，只加载去掉私钥的公开上下文）在密文上计算内积，
   返回密文分数；它看不到明文模板，也解不开任何密文；
4. 分数密文回到终端，由终端用私钥解密为相似度，再按统一阈值决定是否放行。

如果当前环境未安装 TenSEAL，``SimulationMatcher`` 只用于跑通界面/流程，
它不是加密实现，结果会明确标记为 secure=False，绝不能当作隐私实验证据。
"""

from __future__ import annotations

import hashlib
import importlib.util
import time
from dataclasses import dataclass

import numpy as np

from ..similarity import cosine_similarity, normalize

DEFAULT_POLY_MODULUS_DEGREE = 8192
DEFAULT_COEFF_MOD_BIT_SIZES = (60, 40, 40, 60)
DEFAULT_GLOBAL_SCALE_BITS = 40
# 公开上下文（含公钥、Galois 密钥、重线性化密钥）字节数的说明阈值，仅用于展示
PUBLIC_CONTEXT_MIN_BYTES = 16 * 1024 * 1024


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
    # 以下为成员 C 补充的边界与性能字段（带默认值，保持旧调用兼容）
    encrypt_ms: float = 0.0
    decrypt_ms: float = 0.0
    template_ciphertext_bytes: int = 0
    query_ciphertext_bytes: int = 0
    score_ciphertext_bytes: int = 0
    server_has_secret_key: bool | None = None
    server_can_decrypt: bool | None = None


def tenseal_available() -> bool:
    return importlib.util.find_spec("tenseal") is not None


def _tenseal_version(ts_module: object) -> str:
    return str(getattr(ts_module, "__version__", "unknown"))


class CKKSClient:
    """闸机/终端侧：持含私钥的 CKKS 上下文，负责加密与最终解密。

    真实部署中该对象位于终端或受控的密钥环境（HSM/TEE）；计算服务端永远拿不到
    ``_context`` 里的私钥。
    """

    def __init__(
        self,
        poly_modulus_degree: int = DEFAULT_POLY_MODULUS_DEGREE,
        coeff_mod_bit_sizes: tuple[int, ...] = DEFAULT_COEFF_MOD_BIT_SIZES,
        global_scale_bits: int = DEFAULT_GLOBAL_SCALE_BITS,
    ) -> None:
        try:
            import tenseal as ts
        except Exception as exc:  # pragma: no cover - 取决于用户环境
            raise RuntimeError(
                "未安装 TenSEAL。请在 Python 3.10/3.11 独立环境中安装 requirements-optional.txt"
            ) from exc

        self._ts = ts
        self.poly_modulus_degree = int(poly_modulus_degree)
        self.coeff_mod_bit_sizes = tuple(int(v) for v in coeff_mod_bit_sizes)
        self._context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=self.poly_modulus_degree,
            coeff_mod_bit_sizes=list(self.coeff_mod_bit_sizes),
        )
        self._context.global_scale = float(1 << int(global_scale_bits))
        self._context.generate_galois_keys()
        self.tenseal_version = _tenseal_version(ts)

    @property
    def has_secret_key(self) -> bool:
        return bool(self._context.is_private())

    def public_context_bytes(self) -> bytes:
        """导出不含私钥的服务端上下文（公布密钥/公钥 + 计算密钥）。"""
        return self._context.serialize(
            save_public_key=True,
            save_secret_key=False,
            save_galois_keys=True,
            save_relin_keys=True,
        )

    def encrypt(self, embedding: np.ndarray) -> bytes:
        """把归一化特征向量加密为 CKKS 密文字节串。"""
        vector = normalize(embedding)
        return self._ts.ckks_vector(self._context, vector.tolist()).serialize()

    def decrypt_score(self, score_ciphertext: bytes) -> float:
        """客户端用私钥解密密文分数，并裁剪到 [-1, 1]。"""
        value = self._ts.ckks_vector_from(self._context, score_ciphertext).decrypt()[0]
        return float(np.clip(value, -1.0, 1.0))


class CKKSServer:
    """计算服务端：只持有去私钥的公开上下文与密文模板。

    服务端能对密文做内积并返回密文结果，但无法解密任何密文（``try_decrypt`` 返回 False）。
    """

    def __init__(self, public_context_bytes: bytes) -> None:
        try:
            import tenseal as ts
        except Exception as exc:  # pragma: no cover - 取决于用户环境
            raise RuntimeError("未安装 TenSEAL，无法初始化 CKKSServer") from exc

        self._ts = ts
        self._context = ts.context_from(public_context_bytes)
        self.context_bytes = len(public_context_bytes)
        self.templates: dict[str, bytes] = {}

    @property
    def has_secret_key(self) -> bool:
        return bool(self._context.is_private())

    def register_template(self, user_id: str, template_ciphertext: bytes) -> int:
        """保存密文模板；服务端从不接触明文特征。"""
        if self.has_secret_key:
            raise RuntimeError("拒绝初始化：服务端上下文不应包含私钥")
        self.templates[user_id] = bytes(template_ciphertext)
        return len(template_ciphertext)

    def encrypted_dot(
        self,
        template_ciphertext: bytes,
        query_ciphertext: bytes,
    ) -> tuple[bytes, float]:
        """在密文上计算内积（L2 归一化后等于余弦相似度），返回（分数密文, 耗时 ms）。"""
        t0 = time.perf_counter()
        a = self._ts.ckks_vector_from(self._context, template_ciphertext)
        b = self._ts.ckks_vector_from(self._context, query_ciphertext)
        score_ciphertext = a.dot(b).serialize()
        server_ms = (time.perf_counter() - t0) * 1000.0
        return score_ciphertext, server_ms

    def try_decrypt(self, ciphertext_bytes: bytes) -> bool:
        """边界自检：服务端尝试解密。没有私钥时应失败并返回 False。"""
        try:
            self._ts.ckks_vector_from(self._context, ciphertext_bytes).decrypt()
            return True
        except Exception:
            return False


class TenSEALMatcher:
    """把客户端加密、服务端密态内积、客户端解密串成一条完整流程。

    与旧的单对象实现不同，这里服务端使用单独的「无秘钥上下文」；
    ``server.has_secret_key`` 必须为 False，``server.try_decrypt`` 必须失败，
    才算真正落实了「服务器只看见密文」的边界。
    """

    name = "TenSEAL-CKKS"
    is_secure = True

    def __init__(self, poly_modulus_degree: int = DEFAULT_POLY_MODULUS_DEGREE) -> None:
        self.poly_modulus_degree = int(poly_modulus_degree)
        self.client = CKKSClient(poly_modulus_degree=self.poly_modulus_degree)
        self.server = CKKSServer(self.client.public_context_bytes())
        if self.server.has_secret_key:
            raise RuntimeError("服务端上下文意外包含私钥，密态保护边界不成立")
        self.tenseal_version = self.client.tenseal_version

    def compare(self, vec_a: np.ndarray, vec_b: np.ndarray) -> MatchArtifact:
        t0 = time.perf_counter()

        t_enc0 = time.perf_counter()
        template_ct = self.client.encrypt(vec_a)
        query_ct = self.client.encrypt(vec_b)
        t_enc1 = time.perf_counter()

        score_ct, server_ms = self.server.encrypted_dot(template_ct, query_ct)

        t_dec0 = time.perf_counter()
        score = self.client.decrypt_score(score_ct)
        t_dec1 = time.perf_counter()

        total_ms = (time.perf_counter() - t0) * 1000.0
        server_can_decrypt = self.server.try_decrypt(score_ct)

        return MatchArtifact(
            score=score,
            server_ms=server_ms,
            total_ms=total_ms,
            artifact_bytes=len(template_ct),
            preview_bytes=template_ct[:32],
            backend=self.name,
            is_secure=True,
            note="真实 CKKS 密文比对；服务端上下文不含私钥，只做密文内积并返回密文分数。",
            encrypt_ms=(t_enc1 - t_enc0) * 1000.0,
            decrypt_ms=(t_dec1 - t_dec0) * 1000.0,
            template_ciphertext_bytes=len(template_ct),
            query_ciphertext_bytes=len(query_ct),
            score_ciphertext_bytes=len(score_ct),
            server_has_secret_key=self.server.has_secret_key,
            server_can_decrypt=server_can_decrypt,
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