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
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..similarity import cosine_similarity, normalize

DEFAULT_POLY_MODULUS_DEGREE = 8192
DEFAULT_COEFF_MOD_BIT_SIZES = (60, 40, 40, 60)
DEFAULT_GLOBAL_SCALE_BITS = 40

# 解密结果的合法范围保护带：归一化向量的内积必在 [-1, 1] 内，CKKS 近似误差实测约
# 1e-6 量级。超出 1 + 本容差即判定为 CKKS 参数不足（模数链深度不够、scale 溢出）
# 或密文被破坏，必须报错而不是裁剪。
SCORE_RANGE_TOLERANCE = 1e-3

# 密态分数与明文余弦的误差上限，用于自检与测试断言。
# 实测正常参数下误差约 1e-7 ~ 4e-6，取 1e-4 留出两个数量级余量。
# 这条容差同时是「CKKS 参数配置是否正确」的守卫：中间素数位数与 global_scale
# 不匹配时，TenSEAL 不会报错，而是静默返回误差 0.5~1.0 的错误分数（实测
# [60,45,45,60] + scale 2^40 会把 0.9987 算成 0.0312）。构造期已由
# ``CKKSClient`` 拦截该组合，此处是运行期兜底。
SCORE_ERROR_TOLERANCE = 1e-4
# 公开上下文（含公钥、Galois 密钥、重线性化密钥）字节数的下限，用于构造期守卫：
# 缺 Galois/重线性化计算密钥时上下文会骤降到 2 MB 以内（实测含计算密钥约
# 33.7 MB，缺 Galois 约 1.8 MB，两者皆缺约 0.4 MB）。
PUBLIC_CONTEXT_MIN_BYTES = 16 * 1024 * 1024


class CKKSResultError(RuntimeError):
    """密文解密结果超出合理范围，疑似 CKKS 参数不足或密文被破坏。

    这类错误绝不能被静默处理：若把越界分数裁剪回 [-1, 1]，1.5 会被当成 1.0
    （完全相似）而误放行，因此改为显式抛出，由调用方拒绝放行或回退。
    """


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
    # 模板密文是否来自服务端密文库（复用）而非本次调用重新加密
    template_reused: bool = False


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
        self.global_scale_bits = int(global_scale_bits)
        self._validate_scale_chain()
        self._context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=self.poly_modulus_degree,
            coeff_mod_bit_sizes=list(self.coeff_mod_bit_sizes),
        )
        self._context.global_scale = float(1 << self.global_scale_bits)
        self._context.generate_galois_keys()
        self.tenseal_version = _tenseal_version(ts)

    def _validate_scale_chain(self) -> None:
        """构造期守卫：中间素数位数必须与 ``global_scale_bits`` 一致。

        这是实测踩到的最危险的一个坑。若中间素数比 ``global_scale`` 更宽，
        TenSEAL **不会报错**，而是静默返回误差 0.5～1.0 的错误分数——实测
        ``[60, 45, 45, 60]`` 配 ``global_scale=2^40`` 会把明文余弦 0.9987 算成
        0.0312，低于阈值 0.68，直接把合法通行判为拒绝。反向配错（中间素数更窄）
        会让解密值超出 [-1, 1]，由 ``decrypt_score`` 的越界保护拦下。

        因此这里在构造期就拒绝该组合，而不是等比对结果出错后再排查。
        """
        middle = self.coeff_mod_bit_sizes[1:-1]
        mismatched = [b for b in middle if b != self.global_scale_bits]
        if mismatched:
            raise ValueError(
                f"中间素数位数 {mismatched} 与 global_scale_bits="
                f"{self.global_scale_bits} 不一致（模数链 {self.coeff_mod_bit_sizes}）。"
                "TenSEAL 不会对这种配置报错，但会静默返回误差 0.5～1.0 的错误分数"
                "（实测 [60,45,45,60] + scale 2^40 把 0.9987 算成 0.0312），"
                "导致阈值判定整体失效。请让中间素数位数等于 global_scale_bits。"
            )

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
        """客户端用私钥解密密文分数，返回与明文余弦同口径的相似度。

        归一化向量的内积必然落在 [-1, 1] 内。若解密结果超出该范围超过
        ``SCORE_RANGE_TOLERANCE``，说明 CKKS 参数不足（模数链深度不够、scale
        溢出）或密文被破坏，此时**抛 ``CKKSResultError`` 而不是裁剪**——静默裁剪
        会把 1.5 变成 1.0（"完全相似"）并直接导致误放行。容差内的微小越界（CKKS
        噪声）才做裁剪。
        """
        value = float(
            self._ts.ckks_vector_from(self._context, score_ciphertext).decrypt()[0]
        )
        if not math.isfinite(value):
            raise CKKSResultError(f"密文分数解密结果不是有限值：{value!r}")
        if abs(value) > 1.0 + SCORE_RANGE_TOLERANCE:
            raise CKKSResultError(
                f"密文分数解密结果 {value:.6f} 超出 [-1, 1] 合法范围"
                f"（容差 {SCORE_RANGE_TOLERANCE:g}），疑似 CKKS 参数不足或密文被破坏；"
                "拒绝裁剪后继续判定，避免把越界值当作高相似度误放行"
            )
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

        if len(public_context_bytes) < PUBLIC_CONTEXT_MIN_BYTES:
            raise ValueError(
                f"公开上下文仅 {len(public_context_bytes) / 1024 / 1024:.2f} MB，低于 "
                f"{PUBLIC_CONTEXT_MIN_BYTES / 1024 / 1024:.0f} MB 下限，说明其中缺少 Galois/"
                "重线性化计算密钥（实测：含计算密钥约 33.7 MB，缺 Galois 密钥约 1.8 MB，"
                "两者皆缺约 0.4 MB）。此时服务端无法完成密态内积，且要到比对时才会报出"
                "晦涩的 'doesn't hold Relinearization keys'。请用 save_galois_keys=True、"
                "save_relin_keys=True 重新导出公开上下文。"
            )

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

    def audit_no_plaintext(self, embedding_dim: int | None = None) -> dict[str, Any]:
        """白盒审计：逐项检查服务端对象自己持有的全部数据，确认不含任何明文特征。

        与 ``try_decrypt`` 互补——后者是黑盒验证「服务端解不开密文」，本方法是
        白盒验证「服务端没有把明文存在自己身上」。审计逐个属性列出类型与规模，
        结果可直接写入证据文件供复查。

        ``embedding_dim`` 给定时，额外校验模板库中每个条目的体积显著大于该维度
        的 float64 明文体积，以识别「看起来是 bytes、实际是未加密的原始特征」。
        """
        findings: list[str] = []
        attributes: list[dict[str, Any]] = []

        for name, value in sorted(vars(self).items()):
            entry: dict[str, Any] = {"name": name, "type": type(value).__name__}

            if name == "_ts":
                entry["note"] = "TenSEAL 模块引用，不含业务数据"
            elif name == "_context":
                entry["has_secret_key"] = bool(value.is_private())
                entry["note"] = "CKKS 上下文对象；密态保护要求其中不含私钥"
                if entry["has_secret_key"]:
                    findings.append(f"{name}: CKKS 上下文包含私钥，密态保护边界不成立")
            elif isinstance(value, np.ndarray):
                entry["shape"] = list(value.shape)
                findings.append(f"{name}: ndarray shape={value.shape}，疑似明文特征")
            elif isinstance(value, dict):
                entry["entries"] = len(value)
                entry["value_types"] = sorted({type(v).__name__ for v in value.values()})
                for key, item in value.items():
                    if isinstance(item, np.ndarray):
                        findings.append(f"{name}[{key!r}]: ndarray，疑似明文特征")
                    elif not isinstance(item, (bytes, bytearray)):
                        findings.append(
                            f"{name}[{key!r}]: 类型 {type(item).__name__}，"
                            "模板库应只保存密文字节串"
                        )
                    elif embedding_dim and len(item) <= embedding_dim * 8:
                        findings.append(
                            f"{name}[{key!r}]: 仅 {len(item)} 字节，不大于 {embedding_dim} 维 "
                            "float64 明文体积，疑似未加密"
                        )
            elif isinstance(value, (list, tuple)):
                entry["length"] = len(value)
                if value and all(isinstance(v, (int, float)) for v in value):
                    findings.append(f"{name}: 数值序列 len={len(value)}，疑似明文特征")
            elif isinstance(value, (int, float, str, bool)) or value is None:
                entry["value"] = value

            attributes.append(entry)

        return {
            "audited_object": type(self).__name__,
            "attributes": attributes,
            "plaintext_findings": findings,
            "contains_plaintext": bool(findings),
            "has_secret_key": bool(self._context.is_private()),
        }


class TenSEALMatcher:
    """把客户端加密、服务端密态内积、客户端解密串成一条完整流程。

    与旧的单对象实现不同，这里服务端使用单独的「无秘钥上下文」；
    ``server.has_secret_key`` 必须为 False，``server.try_decrypt`` 必须失败，
    才算真正落实了「服务器只看见密文」的边界。

    模板密文只加密一次：``enroll()`` 把注册特征加密后交给服务端密文库保存，
    之后每次 ``verify()`` 只加密**查询向量**，服务端从密文库取模板做内积。
    这与真实门禁流程一致，也决定了端到端耗时的正确口径——若每次比对都重新
    加密模板，测出来的耗时会被模板加密时间系统性抬高。

    ``compare()`` 保留为向后兼容入口：它按模板内容哈希登记一个匿名模板 ID，
    同一模板向量重复调用时复用已注册的密文，因此 ``evaluation.py`` 与
    ``app.py`` 无需改动即可得到「注册一次、复用多次」的正确口径。
    """

    name = "TenSEAL-CKKS"
    is_secure = True

    def __init__(
        self,
        poly_modulus_degree: int = DEFAULT_POLY_MODULUS_DEGREE,
        coeff_mod_bit_sizes: tuple[int, ...] = DEFAULT_COEFF_MOD_BIT_SIZES,
        global_scale_bits: int = DEFAULT_GLOBAL_SCALE_BITS,
    ) -> None:
        self.poly_modulus_degree = int(poly_modulus_degree)
        self.client = CKKSClient(
            poly_modulus_degree=self.poly_modulus_degree,
            coeff_mod_bit_sizes=coeff_mod_bit_sizes,
            global_scale_bits=global_scale_bits,
        )
        self.server = CKKSServer(self.client.public_context_bytes())
        if self.server.has_secret_key:
            raise RuntimeError("服务端上下文意外包含私钥，密态保护边界不成立")
        self.tenseal_version = self.client.tenseal_version
        # 统计计数：用于证明「模板密文注册一次、复用多次」，写进证据 JSON
        self.template_encrypt_count = 0
        self.verify_count = 0

    @staticmethod
    def _content_template_id(template_vec: np.ndarray) -> str:
        """按归一化模板内容生成稳定的匿名 ID，避免 compare() 重复注册同一模板。"""
        digest = hashlib.sha256(normalize(template_vec).tobytes()).hexdigest()
        return f"adhoc-{digest[:16]}"

    def enroll(self, user_id: str, template_vec: np.ndarray) -> int:
        """注册：终端加密模板向量，服务端只保存密文。返回模板密文字节数。

        真实门禁流程里这一步只在学生注册时执行一次，之后模板密文常驻服务端。
        """
        template_ct = self.client.encrypt(template_vec)
        size = self.server.register_template(user_id, template_ct)
        self.template_encrypt_count += 1
        return size

    def verify(
        self,
        user_id: str,
        query_vec: np.ndarray,
        *,
        check_boundary: bool = True,
    ) -> MatchArtifact:
        """通行核验：只加密查询向量，服务端从密文库取该身份模板做密态内积。

        ``check_boundary`` 控制是否顺带执行「服务端尝试解密必须失败」的自检；
        该自检需要额外反序列化一次密文，属于验证开销而非业务开销。
        """
        template_ct = self.server.templates.get(user_id)
        if template_ct is None:
            raise KeyError(f"服务端密文库中没有 {user_id} 的模板密文，请先调用 enroll()")

        t0 = time.perf_counter()

        t_enc0 = time.perf_counter()
        query_ct = self.client.encrypt(query_vec)
        t_enc1 = time.perf_counter()

        score_ct, server_ms = self.server.encrypted_dot(template_ct, query_ct)

        t_dec0 = time.perf_counter()
        score = self.client.decrypt_score(score_ct)
        t_dec1 = time.perf_counter()

        total_ms = (time.perf_counter() - t0) * 1000.0
        self.verify_count += 1

        server_can_decrypt = self.server.try_decrypt(score_ct) if check_boundary else None

        return MatchArtifact(
            score=score,
            server_ms=server_ms,
            total_ms=total_ms,
            artifact_bytes=len(template_ct),
            preview_bytes=template_ct[:32],
            backend=self.name,
            is_secure=True,
            note="真实 CKKS 密文比对；模板密文注册一次后复用，服务端上下文不含私钥，只做密文内积并返回密文分数。",
            encrypt_ms=(t_enc1 - t_enc0) * 1000.0,
            decrypt_ms=(t_dec1 - t_dec0) * 1000.0,
            template_ciphertext_bytes=len(template_ct),
            query_ciphertext_bytes=len(query_ct),
            score_ciphertext_bytes=len(score_ct),
            server_has_secret_key=self.server.has_secret_key,
            server_can_decrypt=server_can_decrypt,
            template_reused=True,
        )

    def compare(self, vec_a: np.ndarray, vec_b: np.ndarray) -> MatchArtifact:
        """向后兼容入口：把 ``vec_a`` 当作模板登记（同一内容只加密一次），再与 ``vec_b`` 密态比对。

        模板密文登记在服务端密文库中，后续同一模板的调用直接复用，因此耗时口径
        与真实门禁流程（注册一次、通行多次）一致。
        """
        template_id = self._content_template_id(vec_a)
        if template_id not in self.server.templates:
            self.enroll(template_id, vec_a)
        return self.verify(template_id, vec_b)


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