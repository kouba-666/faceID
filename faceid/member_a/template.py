"""成员 A 的独立优化方案：可撤销模板 + 密钥销毁。

原理（教学版）：
1. 注册时为每个用户生成独立随机密钥；
2. 密钥决定一个随机投影矩阵，把原始特征映射为不可直接还原的模板；
3. 数据库只保存投影后的模板，密钥单独保存在 KeyVault；
4. 用户撤回同意/毕业时销毁其密钥：即使数据库备份里还留有旧模板，
   因为无法再生成同一投影，旧模板也失去比对能力；
5. 重新签发时生成新密钥和新模板，旧模板与新模板不可关联。

注意：这是用于课程实验的随机投影演示，不等同于生产级生物特征加密标准；
报告中应如实说明其威胁模型和局限。
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass

import numpy as np

from ..config import DEFAULT_THRESHOLD, TEMPLATE_DIM
from ..similarity import cosine_similarity, normalize


@dataclass(frozen=True)
class TemplateRecord:
    user_id: str
    vector: np.ndarray
    key_version: int


@dataclass(frozen=True)
class TemplateVerification:
    score: float | None
    accepted: bool
    status: str
    template_version: int | None = None


class KeyVault:
    """模拟独立密钥库；真实系统应替换为 HSM/TEE 等受控密钥组件。"""

    def __init__(self, deterministic_seed: bytes | None = None) -> None:
        self._deterministic_seed = deterministic_seed
        self._keys: dict[tuple[str, int], bytes] = {}
        self._current_version: dict[str, int] = {}

    def issue(self, user_id: str, key: bytes | None = None) -> int:
        version = self._current_version.get(user_id, 0) + 1
        self._current_version[user_id] = version
        if key is None:
            if self._deterministic_seed is None:
                key = secrets.token_bytes(32)
            else:
                key = hashlib.sha256(
                    self._deterministic_seed
                    + b"|"
                    + user_id.encode("utf-8")
                    + b"|"
                    + str(version).encode("ascii")
                ).digest()
        self._keys[(user_id, version)] = key
        return version

    def get(self, user_id: str, version: int) -> bytes:
        try:
            return self._keys[(user_id, version)]
        except KeyError as exc:
            raise KeyError(f"用户 {user_id} 的密钥 v{version} 已销毁") from exc

    def revoke(self, user_id: str) -> int:
        removed = 0
        for key in [k for k in self._keys if k[0] == user_id]:
            del self._keys[key]
            removed += 1
        return removed

    def current_version(self, user_id: str) -> int | None:
        version = self._current_version.get(user_id)
        if version is None:
            return None
        return version if (user_id, version) in self._keys else None


class CancelableTemplateEngine:
    def __init__(
        self,
        template_dim: int = TEMPLATE_DIM,
        threshold: float = DEFAULT_THRESHOLD,
        salt: bytes = b"exp5-T1-faceid-v1",
        deterministic_key_seed: bytes | None = None,
    ) -> None:
        self.template_dim = template_dim
        self.threshold = threshold
        self.salt = salt
        self.vault = KeyVault(deterministic_seed=deterministic_key_seed)
        self.templates: dict[str, TemplateRecord] = {}
        self.archived: dict[str, list[TemplateRecord]] = {}
        self._projection_cache: dict[tuple[str, int, bytes], np.ndarray] = {}

    def _projection(self, user_id: str, key_version: int, key: bytes, in_dim: int) -> np.ndarray:
        cache_key = (user_id, key_version, key)
        cached = self._projection_cache.get(cache_key)
        if cached is not None and cached.shape[1] == in_dim:
            return cached

        material = hashlib.sha256(
            self.salt
            + b"|"
            + user_id.encode("utf-8")
            + b"|"
            + str(key_version).encode("ascii")
            + b"|"
            + key
        ).digest()
        seed = int.from_bytes(material[:8], "little")
        rng = np.random.default_rng(seed)
        matrix = rng.standard_normal((self.template_dim, in_dim))
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        self._projection_cache[cache_key] = matrix
        return matrix

    def transform(
        self,
        embedding: np.ndarray,
        user_id: str,
        key: bytes,
        key_version: int,
    ) -> np.ndarray:
        x = normalize(embedding)
        matrix = self._projection(user_id, key_version, key, x.size)
        return normalize(matrix @ x)

    def enroll(self, user_id: str, embedding: np.ndarray) -> TemplateRecord:
        if user_id in self.templates:
            raise ValueError(f"用户已有活动模板：{user_id}，请先撤销或使用 reissue")
        version = self.vault.issue(user_id)
        key = self.vault.get(user_id, version)
        vector = self.transform(embedding, user_id, key, version)
        record = TemplateRecord(user_id=user_id, vector=vector, key_version=version)
        self.templates[user_id] = record
        return record

    def verify(self, user_id: str, query_embedding: np.ndarray) -> TemplateVerification:
        record = self.templates.get(user_id)
        if record is None:
            status = "revoked" if user_id in self.archived else "not_enrolled"
            return TemplateVerification(score=None, accepted=False, status=status)

        try:
            key = self.vault.get(user_id, record.key_version)
        except KeyError:
            # 模拟“数据库里还有旧模板，但密钥已销毁”的备份残留情形
            return TemplateVerification(
                score=None,
                accepted=False,
                status="key_destroyed",
                template_version=record.key_version,
            )

        projected_query = self.transform(query_embedding, user_id, key, record.key_version)
        score = cosine_similarity(projected_query, record.vector)
        return TemplateVerification(
            score=score,
            accepted=score >= self.threshold,
            status="ok",
            template_version=record.key_version,
        )

    def revoke(self, user_id: str) -> bool:
        """撤回同意/毕业：移出活动模板并销毁该用户的全部密钥。"""
        record = self.templates.pop(user_id, None)
        if record is None:
            return False
        self.archived.setdefault(user_id, []).append(record)
        self.vault.revoke(user_id)
        self._projection_cache = {
            k: v for k, v in self._projection_cache.items() if k[0] != user_id
        }
        return True

    def reissue(self, user_id: str, new_enrollment_embedding: np.ndarray) -> TemplateRecord:
        """重新签发：必须用新的采集样本注册，并生成全新密钥版本。"""
        if user_id in self.templates:
            raise ValueError(f"请先撤销用户 {user_id} 的旧模板，再重新签发")
        version = self.vault.issue(user_id)
        key = self.vault.get(user_id, version)
        vector = self.transform(new_enrollment_embedding, user_id, key, version)
        record = TemplateRecord(user_id=user_id, vector=vector, key_version=version)
        self.templates[user_id] = record
        return record

    def archived_template_count(self, user_id: str) -> int:
        return len(self.archived.get(user_id, []))


