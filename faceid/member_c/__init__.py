"""成员 C：CKKS 密态相似度计算与性能测试（密码计算层）。"""

from .encrypted_match import (
    CKKSClient,
    CKKSServer,
    CKKSResultError,
    MatchArtifact,
    SCORE_ERROR_TOLERANCE,
    SCORE_RANGE_TOLERANCE,
    SimulationMatcher,
    TenSEALMatcher,
    tenseal_available,
)

__all__ = [
    "CKKSClient",
    "CKKSServer",
    "CKKSResultError",
    "MatchArtifact",
    "SCORE_ERROR_TOLERANCE",
    "SCORE_RANGE_TOLERANCE",
    "SimulationMatcher",
    "TenSEALMatcher",
    "tenseal_available",
    "get_matcher",
]


def get_matcher():
    """优先使用真实 TenSEAL；不可用时返回明确标注的本地模拟器。"""
    if tenseal_available():
        try:
            return TenSEALMatcher()
        except Exception as exc:  # pragma: no cover - 依赖具体安装环境
            return SimulationMatcher(reason=f"TenSEAL 初始化失败：{exc}")
    return SimulationMatcher(reason="当前 Python 环境未安装 TenSEAL（CKKS 不可用）")