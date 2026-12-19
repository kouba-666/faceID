"""成员 A：可撤销人脸模板与密钥销毁（数据层）。"""

from .template import CancelableTemplateEngine, KeyVault, TemplateRecord, TemplateVerification

__all__ = [
    "CancelableTemplateEngine",
    "KeyVault",
    "TemplateRecord",
    "TemplateVerification",
]

# 以下为成员 A 新增的 LFW 真实数据接入与评测模块，按需导入，
# 避免在未安装 sklearn 的最小环境中导入失败。
try:  # pragma: no cover - 取决于运行环境
    from .evaluation_a import (
        evaluate_on_dataset,
        run_full_evaluation,
        select_threshold,
    )
    from .lfw_data import (
        LFWSplit,
        build_dataset,
        scan_lfw,
        split_identities,
    )
    from .lfw_embedder import (
        ArcFaceEmbedder,
        LFWPCAEmbedder,
        build_embedder,
    )

    __all__ += [
        "ArcFaceEmbedder",
        "LFWPCAEmbedder",
        "LFWSplit",
        "build_dataset",
        "build_embedder",
        "evaluate_on_dataset",
        "run_full_evaluation",
        "scan_lfw",
        "select_threshold",
        "split_identities",
    ]
except ImportError:  # pragma: no cover
    pass