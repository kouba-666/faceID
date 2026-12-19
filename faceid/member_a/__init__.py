"""成员 A：可撤销人脸模板与密钥销毁（数据层）。"""

from .template import CancelableTemplateEngine, KeyVault, TemplateRecord, TemplateVerification

__all__ = [
    "CancelableTemplateEngine",
    "KeyVault",
    "TemplateRecord",
    "TemplateVerification",
]
print