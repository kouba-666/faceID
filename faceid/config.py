"""项目级默认配置。正式实验开始前，由全组在这里冻结公共参数。"""

from __future__ import annotations

PROJECT_TITLE = "T1 校园人脸识别门禁系统"
PROJECT_SUBTITLE = "数据应用合规性分析与方案优化实验（EXP5）"

# 公共特征与演示参数
EMBEDDING_DIM = 512
TEMPLATE_DIM = 256
DEMO_SEED = 20261215
DEFAULT_THRESHOLD = 0.68
GRAY_ZONE_MARGIN = 0.06

# 演示数据规模（仅用于跑通框架；正式结果必须换成真实公开数据/模型）
DEMO_IDENTITIES = 6
DEMO_NORMAL_PROBES = 2
DEMO_LOW_QUALITY_PROBES = 2
DEMO_INTRUDER_IDENTITIES = 2
DEMO_INTRUDER_PROBES_PER_IDENTITY = 2

# 结果文件位置
RESULTS_DIR = "results"
DEFAULT_EVALUATION_FILE = "results/evaluation.json"

