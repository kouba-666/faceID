# EXP5 T1｜校园人脸识别门禁系统

《数据科学》实验五「数据应用合规性分析与方案优化实验」的三人小组项目脚手架。

本项目围绕 **T1 校园人脸识别门禁系统**，把“合规义务”落成可以运行、可以量化、可以上台演示的三种独立优化方案。当前仓库先提供统一基线、统一指标口径、成员模块接口和 Streamlit 演示台；默认使用合成 embedding 做冒烟测试，正式实验再替换为 LFW/CelebA 子集与轻量人脸模型。

## 1. 项目主线

```text
原方案（基线）：中央明文模板库 + 1:N 闭集识别
        │
        ├─ 方案 A（成员 A，数据层）：可撤销模板 + 密钥销毁
        ├─ 方案 B（成员 B，流程层）：1:N 识别 → 1:1 声明式核验 + 同等替代通道
        └─ 方案 C（成员 C，计算层）：CKKS 密态相似度比对
        │
        └─ 组合展示：B 的 1:1 核验 + A 的可撤销模板 + C 的密态比对
```

> 报告比较表按“原方案 vs A vs B vs C”分别比较；组合方案只作为展示加分项，不能替代每人独立提出的方案。

## 2. 快速开始

在 PyCharm 底部 Terminal 中执行（PowerShell）：

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

# 运行统一评测，并生成 results/evaluation.json
python -m faceid.cli evaluate

# 运行测试
pytest

# 启动演示台
streamlit run app.py
```

如果当前环境暂时不想安装依赖，已有环境核心只需要 `numpy`、`pillow`、`pandas`、`streamlit` 即可跑通演示；测试需要 `pytest`。

### 关于方案 C 的真实 CKKS

默认环境若未安装 TenSEAL，界面会自动使用 `LocalSimulation-非加密` 只演示流程，并明确标记 `secure=False`，不能当作隐私证据写入报告。

安装真实 CKKS：

```powershell
# 建议为 TenSEAL 单独准备 Python 3.10/3.11 环境（Windows wheel 对 Python 版本有要求）
pip install -r requirements-optional.txt
```

安装后重新运行 `python -m faceid.cli evaluate`，`scheme_c.privacy.real_encryption_evidence` 应为 `true`。

## 3. 目录结构

```text
faceID/
├─ app.py                       # Streamlit 演示台（C 负责公共外壳，A/B 各自维护面板）
├─ main.py                      # PyCharm 运行入口
├─ faceid/
│  ├─ config.py                 # 公共参数：阈值、维度、种子
│  ├─ similarity.py             # 余弦相似度统一口径
│  ├─ embedder.py               # 特征提取接口 + 本地像素投影演示版
│  ├─ demo_data.py              # 可复现合成数据（仅冒烟测试）
│  ├─ baseline.py               # 原方案：明文 1:N
│  ├─ metrics.py                # FAR/FRR/AUC 统一指标
│  ├─ evaluation.py             # 四方案统一评测与比较
│  ├─ cli.py                    # 命令行入口
│  ├─ member_a/template.py      # 可撤销模板 + 密钥库/销毁/重新签发
│  ├─ member_b/verify.py        # 1:1 核验 + 灰区 + 替代通道
│  └─ member_c/encrypted_match.py  # CKKS 适配器 + 非加密模拟器
├─ tests/                       # 自动化测试
├─ docs/                        # 分工、接口、合规清单、报告映射
├─ data/                        # 数据目录（LFW 公开照片 lfw-deepfunneled 入库；processed 及其他 raw 不入库）
├─ models/                      # 模型权重（ArcFace 167MB 分片入库，运行时自动拼接；其余不入库）
└─ results/                     # 运行结果占位（生成文件不入库）
```

## 4. 三人分工速览

详细验收标准见 [`docs/ROLES_AND_TASKS.md`](docs/ROLES_AND_TASKS.md)。

| 成员 | 负责区域 | 独立方案 | 自己的实操展示 |
|---|---|---|---|
| A | 数据与模型层 | 可撤销模板 + 密钥销毁 | 展示撤销/毕业 → 旧模板失效 → 重新签发 |
| B | 系统流程与合规层 | 1:1 声明式核验 + 替代通道 | 对比 1:N/1:1；拒绝刷脸仍可刷卡/人工通行 |
| C | 密码计算与展示层 | CKKS 密态相似度 | 展示服务端密文噪声、密文比对分值、耗时与载荷 |

## 5. 当前已完成与待办

已完成（脚手架）：

- [x] 统一特征、阈值、测试集的公共接口
- [x] 原方案 1:N 基线实现
- [x] A/B/C 三个独立模块的可运行参考实现
- [x] 四方案统一指标计算与 JSON 导出
- [x] 6 个页签的 Streamlit 演示台
- [x] 自动化测试与报告映射文档

待正式实验替换/补齐：

- [ ] A：核对 LFW/CelebA 许可并接入真实公开数据与轻量人脸模型
- [ ] B：补充真实场景的替代通道流程推演与公平性分组口径
- [x] C：在兼容 Python 环境安装 TenSEAL，跑真实 CKKS 并记录耗时/密文载荷（Python 3.11.18 + TenSEAL 0.3.18；证据见 `faceid/member_c/evidence/demo_results.json`，草稿见 `faceid/member_c/C_REPORT_DRAFT.md`）
- [ ] 三人：把合成数据结果替换为正式实验结果，填入实验报告模板
- [ ] 三人：录制各自 60–90 秒演示备份录像

## 6. 提交要求

- 报告文件名：`姓名+学号+5.docx`
- 门禁题使用公开或合成人脸样例，**不得使用真实学生照片**
- 报告中的每个数字必须保留来源：样本来源、数量、阈值、测试条件

