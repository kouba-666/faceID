# EXP5 T1｜校园人脸识别门禁系统

《数据科学》实验五「数据应用合规性分析与方案优化实验」的三人小组项目。围绕 **T1 校园人脸识别门禁系统**，把《个人信息保护法》中的合规义务落到可运行、可量化、可演示的三种独立优化方案，并提供本地 Web 可视化平台。

> **一句话主线**：原方案在全校模板库中做 1:N 明文识别；方案 A 从数据层使模板可撤销；方案 B 从流程层改为声明式 1:1 核验与替代通道；方案 C 从计算层用 TenSEAL-CKKS 实现服务端密态比对。组合模式把三者串成 `B → A → C` 联动链路。

---

## 1. 项目亮点

- **真实 LFW 测量**：使用 LFW-deepfunneled 公开照片 + ArcFace R50（`w600k_r50.onnx`）产出真实实验证据，不使用真实学生照片。
- **三套独立方案**：每人负责一个层次，保持各自的独立方案与 evidence：
  - **A（数据层）**：可撤销模板 + 独立密钥销毁 + 重新签发；
  - **B（流程层）**：声明式 1:1 核验 + 灰区复核 + 拒绝刷脸同等替代通道 + 目的限制/同意告知 + 最小化审计；
  - **C（计算层）**：真实 TenSEAL-CKKS 密态相似度、公私钥边界、服务端无秘钥自检、性能基准。
- **组合联动**：`B 1:1 核验` → `A 256 维可撤销模板` → `C CKKS 密态内积`；A 销毁密钥后，B/C 的人脸核验联动阻断，刷卡/人工替代仍可用。
- **双模式可视化**：本地 Web 支持合成演示身份与真实照片识别库身份；真实 LFW 综合评测与报告证据单独读取 `results/lfw_evaluation.json`。
- **合规与证据可追溯**：阈值只在验证集选定后冻结，测试集不参与调参；每个数字都有对应 JSON 证据和实验说明。
- **可复现实验**：固定随机种子 `20261215`；核心依赖脚本、模型分片自动合并与 SHA256 校验、自动化测试齐全。

---

## 2. 系统架构

```text
原方案（基线）
中央明文 512 维模板库 + 1:N 闭集识别
        │
        ├─ 方案 A（数据层，成员 A）
        │    每用户独立密钥 → 256 维随机投影模板 → KeyVault
        │    撤销时销毁密钥；归档旧模板不可用；重签生成新版本
        │
        ├─ 方案 B（流程层，成员 B）
        │    校园卡/二维码声明身份 → 只比较本人模板（1:1）
        │    灰区不自动放行 → 转人工/刷卡；拒绝刷脸有同等替代通道
        │    目的限制 + 单独同意/告知 + 最小化审计
        │
        ├─ 方案 C（计算层，成员 C）
        │    终端 CKKSClient 持有私钥、加密与解密
        │    服务端 CKKSServer 仅公开上下文 + 密文模板，密态内积
        │    服务端尝试解密失败；白盒审计不含明文
        │
        └─ 组合方案（A+B+C 联动）
             B 声明 1:1 → A 256D 可撤销模板 → C CKKS 密态比对
             A 撤销密钥 → B/C 人脸核验联动阻断；重签后恢复
```

> 报告比较表按「原方案 vs A vs B vs C」独立比较；A+B+C 组合作为最终推荐与展示方案。

---

## 3. 真实 LFW 实验结果

### 3.1 数据与评测口径

| 项目 | 内容 |
|---|---|
| 数据集 | LFW-deepfunneled（UMass Amherst；官方声明 publicly available for research purposes，无正式 license 文本） |
| 数据规模 | 13,233 张 / 5,749 人；实验筛选照片数 ≥2 的 **1,680 个身份** |
| 特征模型 | ArcFace ResNet50 ONNX（InsightFace buffalo_l `w600k_r50.onnx`，512 维 L2 归一化） |
| 随机种子 | `20261215` |
| fit | 400 个身份 / 2,048 张图（仅 PCA 对照拟合，不参与指标） |
| val | 60 个注册身份 + 30 个冒名身份；实际 166 真人 probes + 177 冒名 probes |
| test | 120 个注册身份 + 60 个冒名身份；实际 **460 真人 probes + 293 冒名 probes** |
| 阈值规则 | 只在验证集按 `max_balanced_accuracy` 选阈值，冻结后再用于测试集 |

数据划分防泄露：fit / val / test 身份不重叠；每个已注册身份第 1 张照片做 gallery 模板、其余做 probes；冒名身份不进入 gallery。对外只输出 `S001...`、`X001...` 匿名编号，不输出 LFW 真实姓名。

### 3.2 统一比较（`results/lfw_evaluation.json`）

| 方案 | 验证集阈值 | task_success | FAR | FRR | 平衡准确率 | 平均延迟 | 模板/密文载荷 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原方案 baseline（1:1 对比口径） | 0.28 | 0.9708 | 0.0137 | 0.0391 | 0.9736 | 约 1.10 ms（1:N 全库） | 4096 B |
| 方案 A：可撤销模板 | 0.23 | 0.8765 | 0.1638 | 0.0978 | 0.8692 | 约 0.043 ms | 2048 B + 32 B 密钥 |
| 方案 B：1:1 核验 | 0.22 | 0.9084 | 0.1195 | 0.0739 | 0.9033 | 约 0.0076 ms | 4096 B |
| 方案 C：CKKS 密态 | 0.22 | 0.9084 | 0.1195 | 0.0739 | 0.9033 | 服务端 10.43 ms（端到端 14.76 ms） | 模板密文 331,360 B |

**结果解读（诚实标注）：**

- 原方案保存明文模板且不可撤销；若按 1:N 口径参考，FAR 会升至约 0.8464。A 的投影模板降低了泄露面并使撤销可验证，但准确率代价明显（success 0.9708 → 0.8765）。
- B 的核心收益在流程：120 个注册身份时每次请求的比较次数 **120 → 1**；LFW 真实验证 13/13 场景检查、8/8 治理检查通过；拒绝刷脸/人工替代、无效凭证拒绝、目的外阻断、单独同意/告知缺失阻断均通过；审计示范 10 条事件（放行 4、拒绝 6；生物特征 3、非生物特征 7）。
- C 的密文分数与明文余弦最大误差约 `2.19e-6`，753 条测试决策与明文逐样本一致；真实 CKKS 后端，服务端无私钥、尝试解密失败、白盒审计无明文；密文载荷约为明文 4 KB 的 81 倍，公开上下文约 33.7 MB。
- **A+C 组合 LFW 结果**：沿用 A 阈值 0.23，success 0.8765、FAR 0.1638、FRR 0.0978，与 A 单独一致（密态额外 FRR `0.000`，最大误差 `8.39e-7`）；256 维与 512 维密文都约 331 KB；撤销探针证明 A 密钥销毁后密文模板仍不可用。
- `low_quality` 是按图像清晰度分位形成的代理条件，LFW 没有正式人群/画质标签；不能把该结果当作真实人群公平性结论。
- 网页的实时 A/B/C 交互页仍保留合成演示数据；`results/lfw_evaluation.json`、各成员 `evidence/*.json` 和实验报告使用的是 LFW 真实测量；两者在界面与文档中明确区分。

### 3.3 证据文件

| 证据 | 路径 |
|---|---|
| 统一 LFW 综合评测 | [`results/lfw_evaluation.json`](results/lfw_evaluation.json) |
| 成员 A：真实 LFW + ArcFace | [`faceid/member_a/evidence/demo_results.json`](faceid/member_a/evidence/demo_results.json) |
| 成员 B：LFW 真实流程与治理证据 | [`faceid/member_b/evidence/demo_results.json`](faceid/member_b/evidence/demo_results.json)、[`audit_log.json`](faceid/member_b/evidence/audit_log.json) |
| 成员 C：LFW + TenSEAL-CKKS | [`faceid/member_c/evidence/demo_results.json`](faceid/member_c/evidence/demo_results.json) |
| A+C 组合 | [`faceid/member_c/evidence/combo_results.json`](faceid/member_c/evidence/combo_results.json) |
| 实验报告完成稿 | [`docs/EXP5实验五_数据应用合规性分析与方案优化实验报告_完成稿.docx`](docs/EXP5实验五_数据应用合规性分析与方案优化实验报告_完成稿.docx) |

---

## 4. 快速开始

### 4.1 推荐环境

项目在 Windows + Conda **Python 3.11** 环境 `faceid311` 中验证：

- `numpy`、`pillow`、`pandas`、`streamlit`、`pytest`
- `onnxruntime`（ArcFace ONNX 推理）
- `tenseal==0.3.18`（成员 C 真实 CKKS）
- 真实照片识别/活体页面还需 `HTML/requirements-photo.txt`（`opencv-python-headless`、`faceliveness`）

```powershell
# 在项目根目录（示例；路径可按本机环境调整）
conda create -n faceid311 python=3.11 -y
conda activate faceid311

python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-optional.txt onnxruntime
python -m pip install -r HTML\requirements-photo.txt
```

> 若不小心只跑基础依赖：C 会自动降级为 `LocalSimulation-非加密`，界面明确显示“明文模拟”，不能当作真实密态证据；A 的 ArcFace 需要 `onnxruntime` + 合并后的权重；真实照片/活体页需要 `faceliveness` 与 `opencv-python-headless`。

### 4.2 准备数据与模型

- LFW 数据目录：`data/raw/lfw-deepfunneled/<人名>/<人名>_*.jpg`
- ArcFace 权重：`models/w600k_r50.onnx.part00` … `part08` 已随仓库分片提交；首次运行 `faceid/member_a/lfw_embedder.py` 会自动拼接、校验大小与 SHA256，生成 `models/w600k_r50.onnx`（大文件不入库）。
- 详细来源与许可记录见 [`docs/COMPLIANCE_CHECKLIST.md`](docs/COMPLIANCE_CHECKLIST.md) 第 7 节。

### 4.3 启动最终可视化网站（推荐演示入口）

```powershell
# 方式一：双击 HTML\启动网站.bat
# 方式二：从项目根目录运行
python -B HTML\server.py --no-browser --port 8765
```

浏览器打开：

```text
http://127.0.0.1:8765/
```

> 网站只绑定 `127.0.0.1`，用于本机演示；其他设备若需使用摄像头，请在自己的电脑上运行同一本地服务并打开 `http://127.0.0.1:8765/`，不要把此服务直接映射到公网。摄像头需要浏览器安全上下文、权限与可用设备；真实照片/活体页面还要求 `faceliveness` 依赖和 `models/w600k_r50.onnx` 完整文件。

### 4.4 运行命令行实验

```powershell
# 统一合成评测（快速冒烟，写入 results/evaluation.json）
python -m faceid.cli evaluate

# 成员 A：真实 LFW + ArcFace 测量
python -m faceid.member_a --output faceid\member_a\evidence\demo_results.json

# 成员 B：真实 LFW 流程与治理测量
python -m faceid.member_b.lfw_eval `
  --output faceid\member_b\evidence\demo_results.json `
  --audit-output faceid\member_b\evidence\audit_log.json

# 成员 C：真实 LFW + TenSEAL-CKKS
python -m faceid.member_c.lfw_eval `
  --output faceid\member_c\evidence\demo_results.json

# A+C 组合：真实 LFW + TenSEAL-CKKS
python -m faceid.member_c.lfw_eval --combo `
  --output faceid\member_c\evidence\combo_results.json

# 从成员证据重新生成网页综合评测快照与离线 demo 快照
python scripts\build_lfw_evaluation.py
```

### 4.5 Streamlit 演示台（另一展示入口）

```powershell
python -m streamlit run app.py
```

如果直接执行 `python app.py`，会因缺少 Streamlit `ScriptRunContext` 输出警告；这是启动方式错误，不是代码异常。

### 4.6 测试

```powershell
# 核心算法与统一接口测试
python -m pytest

# HTML 网站与真实照片接口契约测试
python -B -m unittest discover -s HTML\tests -v
```

当前核心 `pytest` 已通过；HTML 测试为 **18 passed**（含真实照片库驱动 A/B/C 与组合联动断言）。

---

## 5. 目录结构

```text
faceid/
├─ README.md
├─ requirements.txt / requirements-dev.txt / requirements-optional.txt
├─ app.py                          # 原 Streamlit 演示台
├─ main.py                         # PyCharm 命令行入口（python main.py evaluate）
├─ docs/
│  ├─ ROLES_AND_TASKS.md            # 三人分工与验收清单
│  ├─ INTERFACES.md                 # 公共接口与统一指标
│  ├─ REPORT_MAPPING.md             # 报告模板逐栏映射
│  ├─ COMPLIANCE_CHECKLIST.md       # PIPL/生命周期/PIA/许可底稿
│  ├─ DECISIONS.md                  # 方案决策记录
│  ├─ evidence/                     # 证据归档目录
│  ├─ reference/                    # 原始附件与报告模板
│  └─ EXP5实验五_..._完成稿.docx    # 已生成实验报告
├─ faceid/
│  ├─ baseline.py                  # 原方案明文 1:N
│  ├─ config.py / similarity.py / metrics.py / demo_data.py / embedder.py
│  ├─ evaluation.py / cli.py
│  ├─ member_a/                    # 可撤销模板、LFW、ArcFace、evaluation_a、evidence
│  ├─ member_b/                    # verify、policy、audit、workflow、fairness、lfw_eval、evidence
│  └─ member_c/                    # encrypted_match、demo、combo、lfw_eval、evidence
├─ HTML/
│  ├─ dashboard.py                 # 本地 API：合成演示 + 真实照片库 + A/B/C/组合
│  ├─ server.py / 启动网站.bat
│  ├─ photo_service.py             # 真实照片注册/识别/活体
│  ├─ index.html / css/style.css / js/* / assets/logo.svg
│  ├─ js/snapshot.js               # LFW 综合评测离线快照
│  ├─ tests/                       # HTML/照片/组合接口测试
│  └─ requirements-photo.txt
├─ data/raw/lfw-deepfunneled/      # LFW 公开研究照片
├─ models/w600k_r50.onnx.part*     # ArcFace 权重分片（首次运行自动合并）
├─ results/
│  ├─ lfw_evaluation.json          # 网站/报告用真实 LFW 综合评测
│  └─ evaluation.json              # 合成冒烟快照（可重新生成）
├─ scripts/
│  ├─ check_env.py
│  └─ build_lfw_evaluation.py      # 汇总 A/B/C evidence → 网页评测快照
└─ tests/                          # pytest 核心测试
```

---

## 6. 三人分工

| 成员 | 主责区域 | 独立优化方案 | 关键产物 |
|---|---|---|---|
| **A** | 数据与模型层 | 可撤销模板 + 密钥销毁（每用户独立密钥，256 维随机投影；撤销销毁密钥、重签新版本） | `faceid/member_a/`、真实 LFW/ArcFace 证据、`A_REPORT_DRAFT.md` |
| **B** | 系统流程与合规层 | 声明式 1:1 核验 + 灰区人工复核 + 拒绝刷脸同等替代通道 + 目的限制/同意告知 + 最小化审计 | `faceid/member_b/`、`lfw_eval.py`、审计证据、`B_REPORT_DRAFT.md` |
| **C** | 密码计算与展示层 | CKKS 密态相似度：`CKKSClient`/`CKKSServer` 公私钥边界、真实 TenSEAL-CKKS、A+C 组合、网页集成 | `faceid/member_c/`、CKKS/组合证据、`C_REPORT_DRAFT.md` |

详细任务与验收标准见 [`docs/ROLES_AND_TASKS.md`](docs/ROLES_AND_TASKS.md)。

---

## 7. 网页可视化入口说明

最终推荐使用 `HTML/` 下的本地网站（不是仅 Streamlit）：

- **系统总览**：身份、样本、阈值、运行环境与综合状态；
- **真实照片识别**：上传 JPG/PNG/WebP 或摄像头随机动作活体；照片与帧只在本机处理，注册只保存昵称/样本数/512 维 ArcFace 特征到被忽略的 `HTML/.local/real_profiles.json`；
- **1:N 人脸识别**：合成演示身份的明文全库排名；
- **方案 A · 可撤销模板**：撤销/重签/跨密钥不可关联；支持真实照片库身份与合成演示身份；
- **方案 B · 声明式核验**：1:1、灰区、刷卡/人工替代、同意/告知、目的限制和最小化审计；支持真实照片库与合成身份；
- **方案 C · 密态比对**：真实 TenSEAL-CKKS 后端、服务端无私钥验证、密文载荷/耗时；未安装 TenSEAL 时明确降级为明文模拟器；
- **组合方案 · A+B+C**：`B 1:1 → A 256D 模板 → C CKKS`；A 撤销密钥联动阻断 B/C 人脸核验，重签后恢复；支持替代通道；
- **综合评测**：读取 `results/lfw_evaluation.json`（优先）或合成快照，展示四方案任务效果、隐私属性、公平性与成本；
- **实验报告**：读取 A/B/C 的 evidence 脱敏摘要，区分真实 LFW、真实 CKKS 与合成流程。

更细的启动/API/图片活体说明见 [`HTML/README.md`](HTML/README.md)。

---

## 8. 合规与安全声明

- 本项目是课程实验和本地单机演示，**不是生产级门禁系统**；不处理真实学生人脸，LFW 为公开研究数据，输出仅使用合成编号。
- LFW 官方仅声明 `publicly available for research purposes`，没有正式许可证文本；不得将二手来源的 LGPL 结论写入报告。项目只用于非商业课程研究。
- 方案 A 的随机投影/密钥销毁属于教学级可撤销伪名化实现，不是法律意义上的匿名化，也不是生产生物特征加密标准；密钥库是新的单点风险。
- 方案 C 的 CKKS 只保护模板存储与计算机密性；当前客户端/服务端同进程演示，生产需拆分独立服务端、TLS、HSM/TEE、限流与持久化审计。**密文模板本身是可离线使用的比对预言机，方案 C 必须依赖方案 B 的 1:1 约束**。
- 活体检测是课程演示级（随机动作 + 被动分数），不防高精度重放/深度伪造；LFW 已对齐故跳过人脸检测，生产需补齐检测、对齐、活体与真实人群偏差评估。
- 不提交 `.local/real_profiles.json`、密钥、原始照片原图或大型模型完整权重到公开仓库；`.gitignore` 已排除相关本地数据。

---

## 9. 进一步阅读

- [`docs/ROLES_AND_TASKS.md`](docs/ROLES_AND_TASKS.md)：三人分工、实操与验收
- [`docs/INTERFACES.md`](docs/INTERFACES.md)：公共数据、接口和统一指标
- [`docs/REPORT_MAPPING.md`](docs/REPORT_MAPPING.md)：实验报告逐栏填写说明
- [`docs/COMPLIANCE_CHECKLIST.md`](docs/COMPLIANCE_CHECKLIST.md)：PIPL 条款、生命周期、PIA、LFW 许可记录
- [`HTML/README.md`](HTML/README.md)：本地网站启动、实时 API 与真实照片/组合模式
- [`faceid/member_a/README.md`](faceid/member_a/README.md)、[`faceid/member_b/README.md`](faceid/member_b/README.md)、[`faceid/member_c/README.md`](faceid/member_c/README.md)：各成员工作包
- [`results/lfw_evaluation.json`](results/lfw_evaluation.json)：最终 LFW 真实统一评测快照
- [`docs/EXP5实验五_数据应用合规性分析与方案优化实验报告_完成稿.docx`](docs/EXP5实验五_数据应用合规性分析与方案优化实验报告_完成稿.docx)：实验报告完成稿（提交前补封面个人信息并按“姓名+学号+5.docx”重命名）

---

**课程**：《数据科学》实验五  
**选题**：T1 校园人脸识别门禁系统  
**团队**：成员 A（数据与模型层）、成员 B（流程与合规层）、成员 C（密码计算与可视化集成层）

