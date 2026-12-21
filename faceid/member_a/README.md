# 成员 A 工作包：可撤销模板 + 密钥销毁

本目录是成员 A 的完整独立工作区。对外保持与仓库原有 `CancelableTemplateEngine` /
`TemplateRecord` / `TemplateVerification` 接口兼容，不修改 member_b / member_c。

## 文件说明

| 文件 | 作用 |
|---|---|
| `template.py` | 方案 A 核心（脚手架原有）：可撤销模板、密钥库、销毁与重新签发 |
| `lfw_data.py` | LFW 公开数据加载、身份筛选、fit/val/test 划分、防泄露设计 |
| `lfw_embedder.py` | ArcFace（ONNX）特征提取器；PCA 版仅作对照实验保留 |
| `evaluation_a.py` | 验证集选阈值 → 冻结 → 测试集算最终指标；原方案与方案 A 同口径对比 |
| `demo.py` | 成员 A 的独立实操演示与自动化自检脚本 |
| `__main__.py` | 支持 `python -m faceid.member_a` 直接运行 |
| `evidence/demo_results.json` | 最近一次真实 LFW 运行结果 |
| `A_REPORT_DRAFT.md` | 可直接整理进报告的方案、指标、局限与个人体会草稿 |

## 方案 A 做了什么

- 原方案：中央库保存**明文特征模板**，任何人拿到库就能比对，毕业后难以证明彻底删除。
- 方案 A：注册时为每人签发独立随机密钥，密钥决定一个随机投影矩阵，
  把 512 维原始特征映射成 256 维模板；**数据库只存模板，密钥单独存放在 KeyVault**。
- 撤销（毕业/撤回同意）：销毁密钥。归档备份里的旧模板向量还在，
  但系统无法重建同一投影，旧模板**永久失去比对能力**——这是对 PIPL 第 47 条删除权的落地。
- 重新签发：新密钥 + 新模板，旧模板与新模板**不可关联**（跨密钥相似度接近 0）。

## 运行方式

**需要 Python 3.11 环境**（onnxruntime 在 3.14 上没有 wheel）。本项目已建好独立环境，
不影响你原有的 Anaconda 环境：

```powershell
# 成员 A 演示 + 自检（自动检测 LFW 数据）
& 'C:\Users\26030\anaconda3\envs\faceid311\python.exe' -m faceid.member_a

# 只输出 JSON
& 'C:\Users\26030\anaconda3\envs\faceid311\python.exe' -m faceid.member_a --json

# 重新生成证据文件
& 'C:\Users\26030\anaconda3\envs\faceid311\python.exe' -m faceid.member_a --output faceid/member_a/evidence/demo_results.json

# 跑仓库原有的成员 A 兼容性测试
& 'C:\Users\26030\anaconda3\envs\faceid311\python.exe' -m pytest tests/test_member_a.py -q
```

如果环境丢了，重建方式：

```powershell
conda create -n faceid311 python=3.11 -y
& 'C:\Users\26030\anaconda3\envs\faceid311\python.exe' -m pip install `
    --index-url https://mirrors.aliyun.com/pypi/simple/ `
    onnxruntime numpy pillow scikit-learn pytest
```

## 数据与模型准备

### 1. LFW 数据（约 118 MB）

官方站点 `vis-www.cs.umass.edu` 在部分网络下不可达，可用镜像：

- ModelScope 镜像（已验证，SHA256 `fff0f15b...ba10`，含 deepfunneled 对齐图）：
  `https://www.modelscope.cn/datasets/Composable/labeled_faces_in_the_wild`

解压到 `data/raw/lfw-deepfunneled/`，最终结构：
`data/raw/lfw-deepfunneled/<人名>/<人名>_0001.jpg`

### 2. ArcFace 权重（约 166 MB）

**无需下载**：权重已随仓库以 9 个 20MB 分片提交
（`models/w600k_r50.onnx.part00` … `part08`，因超过 GitHub 单文件 100MB 上限）。
首次运行 `python -m faceid.member_a` 时，`ensure_model_file()` 会自动按顺序拼接成
`models/w600k_r50.onnx` 并校验 SHA256（`4c06341c…c619e43`，174,383,860 字节），
之后直接复用。

如需手动下载：`https://hf-mirror.com/public-data/insightface` 的
`models/buffalo_l/w600k_r50.onnx` 放到 `models/w600k_r50.onnx` 即可。

> 为什么不用 insightface 包：它在 Windows 上没有预编译 wheel，需要源码编译。
> LFW deepfunneled 是已对齐人脸，可以跳过人脸检测，直接用 onnxruntime 跑识别模型。

`data/raw/lfw-deepfunneled/` 照片与 `models/*.part*` 分片已随仓库提交（见
`docs/COMPLIANCE_CHECKLIST.md` 7.1、7.5）；`data/raw/` 下的压缩包、CSV 与
`models/` 下的完整 onnx 仍被 `.gitignore` 排除，不会入库。

## 防泄露设计（报告「验证依据」第 2 条）

身份被切成三组，**组间不重叠**：

| 组 | 用途 | 默认规模 |
|---|---|---|
| fit | 只用于拟合 PCA，不参与任何指标计算 | 400 个身份 |
| val | 只用于选择阈值 | 60 已注册 + 30 冒名 |
| test | 阈值冻结后计算最终指标 | 120 已注册 + 60 冒名 |

原方案与方案 A 各自在验证集上选阈值（投影会改变相似度分布，不能共用一个阈值），
选完冻结再用于测试集。

## 当前实测结果（真实 LFW 数据）

来源：`evidence/demo_results.json`，随机种子 `20261215`，模板维度 `256`，
数据为 LFW deepfunneled（照片数 ≥2 的 1,680 个身份），特征提取器为 ArcFace R50。

8 项自检全部 PASS。

| 指标 | 原方案（明文，1:1 口径） | 方案 A（可撤销模板） |
|---|---|---|
| 阈值（验证集选定） | 0.28 | 0.23 |
| FAR | 0.014 | 0.164 |
| FRR | 0.039 | 0.098 |
| task_success_rate | 0.971 | 0.876 |
| 模板字节 | 4096 B | 2048 B |
| 额外密钥 | 无 | 32 B |
| 保存明文模板 | 是 | **否** |

可撤销性：撤销前 score `0.395` 放行 → 撤销后 `status=revoked` 拒绝
→ 重新签发后 score `0.421` 放行。归档中旧模板向量仍完整（模长 1.0），但无法参与比对。

不可关联性：跨密钥相似度 `0.0605`（接近 0），同密钥相似度 `0.4513`（明显更高）。

**方案 A 的准确率代价是真实存在的**（success 0.971 → 0.876），
这是随机投影从 512 维压到 256 维损失信息的必然结果，报告中应如实呈现。

> 参考：若原方案按 1:N 口径（对全部 120 个注册模板取最高分）计算，
> FAR 会升到 0.846。这说明 1:N 检索会显著放大误识风险，
> 也正是成员 B 方案（1:1 核验）的价值所在。

## 指标口径说明（重要）

原方案与方案 A 的冒名样本**必须用同一口径**：

- 方案 A 是 1:1 核验：冒名者只与「声称的身份」比 1 次；
- 原方案是 1:N 识别：冒名者对全部 N 个模板取最高分。

若直接拿 1:N 的 FAR 与方案 A 的 1:1 FAR 比较，会得出「方案 A 更准」的错误结论
（N 次取最大值天然抬高得分）。本模块在 `evaluation_a.py` 中对基线同时计算
1:1 与 1:N 两种口径，对比时统一用 1:1，1:N 数值仅作参考保留。

## 已知局限

1. **随机投影是教学级实现**，不是生产级生物特征加密标准；
2. 威胁模型不含「模板被大规模窃取后的重建攻击」；
3. **方案 A 有真实的准确率代价**（success 0.971 → 0.876），
   这是为可撤销性付出的代价，不应回避；
4. ArcFace 跳过了人脸检测（依赖 LFW 已对齐的前提），
   真实门禁场景必须补人脸检测与活体检测；
5. `low_quality` 条件是用拉普拉斯方差（清晰度）算出的**代理指标**，
   不是真实弱光/模糊标签，也不能当作人口学分组的公平性证据；
6. 未覆盖活体检测，照片攻击不在防护范围内。

## 踩过的坑（供 B/C 参考）

**线性方法在 LFW 上不可用。** 最初实现的是 PCA 白化特征提取器，
实测 AUC 仅 0.63（随机是 0.5），真人相似度 0.018、冒名 -0.008，几乎重叠，
FRR 高达 0.978，识别完全失效。换成监督式 LDA 只到 0.78，
提高分辨率到 125×125 也无改善——这是线性方法的天花板。
最终改用 ArcFace（ONNX），AUC 0.98。

原因：PCA 保留**方差最大**的方向，而人脸识别需要**区分不同人**的方向。
LFW 是非约束人脸，方差最大的方向恰恰是姿态、光照等干扰因素。

`LFWPCAEmbedder` 仅作为这个对照实验保留在代码里，
**不要用它产出报告里的任何指标**。
