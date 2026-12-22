# 成员 B 工作包：声明式 1:1 核验 + 同等替代通道

本目录是成员 B 的完整独立工作区，只修改本目录内文件。`evidence/demo_results.json` 与 `evidence/audit_log.json` 已更新为 **LFW-deepfunneled 公开照片 + ArcFace R50 的真实测量**，与成员 A 使用同一数据划分和同一阈值选择方法。合成 embedding 仅保留在原有实时演示/单元自测模式中。

## 文件说明

| 文件 | 作用 |
|---|---|
| `verify.py` | 核心门禁器：1:1 核验、灰区、替代通道、目的限制、同意/告知保护、最小化审计挂接 |
| `policy.py` | 策略层：`AccessRequest`、`ConsentContext`、策略矩阵 |
| `audit.py` | 最小化审计日志：只记录决定元数据，不保存原图、embedding、完整身份号 |
| `workflow.py` | 端到端流程：策略检查 → 1:1/替代通道 → 灰区复核 → 审计 |
| `fairness.py` | FAR/FRR、条件公平性、阈值扫描、1:N→1:1 范围缩减 |
| `lfw_eval.py` | **真实 LFW 测量入口**：复用 A 的划分/ArcFace/阈值选择，生成真实 B 证据 |
| `demo.py` | 原合成交互演示与自检，保留用于网页实时演示 |
| `selftest.py` | 本目录独立的 8 项单元自测，不修改仓库 `tests/` |
| `evidence/demo_results.json` | 当前最终 B 证据：LFW 真实测量（`is_synthetic=false`） |
| `evidence/audit_log.json` | 当前最终最小化审计日志证据（对应 LFW 测试场景） |

## 当前最终结果：LFW 真实测量

- 数据：LFW-deepfunneled，ArcFace R50（512 维），seed `20261215`
- 划分：与 A 相同（fit 400；val 60 已注册 + 30 冒名；test 120 已注册 + 60 冒名）
- 实际样本：val 166 真人 probes + 177 冒名 probes；test 460 真人 probes + 293 冒名 probes
- 阈值：B 使用声明的 1:1 得分，在验证集按与 A 相同的 `max_balanced_accuracy` 规则选出 `0.22`，冻结后用于测试集
- 验证集：FAR `0.1073`、FRR `0.0663`、balanced accuracy `0.9132`、AUC `0.9648`
- 测试集：任务成功率 `0.9084`、balanced accuracy `0.9033`、FAR `0.1195`、FRR `0.0739`、TAR `0.9261`
- 灰区：阈值 0.22、灰区宽度 0.06；测试集真人样本中 `4.78%` 进入 `manual_review`
- 测试路由：`face=461`、`face_denied=196`、`manual_review=96`
- 条件公平性：`normal` FRR `0.0616`（276 样本）、`low_quality` FRR `0.0924`（184 样本），差 `0.0308`
- 1:N → 1:1：120 个注册身份时比较次数从 `120` 降为 `1`，减少 `119` 次（`99.17%`）
- 治理自检：8/8 PASS；完整场景检查 13/13 PASS；`all_passed=true`

### 与 A 同表参考

同批 LFW 测试集由 `run_full_evaluation` 重新计算：

| 口径 | 阈值 | 成功率 | FAR | FRR |
|---|---:|---:|---:|---:|
| A 参考：原方案 1:1 | 0.28 | 0.9708 | 0.0137 | 0.0391 |
| A 方案：可撤销模板 | 0.23 | 0.8765 | 0.1638 | 0.0978 |
| B 主张量（自身验证阈值） | 0.22 | 0.9084 | 0.1195 | 0.0739 |
| B 在 A 基线阈值 0.28 下的参考 | 0.28 | 0.9203 | 0.0137 | 0.1217 |

> B 的 1:1 得分定义（只与声明身份模板比较）与 A baseline 的得分定义不同，因此各自在验证集选阈值；证据里同时给出 A reference 与“B at A threshold”参考，避免口径混淆。

## 运行方式

在项目根目录执行（真实 LFW 需要已安装的 `faceid311` 环境）：

```powershell
# 重新生成 B 的真实 LFW 证据（最终提交用）
& 'D:\anaconda3\envs\faceid311\python.exe' -m faceid.member_b.lfw_eval `
    --output faceid\member_b\evidence\demo_results.json `
    --audit-output faceid\member_b\evidence\audit_log.json

# 合成交互演示（网页/自测仍可用）
& 'D:\anaconda3\envs\faceid311\python.exe' -m faceid.member_b

# 成员 B 独立自测
& 'D:\anaconda3\envs\faceid311\python.exe' -m unittest faceid.member_b.selftest -v

# 全组测试
& 'D:\anaconda3\envs\faceid311\python.exe' -m pytest
```

`lfw_eval.py` 优先读取 `data/processed/lfw_arcface_eval_seed20261215.pkl` 缓存；缓存不存在时会自动调用成员 A 的 `lfw_data`/ArcFace 代码重新生成。

## 方案 B 的核心设计

1. **1:N → 1:1**：学生先声明身份，只与本人模板比较一次；
2. **灰区不自动放行**：`[threshold-margin, threshold)` 转 `manual_review`，复核后才可放行；
3. **同等替代通道**：拒绝刷脸走 `card_or_manual`，`uses_biometrics=False`、`required_steps=1`；无效卡拒绝；
4. **目的限制**：只允许 `door_access`，目的外调用 `purpose_out_of_scope`；
5. **单独同意/告知**：可开启检查，缺失返回 `consent_required`/`notice_required`，不启动人脸比对；
6. **最小化审计**：不记录原图、embedding 或完整用户 ID，只记录决定元数据。

> 证据已经切换为真实 LFW；网页中的“方案 B”交互页仍是合成演示数据，报告页读取的是当前真实 LFW 证据。B 单独仍存明文模板，完整方案应与 A/C 组合。

