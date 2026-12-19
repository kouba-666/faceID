# 成员 B 工作包：声明式 1:1 核验 + 同等替代通道

本目录是成员 B 的完整独立工作区，**仅修改本目录内文件**，不修改仓库其他模块。对外保持与仓库原有 `GateVerifier` / `VerificationOutcome` 接口兼容。

## 文件说明

| 文件 | 作用 |
|---|---|
| `verify.py` | 方案 B 核心：1:1 声明式核验、灰区转人工、替代通道、目的限制保护 |
| `fairness.py` | 条件公平性统计（FAR/FRR、分条件 FRR、最大组间差距、灰区率）与治理规则自检 |
| `demo.py` | 成员 B 的独立实操演示与自动化检查脚本 |
| `__main__.py` | 支持 `python -m faceid.member_b` 直接运行 |
| `evidence/demo_results.json` | 最近一次合成演示结果（仅用于工程验证，不是正式实验结论） |
| `B_REPORT_DRAFT.md` | 可直接整理进报告的方案、条款、PIA、演示稿和个人体会草稿 |
| `REPORT_DRAFT.md` | 同 `B_REPORT_DRAFT.md`（便于查找的别名） |

## 方案 B 做了什么

- 原方案：采集一张脸后在全体已注册模板中搜索“你是谁”（**1:N 识别**）。
- 方案 B：用户先通过校园卡/二维码声明身份，摄像头只与**该声明身份自己的模板**比较（**1:1 核验**）。
- 灰区策略：相似度落在 `[threshold - gray_zone_margin, threshold)` 时不自动放行，转刷卡/人工复核。
- 替代通道：拒绝刷脸直接走刷卡/人工通道，不采集人脸且通行结果与刷脸一致；无效凭证仍拒绝。
- 目的限制：`purpose` 只允许 `door_access`，任何考勤/行为管理等目的外调用直接拒绝且不触发生物特征处理。
- 风险边界：方案 B 单独使用时仍保存明文模板，需与 A 的可撤销模板、C 的密态计算组合；B 不替代 A/C。

## 运行方式

在项目根目录执行（本机可用 `D:\anaconda3\python.exe`，若已配置好环境可直接用 `python`）：

```powershell
# 成员 B 演示 + 自检
& 'D:\anaconda3\python.exe' -m faceid.member_b

# 输出 JSON
& 'D:\anaconda3\python.exe' -m faceid.member_b --json

# 重新生成证据文件
& 'D:\anaconda3\python.exe' -m faceid.member_b --output faceid\member_b\evidence\demo_results.json

# 运行仓库原有的成员 B 兼容性测试（不修改该测试）
& 'D:\anaconda3\python.exe' -m pytest tests\test_member_b.py -q
```

## API 速览

```python
from faceid.member_b import GateVerifier

verifier = GateVerifier(templates, threshold=0.68, gray_zone_margin=0.06)

# 1:1 核验
outcome = verifier.verify_1to1("S01", query_embedding)

# 完整通行尝试；allow_face=False 表示用户拒绝刷脸
outcome = verifier.attempt("S01", query_embedding, allow_face=False)
outcome = verifier.attempt("S01", query_embedding, allow_face=False, alternative_method="manual")
outcome = verifier.attempt("S01", query_embedding, allow_face=False, credential_valid=False)
outcome = verifier.attempt("S01", query_embedding, purpose="attendance_tracking")  # 被拒绝
```

`VerificationOutcome` 字段：

- `claimed_user_id, score, granted, route, reason`
- 扩展字段：`purpose, uses_biometrics, required_steps`

主要 `route`：

- `face`：1:1 核验通过并放行
- `manual_review`：低置信度灰区，不自动放行
- `face_denied`：相似度不足拒绝
- `card_or_manual`：替代通道放行
- `alternative_denied`：替代凭证无效拒绝
- `purpose_out_of_scope`：目的外调用被拒绝
- `unknown_identity`：声明身份未注册

## 当前合成演示结果（可复现）

来源：`evidence/demo_results.json`，随机种子 `20261215`，阈值 `0.68`，灰区宽度 `0.06`，数据为仓库合成 embedding。

- S01 正常样本：原方案预测 `S01`，score `0.943`；方案 B 1:1 score `0.943`，`route=face`。
- 冒名样本（声称 S01）：score `0.039`，`route=face_denied`，拒绝。
- 构造灰区样本：score `0.650`，`route=manual_review`，不自动放行。
- 治理检查 6 项全部 PASS；合成数据总体 success `1.000`、FAR `0.000`、FRR `0.000`、组间 FRR 差 `0.000`、`route_counts={'face':24,'face_denied':4}`。

> 警告：以上来自合成 embedding，只能证明流程和代码可运行；正式报告必须等 A 接入公开真实数据/模型、B 冻结正式分组口径后重新运行。合成数据 0 错误不代表真实系统零误差，也不代表真实公平。

