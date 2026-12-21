# 成员 B 工作包：声明式 1:1 核验 + 同等替代通道

本目录是成员 B 的一步到位交付包，**只修改本目录内文件**，不触碰 A、C 或仓库其他模块。原有 `GateVerifier` / `VerificationOutcome` 接口保持兼容，同时把策略、灰区复核、同意/告知、目的限制、最小化审计、阈值校准、公平性统计和一键演示全部封装完成。

## 文件说明

| 文件 | 作用 |
|---|---|
| `verify.py` | 核心门禁器：1:1 核验、灰区、替代通道、目的限制、同意/告知保护、最小化审计挂接 |
| `policy.py` | 可执行策略层：`AccessRequest`、`ConsentContext`、策略矩阵 |
| `audit.py` | 最小化审计日志：只记录决定元数据，不保存原图、embedding、完整身份号 |
| `workflow.py` | 一键流程：策略检查 → 1:1/替代通道 → 灰区复核 → 审计 |
| `fairness.py` | FAR/FRR、条件公平性、阈值扫描/校准、1:N→1:1 范围缩减 |
| `demo.py` | 一键实操演示与证据导出 |
| `selftest.py` | 本目录独立的 8 项单元自测，不修改仓库 `tests/` |
| `__main__.py` | 支持 `python -m faceid.member_b` 直接运行 |
| `evidence/demo_results.json` | 完整合成演示证据（含场景、阈值曲线、审计、报告摘要） |
| `evidence/audit_log.json` | 单独导出的最小化审计日志证据 |
| `B_REPORT_DRAFT.md` / `REPORT_DRAFT.md` | 报告材料、条款底稿、PIA、实操脚本与个人体会 |

## 方案 B 完整能力

1. **1:N → 1:1**：学生先刷卡/扫码声明身份，摄像头只与声明身份本人的模板比较；6 个原型身份时每次请求由 6 次比较降为 1 次。
2. **灰区不自动放行**：分数在 `[threshold-gray_margin, threshold)` 内时返回 `manual_review`，可继续转人工/替代通道复核。
3. **拒绝刷脸权利**：`allow_face=False` 时走 `card_or_manual`，`uses_biometrics=False`、`required_steps=1`，不因拒绝刷脸降低通行权。
4. **安全底线**：替代凭证无效返回 `alternative_denied`，不能以“便利”绕过核验。
5. **目的限制**：`purpose` 只允许 `door_access`；`attendance_tracking` 等目的外调用在进入人脸比对前返回 `purpose_out_of_scope`。
6. **单独同意与告知**：开启 `require_separate_consent=True` 后，缺少单独同意返回 `consent_required`、未确认告知返回 `notice_required`，均不触发生物特征处理。
7. **最小化审计**：记录 `route/granted/decision_code/confidence_band/uses_biometrics/required_steps/score(若有)/reason`；身份号先哈希成 subject token，不记录原图或 embedding。
8. **阈值校准**：合成演示上扫描 0.55–0.80，在 `max_far≤0.01`、`min_tar≥0.95` 约束下推荐阈值 0.68（只用于演示）。
9. **独立自测**：8 项 `unittest` 覆盖边界、灰区、目的、同意、审计、阈值等；仓库原 `pytest` 17 项仍全部通过。

## 运行方式

在项目根目录执行（本机可用 `D:\anaconda3\python.exe`；若环境已配置可直接 `python`）：

```powershell
# 一键演示 + 全部自检
& 'D:\anaconda3\python.exe' -m faceid.member_b

# 重新生成完整证据与审计日志（只写 member_b/evidence）
& 'D:\anaconda3\python.exe' -m faceid.member_b `
    --output faceid\member_b\evidence\demo_results.json `
    --audit-output faceid\member_b\evidence\audit_log.json

# 成员 B 独立自测
& 'D:\anaconda3\python.exe' -m unittest faceid.member_b.selftest -v

# 全组原有测试（不修改 tests/）
& 'D:\anaconda3\python.exe' -m pytest tests\test_member_b.py -q

# 展示台：原有 app.py 的 B 页签会自动使用本模块
& 'D:\anaconda3\python.exe' -m streamlit run app.py
```

## API 速览

```python
from faceid.member_b import (
    AccessRequest,
    AuditLog,
    ConsentContext,
    DoorAccessWorkflow,
    GateVerifier,
)

verifier = GateVerifier(templates, threshold=0.68, gray_zone_margin=0.06)
audit = AuditLog(salt=b"demo-salt")
workflow = DoorAccessWorkflow(verifier, audit_log=audit, require_separate_consent=True)

# 带刷脸
flow = workflow.process_face("S01", query_embedding, separate_consent=True, notice_acknowledged=True)

# 拒绝刷脸 / 人工 / 无效卡
alt_card = workflow.process_alternative("S01", method="card", credential_valid=True)
alt_manual = workflow.process_alternative("S01", method="manual")
alt_invalid = workflow.process_alternative("S01", credential_valid=False)

# 灰区复核
if flow.outcome.route == "manual_review":
    resolved = workflow.resolve_gray_zone(flow, method="manual")
```

`VerificationOutcome` 字段：`claimed_user_id, score, granted, route, reason, purpose, uses_biometrics, required_steps, decision_code, confidence_band, next_action, comparison_scope, candidate_count, audit_event_id`。

主要路由：`face`（放行）、`manual_review`（灰区转复核）、`face_denied`（拒绝）、`card_or_manual`（替代通道放行）、`alternative_denied`（替代凭证无效）、`purpose_out_of_scope`（目的外阻断）、`consent_required`、`notice_required`、`unknown_identity`。

## 当前合成演示结果

来源：`evidence/demo_results.json` 与 `evidence/audit_log.json`；种子 `20261215`；阈值 `0.68`；灰区 `0.06`。

- 真人正常样本：原方案预测 `S01` score `0.943`；方案 B 1:1 score `0.943`、`route=face`、`granted=True`。
- 冒名样本声称 `S01`：score `0.039`、`route=face_denied`、`granted=False`。
- 灰区构造样本：score `0.650`、`route=manual_review`；复核后 `route=card_or_manual`、`granted=True`。
- 拒绝刷脸/人工：`uses_biometrics=False`、`required_steps=1`、放行；无效卡 `alternative_denied`。
- 合规自检：8 项治理检查全部 PASS；完整场景检查 11 项全部通过。
- 统一指标：success `1.000`、FAR `0.000`、FRR `0.000`、最大组间 FRR 差 `0.000`、`route_counts={'face':24,'face_denied':4}`。
- 检索范围：6 个注册身份时，从 6 次比较降为 1 次（减少 5 次）。
- 审计摘要：10 条事件，放行 4、拒绝 6；生物特征事件 3、非生物特征事件 7；事件中不含原图、embedding、完整用户 ID。
- 合成数据阈值校准：在 `max_far≤0.01, min_tar≥0.95` 约束下推荐 `0.68`。

> 警告：以上全部来自合成 embedding，只用于证明流程与代码可以运行；不等同于真实精度、真实公平或真实法律结论。正式报告必须等 A 提供公开真实数据/模型并冻结测试集、由全组统一阈值后重新运行。单独方案 B 仍保存明文模板，需与 A、C 组合。

