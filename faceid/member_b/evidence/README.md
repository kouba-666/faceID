# 成员 B 证据目录

- `demo_results.json`：运行 `python -m faceid.member_b --output faceid/member_b/evidence/demo_results.json --audit-output faceid/member_b/evidence/audit_log.json` 生成。
- `audit_log.json`：同一次运行导出的最小化审计日志，只含决策元数据，不含原图、embedding、完整身份号。

重要：当前数据为仓库合成 embedding，仅用于验证流程与代码，不是正式实验精度或法律结论。正式提交前，请用 A 提供的公开真实 embedding 和全组冻结阈值重新运行，并保留命令、环境版本和输出文件。

