# 成员 B 证据目录

- `demo_results.json`：当前为 **LFW-deepfunneled + ArcFace R50 真实测量**（`is_synthetic=false`，阈值 0.22 在验证集选出）。
- `audit_log.json`：同一次 LFW 演示导出的最小化审计日志，只含决策元数据，不含原图、embedding 或完整身份号。

复现命令：

```powershell
& 'D:\anaconda3\envs\faceid311\python.exe' -m faceid.member_b.lfw_eval `
  --output faceid\member_b\evidence\demo_results.json `
  --audit-output faceid\member_b\evidence\audit_log.json
```

