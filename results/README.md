# 结果目录

`results/lfw_evaluation.json` 是网站“综合评测”页面和离线快照使用的 **LFW-deepfunneled 真实测量汇总**，由 A/B/C 三人的真实 LFW evidence 汇总生成，随仓库提交。

生成/刷新命令：

```powershell
& 'D:\anaconda3\envs\faceid311\python.exe' scripts\build_lfw_evaluation.py
```

`results/evaluation.json` 仍是 `python -m faceid.cli evaluate` 生成的合成演示快照（已被 `.gitignore` 忽略）；网站优先读取 `lfw_evaluation.json`，缺失时才回退到合成快照。

