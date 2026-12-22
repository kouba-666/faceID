# 成员 C 工作包：CKKS 密态相似度（服务端只算密文）

本目录是成员 C 的完整工作区；当前 `evidence/demo_results.json` 与 `evidence/combo_results.json` 已更新为 **LFW-deepfunneled 公开照片 + ArcFace R50 + 真实 TenSEAL-CKKS 的真实测量**（`is_synthetic=false`），与成员 A 使用同一 LFW 划分、同一特征提取器和同一阈值选择方法。

## 文件说明

| 文件 | 作用 |
|---|---|
| `encrypted_match.py` | 核心：`CKKSClient`（含私钥）、`CKKSServer`（公开上下文+密文模板）、`TenSEALMatcher`、`SimulationMatcher` |
| `demo.py` | 合成数据交互演示、边界自检、稳态性能基准（网页/单元测试保留） |
| `lfw_eval.py` | **真实 LFW 测量入口**：C 单独与 A+C 组合均使用同一 LFW 测试集 |
| `combo.py` | 原合成 A+C 组合实验（保留作合成演示/回归） |
| `evidence/demo_results.json` | 当前最终 C LFW 真实测量：`TenSEAL-CKKS`，阈值 0.22 |
| `evidence/combo_results.json` | 当前最终 A+C 组合 LFW 真实测量：阈值 0.23 |
| `C_REPORT_DRAFT.md` | 已更新为真实 LFW 报告草稿、边界风险、实操脚本与个人体会 |

## 当前最终结果（真实 LFW）

共同数据口径：

- LFW-deepfunneled，扫描到 1,680 个照片数 ≥2 的身份；ArcFace R50 ONNX（512 维 L2 归一化）；
- seed `20261215`；fit 400（PCA 对照）、val 60+30、test 120+60（已注册+冒名）；
- 实际测试集：460 个真人 probes + 293 个冒名 probes；
- 阈值只在验证集选定后冻结，测试集不调参。

### C 单独（原始 512 维 + CKKS）

- C 使用与 B 相同的声明式 1:1 得分定义，验证集选出阈值 `0.22`；
- 验证集：FAR `0.1073`、FRR `0.0663`、balanced accuracy `0.9132`、AUC `0.9648`；
- 测试集：success `0.9084`、balanced accuracy `0.9033`、FAR `0.1195`、FRR `0.0739`、TAR `0.9261`；
- 条件公平性：normal FRR `0.0616`（276 样本）、low_quality FRR `0.0924`（184 样本），差 `0.0308`；
- 最大分数误差 `2.19e-6`（容差 `1e-4`），753 个测试决策与明文逐样本一致；
- 主流程：120 次模板加密、753 次核验；模板密文均值 `331,360 B`、查询 `331,376 B`、分数 `235,069 B`；
- 服务端内积均值 `10.43 ms`、端到端均值 `14.76 ms`；稳态 100 次：服务端 `10.35 ms`（p99 `10.90 ms`）、端到端 `14.72 ms`（p99 `15.32 ms`）；
- 自检 13 项全部 PASS：真实 LFW、真实 CKKS、阈值验证集选择、服务端无私钥、尝试解密失败、白盒无明文、决策一致、误差达标等。

### A+C 组合（256 维可撤销模板 + CKKS）

- 阈值沿用 A 投影在验证集选出的 `0.23`；
- 同测试集三方一致：baseline success/FAR/FRR = `0.9708 / 0.0137 / 0.0391`；A = `0.8765 / 0.1638 / 0.0978`；组合 = `0.8765 / 0.1638 / 0.0978`；
- 密态额外 FRR `0.000`；最大分数误差 `8.39e-7`，决策逐样本一致；
- 模板加密 120 次、核验 753 次；组合稳态服务端均值 `9.56 ms`（p99 `10.02 ms`）、端到端均值 `13.83 ms`（p99 `14.68 ms`）；
- 密文大小：256 维 `331,583 B` vs 512 维 `331,421 B`（差 162 B）——CKKS 密文由参数决定，模板压缩不节省密文存储；
- 撤销探针：撤销前 `0.3997` → 销毁 A 密钥后状态 `revoked`；旧密文仍在服务端但解出仅 256 维，无法还原 512 维原始特征；跨版本 `-0.0309 < 0.23`。

## 运行方式

```powershell
# C 单独：真实 LFW + TenSEAL-CKKS
& 'D:\anaconda3\envs\faceid311\python.exe' -m faceid.member_c.lfw_eval `
  --output faceid\member_c\evidence\demo_results.json

# A+C 组合：真实 LFW + TenSEAL-CKKS
& 'D:\anaconda3\envs\faceid311\python.exe' -m faceid.member_c.lfw_eval --combo `
  --output faceid\member_c\evidence\combo_results.json

# 合成实时演示 / 边界自检 / 回归
& 'D:\anaconda3\envs\faceid311\python.exe' -m faceid.member_c

# 全组测试
& 'D:\anaconda3\envs\faceid311\python.exe' -m pytest
```

`lfw_eval.py` 优先读取 `data/processed/lfw_arcface_eval_seed20261215.pkl` 缓存；缺失时自动复用 A 的 `lfw_data` 与 ArcFace 代码重建。

## 关键边界与局限

- 服务端上下文无秘钥、尝试解密失败、白盒审计无明文；但客户端/服务端目前在同一进程演示，生产应拆独立服务器并配 TLS、HSM/TEE；
- **密文模板是可离线使用的比对预言机**：公开上下文与私钥/泄露密文可让攻击者做 1:N 穷举，所以 C 必须依赖 B 的 1:1 与目的限制；
- CKKS 不解决模型偏差、误识、活体检测；终端判定导致服务端不知道最终是否放行，完整审计需终端回写结果；
- 网页交互页仍可用合成演示，报告页读取当前真实 LFW 证据；不要把合成交互的 0 错误与真实 LFW 结果混为一谈。

