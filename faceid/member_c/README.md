# 成员 C 工作包：CKKS 密态相似度（服务端只算密文）

本目录是成员 C 的独立工作区。对外保持与仓库原有 `get_matcher()` / `MatchArtifact` 接口兼容，`evaluation.py` 与 `app.py` 的「④ C 密态比对」「⑤ 统一比较」无需重写即可复用。

## 文件说明

| 文件 | 作用 |
|---|---|
| `encrypted_match.py` | 方案 C 核心：`CKKSClient`（含私钥，终端加密/解密）、`CKKSServer`（无秘钥公开上下文，密文内积）、`TenSEALMatcher`、`SimulationMatcher` |
| `demo.py` | 成员 C 的独立实操演示、加密/解密边界自检、稳态性能基准 |
| `__main__.py` | 支持 `python -m faceid.member_c` 直接运行 |
| `evidence/demo_results.json` | 最近一次演示结果（合成数据，仅用于工程验证，不是正式实验结论） |
| `C_REPORT_DRAFT.md` | 可直接整理进报告：方案 C 行、比较表 C 列、威胁模型、演示脚本、个人体会草稿 |

## 方案 C 做了什么

- 原方案：注册特征以明文特征模板存在中央服务器，服务端直接做明文余弦比对。
- 方案 C（只改计算层）：
  1. 注册时由闸机/终端（`CKKSClient`，持有含私钥的 CKKS 上下文）把特征加密，只把**模板密文**上传，服务端（`CKKSServer`）只存密文；
  2. 通行时终端把现场特征加密为**查询密文**发给服务端；
  3. 服务端只加载**去私钥的公开上下文**（含公钥与 Galois/重线性化计算密钥），在密文上计算内积，返回**分数密文**；
  4. 分数密文回到终端，由终端用私钥解密得到相似度，再按统一阈值 0.68 决定放行/拒绝；
  5. 服务端无法解密：`server.has_secret_key` 为 `False`，`server.try_decrypt(score_ct)` 必然失败，已纳入自动化自检。
- 方案 C 单独使用不解决：明文模板留存期限与删除、拒绝刷脸的替代通道、模型偏差与活体检测；这些分别对应方案 A、方案 B 与后续工作。完整方案仍建议 A + B + C 组合。

## 运行方式

在项目根目录执行（本机环境为 conda 前缀环境 `.venv`，Python 3.11.18，TenSEAL 0.3.18）：

```powershell
# 成员 C 演示 + 边界自检 + 性能基准
.\.venv\python.exe -m faceid.member_c

# 只输出 JSON
.\.venv\python.exe -m faceid.member_c --json

# 重新生成证据文件
.\.venv\python.exe -m faceid.member_c --output faceid\member_c\evidence\demo_results.json

# 运行成员 C 测试
.\.venv\python.exe -m pytest tests\test_member_c.py -q

# 启动演示台，看「④ C 密态比对」与「⑤ 统一比较」
.\.venv\python.exe -m streamlit run app.py
```

若环境没有 TenSEAL，`get_matcher()` 会退回 `LocalSimulation-非加密` 模拟器（`is_secure=False`、`artifact_bytes=0`），演示脚本的 `real_ckks_backend` 等检查会失败并以非零码退出——这是有意设计，避免把模拟器当成加密证据。

## API 速览

```python
from faceid.member_c import CKKSClient, CKKSServer, TenSEALMatcher, get_matcher

matcher = get_matcher()                 # TenSEAL 可用则为 TenSEALMatcher，否则 SimulationMatcher
artifact = matcher.compare(vec_a, vec_b)
artifact.score                          # 解密后的余弦相似度
artifact.server_ms / total_ms           # 服务端密文内积耗时 / 端到端耗时
artifact.encrypt_ms / decrypt_ms        # 终端加密 / 解密耗时
artifact.artifact_bytes                 # 模板密文字节数（= template_ciphertext_bytes）
artifact.query_ciphertext_bytes         # 查询密文字节数
artifact.score_ciphertext_bytes         # 分数密文字节数
artifact.server_has_secret_key          # 期望 False（服务端无秘钥）
artifact.server_can_decrypt             # 期望 False（服务端尝试解密失败）
artifact.is_secure                      # 真实 CKKS 为 True；模拟器为 False

# 手动拆开客户端/服务端验证边界
client = CKKSClient()
server = CKKSServer(client.public_context_bytes())
ct_t = client.encrypt(vec_a); ct_q = client.encrypt(vec_b)
server.register_template("S01", ct_t)
score_ct, server_ms = server.encrypted_dot(ct_t, ct_q)
server.try_decrypt(score_ct)            # False（无秘钥）
client.decrypt_score(score_ct)          # 与明文余弦一致（误差约 1e-6）
```

`MatchArtifact` 字段：`score, server_ms, total_ms, artifact_bytes, preview_bytes, backend, is_secure, note`（旧字段保持不变），新增带默认值的 `encrypt_ms, decrypt_ms, template_ciphertext_bytes, query_ciphertext_bytes, score_ciphertext_bytes, server_has_secret_key, server_can_decrypt`。

## 当前合成演示结果（可复现）

来源：`evidence/demo_results.json`；随机种子 `20261215`；阈值 `0.68`；数据为仓库合成 embedding（`512` 维）；重复 20 次取均值。

- 密态分数 vs 明文余弦：真人样本 `0.9426 vs 0.9426`，误差 `6.89e-07`；冒名样本（声称 S01）`0.0390 vs 0.0390`，误差 `7.81e-07`；全部 28 个探针最大误差 `1.02e-06`，逐样本阈值决策与明文完全一致。
- 边界自检 11 项全部 PASS：服务端上下文不含私钥、服务端尝试解密失败、服务端只保存密文模板、客户端可用私钥解出分数等。
- 稳态单次查询（模板密文已入库）：服务端密文内积 `10.38 ms`（中位数 `10.25 ms`）；端到端 `14.76 ms`（中位数 `14.70 ms`）；其中查询加密 `3.44 ms`、终端解密 `0.94 ms`。
- 密文载荷：模板 `330,939 B`、查询 `331,082 B`、分数密文 `235,155 B`（明文特征为 `4,096 B`，密文约 81 倍）；服务端公开上下文（含计算密钥）约 `33.7 MB`。
- 汇总（合成数据）：success `1.000`、FAR `0.000`、FRR `0.000`、模块内平均服务端 `10.61 ms`、平均端到端 `18.27 ms`、平均模板密文 `331,448 B`。

> 警告：以上来自合成 embedding，只能证明实现与流程可运行；正式报告必须等成员 A 接入公开真实数据/模型后重新运行 `python -m faceid.cli evaluate` 并替换数字。合成数据零错误不代表真实系统零误差，也不代表真实公平。

## 与统一评测/演示台的关系

- `results/evaluation.json` 的 `schemes.scheme_c` 由 `evaluation.py` 调用 `get_matcher()` 产出：`privacy.real_encryption_evidence=true`、`privacy.backend="TenSEAL-CKKS"`、`task_effect.max_score_error_vs_plaintext` 由本模块的密态分数与明文余弦之差给出；`cost.avg_latency_ms` 为 `compare()` 中的服务端密态内积耗时，`cost.total_roundtrip_ms` 为端到端耗时，`cost.template_bytes` 为模板密文载荷。
- `app.py`「④ C 密态比对」页签展示解密后相似度、服务端密态耗时、端到端耗时、密文载荷（模板/查询/分数）、终端加解密耗时，以及「服务端无秘钥、尝试解密失败」的边界核验结果。

## 已知局限（写报告时必须保留）

- 演示时客户端与服务端跑在同一进程里，靠「服务端上下文不含私钥」来体现边界；真实部署应把 `CKKSServer` 放到独立服务器，私钥留在闸机/受控密钥组件中。
- CKKS 只保护「模板存储 + 比对计算」阶段的机密性；传输通道仍需 TLS，访问控制、审计与删除策略由方案 A/B 及系统层负责。
- 计算密钥（公开上下文）约 33.7 MB、模板密文约 331 KB、单次比对约 10–15 ms，相比明文基线（毫秒以下、4 KB）代价明显，适合闸机这种低频、可容忍几十毫秒的场景。
- 密态计算不改变人脸模型本身的偏差与误识风险；活体检测、防照片攻击不在方案 C 范围内。