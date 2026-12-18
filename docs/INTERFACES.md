# 公共接口与统一评测约定

## 1. 冻结参数（正式实验前由全组确认）

| 参数 | 当前默认 | 说明 |
|---|---:|---|
| `EMBEDDING_DIM` | 512 | 人脸特征向量维度，L2 归一化 |
| `TEMPLATE_DIM` | 256 | 方案 A 随机投影后的模板维度 |
| `DEFAULT_THRESHOLD` | 0.68 | 统一余弦相似度阈值；阈值只能在验证集上选择 |
| `DEMO_SEED` | 20261215 | 合成演示随机种子，保证可复现 |

所有文件从 `faceid.config` 读取，不在各自模块里私自改阈值。

## 2. 公共数据对象

`faceid.demo_data.DemoDataset`：

```python
identity_ids: tuple[str, ...]                     # 已注册的学生编号
gallery: dict[str, np.ndarray]                    # 每人一个注册样本
probes: tuple[Probe, ...]                         # 已注册者探测样本（真人）
intruder_probes: tuple[Probe, ...]                # 未注册冒名者探测样本
```

每个 `Probe` 包含：`user_id, sample_id, embedding, condition, is_intruder`。

正式替换公开数据时保持这个接口，`evaluation.py` 和 `app.py` 无需重写。

## 3. 方案接口

### 原方案
```python
matcher = BaselineMatcher(threshold)
matcher.enroll(user_id, embedding)
result = matcher.identify(query_embedding)   # predicted_user_id, top_score, accepted
```

### 方案 A
```python
engine = CancelableTemplateEngine(threshold=threshold)
engine.enroll(user_id, enrollment_embedding)
engine.verify(user_id, query_embedding)      # score, accepted, status
engine.revoke(user_id)                       # 销毁密钥并归档旧模板
engine.reissue(user_id, new_embedding)       # 生成新密钥/新模板
```

### 方案 B
```python
verifier = GateVerifier(gallery_templates, threshold=threshold)
verifier.verify_1to1(claimed_user_id, query_embedding)
verifier.attempt(claimed_user_id, query_embedding, allow_face=False)
verifier.alternative_access(claimed_user_id)
```

### 方案 C
```python
matcher = get_matcher()                      # TenSEAL 可用则真实 CKKS，否则为非加密模拟器
artifact = matcher.compare(template, query)  # score, server_ms, total_ms, artifact_bytes, is_secure
```

## 4. 统一指标

`faceid/metrics.py`：

- `FAR`：冒名样本被错误放行的比例；越低越好；
- `FRR`：真实样本被错误拒绝的比例；越低越好；
- `task_success_rate`：真人正确放行 + 冒名者正确拒绝的总体比例；
- `fairness.frr_gap`：`low_quality` 与 `normal` 条件 FRR 差的绝对值；
- `avg_latency_ms`：每次操作平均毫秒数；
- `template_bytes`：单个模板占用字节数。

## 5. 输出文件

```json
results/evaluation.json
```

包含 `metadata`（数据来源、阈值、样本数、警告）以及 `schemes`（baseline/scheme_a/scheme_b/scheme_c）的 `task_effect / privacy / fairness / cost`。

## 6. Python 包内接口约束

- 不修改别人的主责文件；需要接口变化时先通知全组；
- 所有 embedding 输入 `similarity.normalize` 后使用；
- 任何依赖网络的模型/数据下载都不得写进自动测试；
- 任何“模拟/演示值”必须在返回结构中显式标记，不得伪装成真实 CKKS 或真实人脸模型结果。

