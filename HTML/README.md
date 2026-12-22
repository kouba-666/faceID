# FaceID · 校园人脸识别门禁系统

## 使用

1. 在本目录双击 **启动网站.bat**；也可以直接在 PyCharm 中用项目解释器运行 `HTML/server.py`。无需另开 Streamlit。
2. 默认打开 `http://127.0.0.1:8765/`；若默认端口被占用，使用窗口中显示的新地址。使用期间保留终端，按 `Ctrl+C` 停止。
3. 直接打开 `index.html` 只能查看随网页保存的合成评测快照。实时操作需要上一步的本地服务。
4. 真实照片识别与活体检测需要合并 ArcFace 权重并安装 `HTML/requirements-photo.txt` 中的依赖；未准备模型时仍可使用原有合成演示页面。

脚本优先使用 `FACEID_PYTHON` 指定的解释器，然后尝试项目 `.venv`、本机 PyCharm 配置的 `D:\anaconda3\envs\faceid311\python.exe` 和 PATH 中的 Python。可从项目根目录执行 `python -B HTML/server.py --no-browser --port 8765`。启动不安装包、不下载权重；依赖沿用项目环境。仅为单机教学设计，请勿映射到公网。

## 真实照片识别与活体检测

- 模型：`models/w600k_r50.onnx`（由已有 `part00…08` 分片合并，原分片保留）。
- 依赖：`opencv-python-headless`、`faceliveness`（详见 `HTML/requirements-photo.txt`）；`faceliveness` 内置人脸检测、478 关键点、随机动作活体与被动反欺骗模型。
- 入口：左侧导航“真实照片识别”或 `#photo`。支持上传 JPG/PNG/WebP（≤8MB）与摄像头实时动作活体（眨眼、左右转头、张嘴中随机抽取 3 项）。
- 存储：照片与摄像头帧只在内存中处理；注册时仅把昵称、样本次数与 512 维 ArcFace 特征保存到被忽略的 `HTML/.local/real_profiles.json`，网页可删除。
- 边界：单图模式只有被动反欺骗评分，不能证明活体；摄像头模式为随机动作 + 被动分数，仍是课程演示级，不防高精度重放/深度伪造，不应用于真实门禁安全决策。
- 组件：`HTML/photo_service.py`、`HTML/js/photo.js`；API 为 `/api/photo/status`、`/api/photo/identify`、`/api/photo/enroll`、`/api/photo/delete`、`/api/photo/liveness/start`、`/api/photo/liveness/frames`。

## 当前状态

网站前后端、真实照片识别与活体模块、样式、原创人脸网格动画、离线评测快照和启动脚本均已在 `HTML/` 中完成。真实引擎已通过 `opencv-python-headless 4.13.0.92`、`faceliveness 0.1.0` 与合并后的 `models/w600k_r50.onnx` 接入；`HTML/tests` 共 17 项自动化测试通过（包含公开 LFW 照片的注册、追加、本人匹配、陌生人拒绝、删除、活体会话未通过时阻断与 HTTP 上传），并通过 Edge 无头浏览器完成上传注册/识别/删除与虚拟摄像头活体循环联调。合成演示接口与原有 `faceid/` 算法未改动。
## 实施计划与边界

设计与实现记录见 `docs/superpowers/specs/2026-12-21-faceid-web-visualization-design.md` 与 `docs/superpowers/plans/2026-12-21-faceid-web-visualization.md`。所有网页代码限定在 `HTML/`；原有 `faceid/` 算法和合成评测结果未改动。真实照片扩展的依赖、API、测试与安全边界见上节。

1. `tests/test_web.py` 定义接口契约；`dashboard.py` 将原有 `faceid` 适配为 `Dashboard.get(path, params)`、`Dashboard.post(path, body)`。只传演示编号、分数和决策。验证陌生身份及不匹配的样本被拒绝、撤销后无分数、重签版本递增、灰区不能自动通行或重复复核。
2. `server.py` 实现仅本机 HTTP 服务和静态资源白名单；`启动网站.bat` 选择解释器。验证错误请求、端口冲突、缺少快照、未安装 TenSEAL，以及启动目录与项目目录不同时的行为。
3. `index.html`、`css/style.css`、`js/` 与 `assets/` 实现导航、身份/样本选择、图表、报告及离线说明。检查键盘、窄屏、断开服务、刷新保留模板状态、故障重试、导出及打印。未授权前不运行测试、不启动服务。

## 演示顺序

- **人脸识别**：切换已注册身份、低质量样本、未注册样本，比较 1:N 排名和是否放行。余弦相似度不是概率。
- **可撤销模板**：记录当前结果 → 撤销 → 检查拒绝原因 → 重新签发。重新签发沿用合成注册向量，仅模拟新采集；使用新密钥。撤销仅影响本进程的方案 A，其他方案保持独立。
- **身份核验**：试用本人/冒名/灰区样本，或走刷卡、人工通道。灰区样本来自方案 B 的专用构造函数，不计入统一评测。复核操作和最近决策只在内存保留。重启服务重置所有临时操作；同一服务的浏览器标签页共享状态。
- **密态比对**：首次点击才初始化原项目匹配器。仅实际使用 TenSEAL 时展示密文信息，模拟器只表明是明文计算。历史报告中的加密情况不代表当前环境。
- **综合评测**：优先读取 `../results/lfw_evaluation.json`（LFW 公开照片 + ArcFace R50 的真实统一测量），不重新评测、不写回文件；若该文件缺失才回退到合成快照 `../results/evaluation.json`。`js/snapshot.js` 是 LFW 综合评测的离线副本，仅直开 HTML 时使用，不参与在线计算。
- **实验报告**：单独查看 `../faceid/member_{a,b,c}/evidence/demo_results.json` 的历史摘要。LFW 与合成结果不混排；本网站不加载照片、摄像头或真实学生数据。导出内容为当前展示的摘要，不含原始特征或密钥。

## 许可后再执行的检查

在项目根目录、使用原有解释器：`python -B -m unittest discover -s HTML/tests -v`。使用独立的内存对象和临时本机端口，不向结果目录写文件。实际 CKKS 计算、浏览器布局及交互需另做人工联调。


## 方案 A/B/C 接入真实照片识别库

- 方案 A、B、C 的身份下拉框分为两组：`真实照片识别库（已注册 ArcFace 特征）` 与 `合成演示身份`。有真实注册身份时默认优先显示真实库；基线 1:N 页面保持合成演示。
- 真实库身份来自 `HTML/.local/real_profiles.json`（由“真实照片识别”页上传/摄像头注册产生）；只向前端返回昵称、身份 ID、样本数等元数据，不返回照片或向量。
- 真实库身份在本页使用与 LFW 真实评测一致的阈值：A 0.23、B 0.22、C 0.22（详见 `results/lfw_evaluation.json`）。
- 每个真实身份提供：
  - 真实注册特征（模板回放）：来自真实照片库的已注册 ArcFace 特征，用于演示模板生命周期/核验/密态比对；不是独立新照片验证；
  - 其他真实身份（跨身份核验）：来自另一注册身份的真实特征，用于验证 1:1 拒绝其他身份；
  - 灰区样本：按真实阈值构造，仅用于方案 B 转人工复核演示。
- 方案 A 的撤销/重新签发只修改网页进程内状态，不修改 `real_profiles.json`；刷新/重启网站后恢复。方案 B 的审计只保留最小化元数据；方案 C 仍走真实 `TenSEALMatcher`（若环境含 TenSEAL）或明确降级的明文模拟器。
- 访问器更新：`/api/overview` 返回 `real_profiles` / `real_library`；A/B/C 的请求在 `user_id` 中使用 `real:<profile_id>`，样本使用 `real-self:` / `real-cross:` / `gray`。真实库身份删除后，对应网页操作会返回“身份不存在或已被删除”，重新注册后自动刷新网页身份数据。


## 组合方案：B → A → C 联动模式

- 左侧导航新增 `组合方案 · A+B+C`（`#combined`）：同一个身份先由方案 B 做声明式 1:1 核验，再经过方案 A 的 256 维可撤销模板投影，最后交给方案 C 的 TenSEAL-CKKS 密态内积比对；阈值沿用真实 LFW 验证集选出的 A 阈值（真实库 0.23、合成演示 0.68）。
- 联动规则：点击“撤销密钥（联动 B/C）”会销毁方案 A 的密钥；此后组合页对同一身份的**人脸核验直接返回 `identity_revoked` 并阻断**，不能绕过；刷卡/人工替代通道仍可用。重新签发后版本递增，下一次核验自动登记新的模板密文并恢复通过。
- API：`GET /api/combined/status?user_id=...`、`POST /api/combined/verify`、`POST /api/combined/revoke`、`POST /api/combined/reissue`；验证结果同时返回 `c_result`（真实/模拟后端、边界自检、密态耗时与密文大小）和 B 的最小化审计事件。
- 组合页支持真实照片库身份与合成演示身份；撤销/重签只修改网页进程内状态，不修改 `HTML/.local/real_profiles.json`，重启服务后恢复初始状态。

