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
- **综合评测**：读取 `../results/evaluation.json`，不重新评测、不写回文件。缺失时仍可进行实时操作。`js/snapshot.js` 是制作网页时从此文件摘录的离线副本，仅直开 HTML 时使用，不参与在线计算。
- **实验报告**：单独查看 `../faceid/member_{a,b,c}/evidence/demo_results.json` 的历史摘要。LFW 与合成结果不混排；本网站不加载照片、摄像头或真实学生数据。导出内容为当前展示的摘要，不含原始特征或密钥。

## 许可后再执行的检查

在项目根目录、使用原有解释器：`python -B -m unittest discover -s HTML/tests -v`。使用独立的内存对象和临时本机端口，不向结果目录写文件。实际 CKKS 计算、浏览器布局及交互需另做人工联调。
