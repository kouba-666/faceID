"""EXP5 T1 演示台（Streamlit）。

启动：
    streamlit run app.py
或：
    python -m faceid.cli serve
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from faceid.baseline import BaselineMatcher
from faceid.config import (
    DEMO_SEED,
    DEFAULT_THRESHOLD,
    EMBEDDING_DIM,
    PROJECT_SUBTITLE,
    PROJECT_TITLE,
    TEMPLATE_DIM,
)
from faceid.demo_data import DemoDataset, Probe, build_demo_dataset
from faceid.evaluation import evaluate_all
from faceid.member_a import CancelableTemplateEngine
from faceid.member_b import GateVerifier
from faceid.member_c import get_matcher

st.set_page_config(
    page_title="EXP5 · T1 人脸门禁合规演示台",
    layout="wide",
    page_icon="🛡️",

)

st.markdown(
    """
    <style>
    .main-title {font-size: 2.05rem; font-weight: 800; letter-spacing: -0.02em;}
    .subtitle {color: #7f8c9a; margin-bottom: 1rem;}
    .stTabs [data-baseweb="tab-list"] {gap: 0.35rem;}
    .stTabs [data-baseweb="tab"] {border-radius: 0.65rem 0.65rem 0 0; padding: 0.55rem 0.9rem;}
    .big-score {font-size: 2.3rem; font-weight: 800;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset() -> DemoDataset:
    return build_demo_dataset(seed=DEMO_SEED)


@st.cache_data
def load_evaluation() -> dict:
    return evaluate_all(seed=DEMO_SEED, threshold=DEFAULT_THRESHOLD)


@st.cache_resource
def load_matcher():
    return get_matcher()


ds = load_dataset()

st.markdown(f'<div class="main-title">🛡️ {PROJECT_TITLE} · 隐私门禁演示台</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="subtitle">{PROJECT_SUBTITLE} ｜ 当前为合成演示数据（仅用于验证框架，不是正式实验结果）</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("实验设置")
    st.metric("公共阈值", f"{DEFAULT_THRESHOLD:.2f}")
    st.metric("原始特征维度", str(EMBEDDING_DIM))
    st.metric("可撤销模板维度", str(TEMPLATE_DIM))
    st.caption(f"已注册身份：{len(ds.identity_ids)} ｜ 真人探测样本：{len(ds.probes)} ｜ 冒名样本：{len(ds.intruder_probes)}")
    st.divider()
    st.markdown("**操作顺序建议**")
    st.markdown("1. 总览：看一个基线入口\n2. A：销毁密钥 → 验证旧模板拒绝\n3. B：拒绝刷脸 → 仍可通行\n4. C：服务端密态比对\n5. 统一比较：读取四方案指标")

tabs = st.tabs(
    [
        "① 总览与基线",
        "② A 可撤销模板",
        "③ B 1:1 核验与替代通道",
        "④ C 密态比对",
        "⑤ 统一比较",
        "⑥ 协作分工与报告",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1 总览与基线
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("原方案：中央人脸库 + 1:N 闭集识别")
    st.info("原方案把原始人脸特征直接保存在中央数据库中，并在全体已注册用户中搜索“你是谁”。")

    baseline = BaselineMatcher(threshold=DEFAULT_THRESHOLD)
    for uid, emb in ds.gallery.items():
        baseline.enroll(uid, emb)

    uid0 = st.selectbox("选择演示身份", ds.identity_ids, key="baseline_uid")
    probes0 = {p.sample_id: p for p in ds.probes if p.user_id == uid0}
    probe0_id = st.selectbox(
        "选择探测样本",
        tuple(probes0),
        format_func=lambda sid: f"{sid} ｜ 条件：{probes0[sid].condition}",
        key="baseline_probe",
    )
    probe0 = probes0[probe0_id]

    res0 = baseline.identify(probe0.embedding)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("原方案 1:N 识别结果", res0.predicted_user_id)
    c2.metric("Top-1 相似度", f"{res0.top_score:.3f}")
    c3.metric("是否放行", "是" if res0.accepted else "否")
    c4.metric("泄露影响范围", f"{len(ds.identity_ids)} 人（原型）")

    ranking_df = pd.DataFrame(
        [{"候选身份": uid, "相似度": round(score, 4)} for uid, score in res0.ranking]
    )
    st.bar_chart(ranking_df.set_index("候选身份"))

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**原方案的数据流**")
        st.code("采集原图 → 提取特征 → 中央明文模板库 → 1:N 检索 → 开门", language="text")
    with col_b:
        st.markdown("**这一阶段要解决的问题**")
        st.markdown("- 服务器能直接看到/比对所有明文特征模板\n- 一旦拖库，泄露影响全校已注册用户\n- 身份检索本身是否超过门禁最小必要？\n- 拒绝刷脸的人是否仍有同等便利通道？")

# ---------------------------------------------------------------------------
# Tab 2 A 可撤销模板
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("方案 A｜可撤销人脸模板 + 密钥销毁")
    st.caption("针对风险：长期保存明文模板、毕业后难以证明彻底删除（PIPL 第 47、51 条）。")

    if "a_engine" not in st.session_state:
        engine = CancelableTemplateEngine(threshold=DEFAULT_THRESHOLD)
        for uid, emb in ds.gallery.items():
            engine.enroll(uid, emb)
        st.session_state["a_engine"] = engine
    engine: CancelableTemplateEngine = st.session_state["a_engine"]

    uid_a = st.selectbox("选择要操作的学生", ds.identity_ids, key="a_uid")
    probes_a = {p.sample_id: p for p in ds.probes if p.user_id == uid_a}
    probe_a_id = st.selectbox(
        "选择现场采集样本",
        tuple(probes_a),
        format_func=lambda sid: f"{sid} ｜ 条件：{probes_a[sid].condition}",
        key="a_probe",
    )
    probe_a = probes_a[probe_a_id]

    cbtn1, cbtn2 = st.columns(2)
    with cbtn1:
        if st.button(
            "🎓 毕业 / 撤回同意：销毁该学生密钥",
            disabled=uid_a not in engine.templates,
            use_container_width=True,
        ):
            if engine.revoke(uid_a):
                st.success(f"已撤销 {uid_a}：旧模板留在归档中，但密钥已销毁。")
    with cbtn2:
        if st.button(
            "🔁 重新采集并签发新模板",
            disabled=uid_a in engine.templates,
            use_container_width=True,
        ):
            engine.reissue(uid_a, ds.gallery[uid_a])
            st.info(f"已为 {uid_a} 生成新密钥版本并重新注册。")

    outcome_a = engine.verify(uid_a, probe_a.embedding)
    active = uid_a in engine.templates
    key_version = engine.vault.current_version(uid_a)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("活动模板", "存在" if active else "已撤销")
    m2.metric("密钥状态", f"v{key_version}" if key_version else "已销毁")
    m3.metric(
        "当前相似度",
        "—" if outcome_a.score is None else f"{outcome_a.score:.3f}",
    )
    m4.metric(
        "核验结果",
        "放行" if outcome_a.accepted else {"revoked": "拒绝（已撤销）", "key_destroyed": "拒绝（无密钥）"}.get(outcome_a.status, "拒绝"),
    )

    if outcome_a.accepted:
        st.success("核验通过：使用当前密钥投影后，与模板相似度达到阈值。")
    elif outcome_a.status == "revoked":
        st.error(
            f"拒绝：归档备份中仍有 {engine.archived_template_count(uid_a)} 份旧模板，"
            "但密钥已销毁，系统无法重建投影，旧模板已不可用。"
        )
    else:
        st.warning(f"未通过，原因：{outcome_a.status}")

    with st.expander("查看模板长什么样（前 8 维）"):
        if active:
            rec = engine.templates[uid_a]
            st.write("原始特征（仅用于对照，不会存入本项目的新方案）：", [round(float(x), 4) for x in ds.gallery[uid_a][:8]])
            st.write("可撤销模板（数据库实际保存）：", [round(float(x), 4) for x in rec.vector[:8]])
            st.code(f"原始维度={ds.gallery[uid_a].size} → 模板维度={rec.vector.size} ｜ key_version=v{rec.key_version}")
        else:
            st.write("当前无活动模板。点击上方“重新采集并签发新模板”恢复。")

    # ---- 成员 A 新增：数据证据（对应任务书实操展示第 5 步）----
    from faceid.similarity import cosine_similarity as _cos_sim

    with st.expander("📊 数据证据：模板字节 / 跨密钥不可关联 / 准确率代价", expanded=False):
        st.caption("以下数字来自当前演示数据，用于支撑报告中的方案比较。")

        e1, e2, e3 = st.columns(3)
        raw_bytes = int(ds.gallery[uid_a].nbytes)
        tpl_bytes = (
            int(engine.templates[uid_a].vector.nbytes) if active else raw_bytes // 2
        )
        e1.metric("明文模板字节", f"{raw_bytes} B")
        e2.metric("可撤销模板字节", f"{tpl_bytes} B" if active else "—（已撤销）")
        e3.metric("密钥字节", "32 B" if key_version else "0 B（已销毁）")

        st.markdown("**跨密钥不可关联性**（同一原始特征用两把独立密钥投影）")
        _key_a, _key_b = bytes([7]) * 32, bytes([19]) * 32
        _ta = engine.transform(ds.gallery[uid_a], "link-test", _key_a, 1)
        _tb = engine.transform(ds.gallery[uid_a], "link-test", _key_b, 1)
        _cross = abs(_cos_sim(_ta, _tb))
        _same = abs(
            _cos_sim(
                engine.transform(ds.gallery[uid_a], "link-test", _key_a, 1),
                engine.transform(probe_a.embedding, "link-test", _key_a, 1),
            )
        )
        c1, c2 = st.columns(2)
        c1.metric("跨密钥相似度（应接近 0）", f"{_cross:.4f}")
        c2.metric("同密钥相似度（应较高）", f"{_same:.4f}")
        st.caption(
            "跨密钥接近 0 说明旧模板与新模板无法关联；同密钥仍高说明模板保持可比对能力。"
        )

        st.markdown("**密钥销毁前后的核验结果**")
        _archived_n = engine.archived_template_count(uid_a)
        rows = [
            {
                "阶段": "当前状态",
                "活动模板": "存在" if active else "已撤销",
                "密钥版本": f"v{key_version}" if key_version else "已销毁",
                "归档旧模板数": _archived_n,
                "核验结果": "放行" if outcome_a.accepted else "拒绝",
                "相似度": "—" if outcome_a.score is None else f"{outcome_a.score:.3f}",
            }
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption(
            f"归档中仍有 {_archived_n} 份旧模板向量，但密钥销毁后系统无法重建投影，"
            "旧模板永久失去比对能力——这正是方案 A 回应 PIPL 第 47 条删除权的机制。"
        )

        st.markdown("**准确率代价**")
        st.caption(
            "方案 A 把 512 维压到 256 维随机投影，会损失一部分信息，"
            "因此 FAR/FRR 通常略差于明文基线。可在「⑤ 统一比较」页签查看同口径对比。"
        )

        st.info(
            "⚠️ 局限声明：随机投影为教学级实现，不是生产级生物特征加密标准；"
            "威胁模型不含模板被大规模窃取后的重建攻击。"
        )

# ---------------------------------------------------------------------------
# Tab 3 B 1:1 核验与替代通道
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader("方案 B｜从 1:N 识别改为声明式 1:1 核验")
    st.caption("针对风险：全库身份检索超出最小必要、拒绝刷脸者没有同等替代通道（PIPL 第 6、14、24 条）。")

    uid_b = st.selectbox("学生先声明/刷卡声明身份", ds.identity_ids, key="b_uid")
    probes_b = {p.sample_id: p for p in ds.probes if p.user_id == uid_b}
    probe_b_id = st.selectbox(
        "现场采集样本",
        tuple(probes_b),
        format_func=lambda sid: f"{sid} ｜ 条件：{probes_b[sid].condition}",
        key="b_probe",
    )
    probe_b = probes_b[probe_b_id]
    allow_face = st.toggle("允许使用刷脸核验", value=True, key="b_allow_face")

    verifier = GateVerifier(ds.gallery, threshold=DEFAULT_THRESHOLD)
    outcome_b = verifier.attempt(uid_b, probe_b.embedding, allow_face=allow_face)

    baseline_b = BaselineMatcher(threshold=DEFAULT_THRESHOLD)
    for uid, emb in ds.gallery.items():
        baseline_b.enroll(uid, emb)
    old_b = baseline_b.identify(probe_b.embedding)

    left, right = st.columns(2)
    with left:
        st.markdown("**原方案：1:N 识别**")
        st.metric("系统推断身份", old_b.predicted_user_id)
        st.metric("最高相似度", f"{old_b.top_score:.3f}")
        st.write("问题：系统要搜索整个模板库才能判断“你是谁”。")
    with right:
        st.markdown("**方案 B：1:1 核验**")
        st.metric("声明身份", uid_b)
        st.metric("1:1 相似度", "—" if outcome_b.score is None else f"{outcome_b.score:.3f}")
        st.metric("通行路径", outcome_b.route)

    if outcome_b.granted:
        st.success(f"放行：{outcome_b.reason}")
    elif outcome_b.route == "card_or_manual":
        st.success(f"放行：{outcome_b.reason}")
    elif outcome_b.route == "manual_review":
        st.warning(outcome_b.reason)
    else:
        st.error(outcome_b.reason)

    if st.button("测试：我拒绝刷脸，改用刷卡 / 人工通道", key="b_refuse_face"):
        alt = verifier.alternative_access(uid_b)
        st.success(f"替代通道结果：granted={alt.granted} ｜ route={alt.route} ｜ {alt.reason}")

    st.divider()
    st.markdown("**方案 B 的关键验收点**")
    st.markdown("- 原方案需要“找是谁”；方案 B 只验证“你是不是声明的持卡人”\n- 模板库泄露影响面由“全校检索关联”缩小为“单个声明身份的比对”\n- 拒绝刷脸时自动走刷卡/人工，通行权利不被降低\n- 单独方案 B 仍保存明文模板，正式展示建议与方案 A、C 组合")

# ---------------------------------------------------------------------------
# Tab 4 C 密态比对
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("方案 C｜CKKS 密态相似度：服务器只看见乱码也能比对")
    matcher = load_matcher()
    if matcher.is_secure:
        st.success(f"当前后端：{matcher.name}（真实 CKKS 密态计算）")
    else:
        st.warning(
            f"当前后端：{matcher.name}。{getattr(matcher, 'reason', 'TenSEAL 不可用')}。"
            " 当前仅演示交互流程；安装 TenSEAL 后才能把隐私结果写入正式报告。"
        )

    uid_c = st.selectbox("选择模板所属身份", ds.identity_ids, key="c_uid")
    probes_c = {p.sample_id: p for p in ds.probes if p.user_id == uid_c}
    probe_c_id = st.selectbox(
        "选择现场特征样本",
        tuple(probes_c),
        format_func=lambda sid: f"{sid} ｜ 条件：{probes_c[sid].condition}",
        key="c_probe",
    )
    probe_c = probes_c[probe_c_id]

    if st.button(
        "🔐 在密态上计算相似度" if matcher.is_secure else "▶️ 用模拟器计算明文相似度",
        type="primary",
        key="c_run",
    ):
        artifact = matcher.compare(ds.gallery[uid_c], probe_c.embedding)
        st.session_state["c_artifact"] = artifact
        st.session_state["c_pair"] = f"{uid_c} ↔ {probe_c.sample_id}"

    artifact = st.session_state.get("c_artifact")
    if artifact is not None:
        st.caption(f"本次比对：{st.session_state.get('c_pair')}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("解密后的相似度", f"{artifact.score:.4f}")
        if artifact.is_secure:
            k2.metric("服务端密文内积耗时", f"{artifact.server_ms:.4f} ms")
            k3.metric("端到端耗时", f"{artifact.total_ms:.4f} ms")
            k4.metric("密文载荷", f"{artifact.artifact_bytes} B")
        else:
            # 模拟器下没有密态内积，也没有密文；沿用密态标签会误导现场观众
            k2.metric("本地明文比对耗时", f"{artifact.server_ms:.4f} ms")
            k3.metric("密文载荷", "—（未加密）")
            k4.metric("后端", "模拟器")

        if artifact.is_secure:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("查询密文载荷", f"{artifact.query_ciphertext_bytes} B")
            e2.metric("分数密文载荷", f"{artifact.score_ciphertext_bytes} B")
            e3.metric("终端加密耗时", f"{artifact.encrypt_ms:.4f} ms")
            e4.metric("终端解密耗时", f"{artifact.decrypt_ms:.4f} ms")
            if artifact.server_has_secret_key is False and artifact.server_can_decrypt is False:
                st.success(
                    "加密/解密边界核验通过：计算服务端上下文不含私钥，尝试解密分数密文失败，"
                    "只返回密文分数；明文相似度只在终端侧解出。"
                )
            elif artifact.server_can_decrypt:
                st.error("边界核验失败：服务端成功解密，说明上下文含私钥，密态保护不成立。")

        if artifact.is_secure:
            st.markdown("**服务器视角：它看到的只是密文预览**")
            preview = " ".join(f"{b:02x}" for b in artifact.preview_bytes)
            st.code(preview or "无", language="text")
            st.success(artifact.note)
        else:
            # 模拟器的 preview 是随机外观字节而非密文，绝不能放在「服务器视角」标题下展示，
            # 否则现场会被当成密文证据。改为明确说明当前没有任何密文产生。
            st.error(artifact.note)
            st.warning(
                "当前后端为模拟器，**没有产生任何密文**，因此不展示「服务器视角」预览——"
                "模拟器的预览字节只是随机外观，不具备任何加密含义。"
                "安装 TenSEAL 后重新运行，才能看到真实的密文预览与边界核验结果。"
            )
        st.caption(
            "威胁模型：闸机/终端（CKKSClient）持有含私钥的上下文，负责加密与最终解密；"
            "计算服务端（CKKSServer）只加载去私钥的公开上下文 + 密文模板，只能对密文做内积。"
            "未覆盖：终端自身被攻破、传输层需另配 TLS、活体检测与人脸模型偏差不在方案 C 范围内。"
        )

# ---------------------------------------------------------------------------
# Tab 5 统一比较
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("四个方案统一比较（同一合成测试集、同一阈值）")
    result = load_evaluation()
    st.warning(result["metadata"]["warning"])

    rows = []
    for key in ("baseline", "scheme_a", "scheme_b", "scheme_c"):
        item = result["schemes"].get(key)
        if not item:
            continue
        te = item["task_effect"]
        fair = item["fairness"]
        cost = item["cost"]
        rows.append(
            {
                "方案": item["label"],
                "任务成功率(%)": round(te["task_success_rate"] * 100, 2),
                "FAR(%)": round(te["far"] * 100, 2),
                "FRR(%)": round(te["frr"] * 100, 2),
                "公平性FRR差(百分点)": round(fair["frr_gap"] * 100, 2),
                "平均耗时(ms)": round(cost["avg_latency_ms"], 4),
                "单模板字节(B)": cost["template_bytes"],
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True)

    st.markdown("**指标对比图**")
    chart_df = df.set_index("方案")[["FAR(%)", "FRR(%)", "公平性FRR差(百分点)"]]
    st.bar_chart(chart_df)

    st.markdown("**隐私与合规属性对照**")
    for key in ("baseline", "scheme_a", "scheme_b", "scheme_c"):
        item = result["schemes"].get(key)
        if not item:
            continue
        with st.expander(item["label"]):
            st.json({"privacy": item["privacy"], "cost": item["cost"]}, expanded=True)

    st.caption("提示：真实实验接入 LFW/CelebA 与 MobileFaceNet/ArcFace 后，只需替换演示数据集，指标口径保持不变。")

# ---------------------------------------------------------------------------
# Tab 6 协作分工与报告
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("协作分工与报告映射")
    roles_path = Path("docs/ROLES_AND_TASKS.md")
    if roles_path.exists():
        st.markdown(roles_path.read_text(encoding="utf-8"))
    else:
        st.info("读取 docs/ROLES_AND_TASKS.md 查看分工。")
    report_path = Path("docs/REPORT_MAPPING.md")
    if report_path.exists():
        st.divider()
        st.markdown(report_path.read_text(encoding="utf-8"))


