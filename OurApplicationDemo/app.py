# app.py 基础框架
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import sys
import subprocess
import tempfile

TONGYI_API_KEY = "sk-6a95be6842c8492ca66afe6b6ebace0a"

# ---------------------- 1. 页面基础配置（标题、图标、布局）----------------------
_ICON_PATH = os.path.join(os.path.dirname(__file__), "assets", "app_icon.png")
_ICON_PATH_FALLBACK = os.path.join(os.path.dirname(__file__), "static", "image", "logo.png")

st.set_page_config(
    page_title="Z时代客群分析平台",  # 页面标题（浏览器标签显示）
    page_icon=_ICON_PATH if os.path.exists(_ICON_PATH) else (_ICON_PATH_FALLBACK if os.path.exists(_ICON_PATH_FALLBACK) else "🌿"),  # 页面图标（浏览器标签显示，可自定义）
    layout="wide"  # 宽屏布局（更适合多图表展示）
)

st.markdown(
    """
    <style>
      .stApp { background: #f7f8fb; }
      section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #eef0f4; }
      section[data-testid="stSidebar"] > div { width: 360px; }
      .stButton > button[kind="primary"] { border-radius: 12px; padding: 0.75rem 1rem; }
      .stButton > button { border-radius: 12px; }
      [data-testid="stMetric"] { background: #ffffff; border: 1px solid #eef0f4; border-radius: 14px; padding: 10px 12px; }
      [data-testid="stMetricLabel"] { color: #6b7280; }
      [data-testid="stMetricValue"] { color: #111827; }

      /* Sidebar navigation (radio) */
      section[data-testid="stSidebar"] [role="radiogroup"] { gap: 10px; }
      section[data-testid="stSidebar"] [role="radiogroup"] label {
        padding: 12px 10px;
        border-radius: 12px;
        border: 1px solid #eef0f4;
        background: #ffffff;
      }
      section[data-testid="stSidebar"] [role="radiogroup"] label div {
        font-size: 18px;
        line-height: 1.35;
        font-weight: 600;
        color: #111827;
      }
      section[data-testid="stSidebar"] input[type="radio"]:checked + div {
        background: #eef6ff;
        border-radius: 12px;
      }

      /* Make sidebar buttons full width */
      section[data-testid="stSidebar"] .stButton > button { width: 100%; }
    </style>
    """,
    unsafe_allow_html=True,
)

# 解决中文显示问题（Matplotlib/Seaborn图表中文乱码）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ---------------------- 2. 加载数据与模型（用缓存优化，仅加载1次）----------------------
@st.cache_data  # Streamlit缓存装饰器：数据加载仅执行1次，后续刷新不重复加载
def load_data(processed_csv_path):
    """加载训练后输出的“处理后数据”（含cluster_label）。

    - 数据必须包含 cluster_label
    """

    if not processed_csv_path or not os.path.exists(processed_csv_path):
        return pd.DataFrame()

    df = pd.read_csv(processed_csv_path)

    # 关键字段校验：没有cluster_label就认为数据不可用
    if "cluster_label" not in df.columns:
        return pd.DataFrame()

    # 4. 数值化：确保模型相关的英文特征为数值类型
    numeric_en_cols = [
        "AGE",
        "N3M_AVG_DIS_ARPU",
        "INNET_DURA",
        "PRI_PACKAGE_FEE",
        "day_flux",
        "night_flux",
        "N3M_AVG_VIDEO_APP_USE_DAYS",
        "N3M_AVG_GAME_APP_USE_DAYS",
        "N3M_AVG_SOCIAL_APP_USE_DAYS",
    ]
    for col in numeric_en_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5. 为前端展示增加中文别名列（不删除英文原列，供模型使用）
    if "USER_ID" in df.columns:
        df["用户ID"] = df["USER_ID"]
    if "AGE" in df.columns:
        df["年龄"] = df["AGE"]
    if "N3M_AVG_DIS_ARPU" in df.columns:
        df["月均消费"] = df["N3M_AVG_DIS_ARPU"]
    if "cluster_label" in df.columns:
        df["客群标签"] = df["cluster_label"]

    # 6. 构造演示用的性别和职业字段（实际比赛中可替换为真实字段）
    if "性别" not in df.columns:
        df["性别"] = np.where(df.index % 2 == 0, "男", "女")
    if "职业" not in df.columns:
        jobs = ["学生", "职场新人", "自由职业者", "其他"]
        df["职业"] = [jobs[i % len(jobs)] for i in range(len(df))]

    # 7. 去除缺少核心画像字段的行（年龄、月均消费）
    if {"年龄", "月均消费"}.issubset(df.columns):
        df = df.dropna(subset=["年龄", "月均消费"]).reset_index(drop=True)

    return df


@st.cache_resource  # 缓存模型（模型加载耗时，避免重复加载）
def load_model():
    """加载本地已经训练好的 LightGBM 模型及其预处理器。

    期望从 model/model1.pkl 中读取 (model, feature_cols, imputer, scaler)。
    """
    base_dir = os.path.dirname(__file__)
    model_path = os.path.join(base_dir, "model", "model1.pkl")

    try:
        model, feature_cols, imputer, scaler = joblib.load(model_path)
    except Exception as e:
        st.error(f"无法加载本地模型 {model_path}：{e}")
        st.stop()

    return model, feature_cols, imputer, scaler


def run_training_on_raw_csv(raw_csv_path):
    base_dir = os.path.dirname(__file__)
    train_script = os.path.join(base_dir, "demo", "model_train1.py")

    cmd = [
        sys.executable,
        train_script,
        "--data_path",
        raw_csv_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def get_default_processed_csv_path():
    base_dir = os.path.dirname(__file__)
    return os.path.join(base_dir, "demo", "output_data", "z_gen_processed_with_cluster.csv")


def _get_query_params():
    try:
        return dict(st.query_params)
    except Exception:
        return st.experimental_get_query_params()


def _set_query_params(**kwargs):
    try:
        st.query_params.update(kwargs)
    except Exception:
        st.experimental_set_query_params(**kwargs)


def _clear_query_params():
    try:
        st.query_params.clear()
    except Exception:
        st.experimental_set_query_params()


if "app_started" not in st.session_state:
    st.session_state.app_started = False
if "processed_csv_path" not in st.session_state:
    st.session_state.processed_csv_path = ""

_qp = _get_query_params()
_started = str(_qp.get("started", "0"))
if isinstance(_started, list):
    _started = _started[0] if _started else "0"

if _started == "1" and not st.session_state.app_started:
    default_processed = get_default_processed_csv_path()
    if os.path.exists(default_processed):
        st.session_state.processed_csv_path = default_processed
        st.session_state.app_started = True

if not st.session_state.app_started:
    st.title("Z时代客群分析平台")

    st.markdown(
        """
        <div style="background:#ffffff;border:1px solid #eef0f4;border-radius:16px;padding:16px 16px;margin:8px 0 14px 0;">
          <div style="font-size:18px;font-weight:800;color:#111827;">比赛作品说明</div>
          <div style="margin-top:6px;color:#374151;line-height:1.6;">
            <div><b>队名</b>：HelloWorld</div>
            <div><b>学校</b>：太原工业学院</div>
            <div style="margin-top:10px;"><b>快速使用</b>：</div>
            <div>1）上传原始数据 CSV（详情见 README.md ）</div>
            <div>2）点击“上传数据以启动应用”，系统将自动训练并生成处理后数据与模型</div>
            <div>3）进入主页面后，可在左侧导航体验：画像分析 / 客群识别 / AI 智能查询（小梧桐）</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 上传原始数据以启动应用")
    st.write("上传原始字段数据，系统将自动训练并生成处理后数据与模型。")
    raw_upload = st.file_uploader("上传原始数据CSV（如 z_gen_raw_data.csv）", type="csv", key="raw_uploader")
    start_btn = st.button("上传数据以启动应用", type="primary", key="start_with_raw")
    if start_btn:
        if raw_upload is None:
            st.error("请先选择要上传的原始CSV文件。")
            st.stop()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
            tmp.write(raw_upload.getvalue())
            tmp_path = tmp.name

        with st.spinner("正在进行数据预处理与建模，请稍候..."):
            code, out, err = run_training_on_raw_csv(tmp_path)
            if code != 0:
                st.error("自动训练失败，请检查原始数据字段是否符合预期。")
                st.code(err or out)
                st.stop()

        processed = get_default_processed_csv_path()
        if not os.path.exists(processed):
            st.error("训练完成但未找到处理后数据文件，请检查训练脚本输出。")
            st.stop()

        st.session_state.processed_csv_path = processed
        # 训练会覆盖同一路径文件，需清理缓存以确保读取最新数据与最新模型
        st.cache_data.clear()
        st.cache_resource.clear()
        st.session_state.app_started = True
        _set_query_params(started="1")
        st.rerun()

    st.divider()
    st.info("提示：启动后可在页面内进行画像分析、客群识别与AI智能查询。")
    st.stop()

# -------- 应用已启动：加载数据与模型 --------
df_all = load_data(st.session_state.processed_csv_path)
if df_all is None or df_all.empty:
    st.error("当前未加载到可用数据（必须包含 cluster_label 列）。")
    st.stop()

model, model_feature_cols, model_imputer, model_scaler = load_model()

if st.sidebar.button("退出并返回启动页", key="exit_to_start"):
    st.session_state.app_started = False
    st.session_state.processed_csv_path = ""
    st.cache_data.clear()
    st.cache_resource.clear()
    _clear_query_params()
    st.rerun()

page = st.sidebar.radio(
    "功能导航",
    ["📊 用户画像分析", "🎯 客群识别", "💬 AI智能查询"],
    index=0,
    key="nav_page",
)

if page == "📊 用户画像分析":
    st.subheader("Z时代用户画像分析（共{}名用户）".format(len(df_all)))
    st.info("提示：当前内容均来自启动应用前上传的数据")

    with st.container(border=True):
        top_l, top_r = st.columns([1, 2])
        with top_l:
            gender = st.selectbox("性别", ["全部"] + list(df_all["性别"].unique()), key="filter_gender")
        with top_r:
            age_series = df_all["年龄"].dropna()
            if len(age_series) > 0:
                age_slider_min = int(np.nanpercentile(age_series, 1))
                age_slider_max = int(np.nanpercentile(age_series, 99))
                age_slider_min = max(age_slider_min, 0)
                age_slider_max = min(age_slider_max, 60)
                if age_slider_max < age_slider_min:
                    age_slider_min, age_slider_max = int(age_series.min()), int(age_series.max())
            else:
                age_slider_min, age_slider_max = 0, 60

            age_min, age_max = st.slider(
                "年龄区间",
                min_value=age_slider_min,
                max_value=age_slider_max,
                value=(18, 25),
                key="filter_age",
            )

    df_filtered = df_all.copy()
    if gender != "全部":
        df_filtered = df_filtered[df_filtered["性别"] == gender]
    df_filtered = df_filtered[(df_filtered["年龄"] >= age_min) & (df_filtered["年龄"] <= age_max)]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("用户数", f"{len(df_filtered)}")
    m2.metric("平均年龄", f"{df_filtered['年龄'].mean():.1f}")
    m3.metric("平均月均消费", f"{df_filtered['月均消费'].mean():.1f}")
    m4.metric("客群类型数", f"{df_filtered['客群标签'].nunique()}")

    # 3. 展示筛选后的数据（可选，让用户看到原始数据）
    with st.expander("查看筛选后的数据", expanded=False):  # 折叠面板，节省空间
        display_cols = [
            "用户ID",
            "年龄",
            "性别",
            "职业",
            "月均消费",
            "客群标签",
        ]
        display_cols = [c for c in display_cols if c in df_filtered.columns]
        st.dataframe(df_filtered[display_cols], use_container_width=True)  # 自适应宽度

    col1, col2 = st.columns(2)

    # 左列：年龄分布直方图（用Seaborn绘制）
    with col1:
        with st.container(border=True):
            st.subheader("年龄分布")
            fig, ax = plt.subplots(figsize=(8, 4.5))
            sns.histplot(df_filtered["年龄"], bins=10, kde=True, ax=ax, color="#1f77b4")
            ax.set_xlabel("年龄")
            ax.set_ylabel("用户数")
            st.pyplot(fig)

    # 右列：职业分布条形图（用Seaborn绘制）
    with col2:
        with st.container(border=True):
            st.subheader("职业分布")
            job_count = df_filtered["职业"].value_counts().head(8)
            fig, ax = plt.subplots(figsize=(8, 4.5))
            sns.barplot(x=job_count.values, y=job_count.index, ax=ax, color="#60a5fa")
            ax.set_xlabel("人数")
            ax.set_ylabel("职业")
            st.pyplot(fig)

    c1, c2 = st.columns([1, 2])
    with c1:
        with st.container(border=True):
            st.subheader("客群分布")
            cluster_count = df_filtered["客群标签"].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(6, 4.8))
            sns.barplot(x=cluster_count.index.astype(int), y=cluster_count.values, ax=ax,
                        palette=["#60a5fa", "#f59e0b", "#22c55e"])
            ax.set_xlabel("客群标签")
            ax.set_ylabel("人数")
            st.pyplot(fig)

    with c2:
        with st.container(border=True):
            st.subheader("不同客群月均消费对比")
            fig, ax = plt.subplots(figsize=(10, 4.8))
            if "客群标签" in df_filtered.columns:
                label_name_map = {
                    0: "运动偏好客群",
                    1: "网游偏好客群",
                    2: "社交偏好客群",
                }

                sns.boxplot(
                    x="客群标签",
                    y="月均消费",
                    data=df_filtered,
                    ax=ax,
                    palette=["#60a5fa", "#f59e0b", "#22c55e"],
                )
                ax.set_xlabel("客群类型")
                xticks = sorted(df_filtered["客群标签"].dropna().unique().tolist())
                xticklabels = [label_name_map.get(int(x), f"客群{x}") for x in xticks]
                ax.set_xticks(range(len(xticks)))
                ax.set_xticklabels(xticklabels)
            else:
                ax.set_xlabel("月均消费")
                ax.set_ylabel("用户数")
            st.pyplot(fig)

elif page == "🎯 客群识别":
    st.subheader("Z时代细分客群识别")
    st.write("基于生成的model1.pki 模型，通过上传样本数据进行批量预测，去预测或识别用户所属客群。")

    st.subheader("批量上传样本数据预测（仅支持上传CSV）")
    uploaded_file = st.file_uploader(
        "上传CSV文件（需至少包含与本地样本相同的数值特征列，如年龄/在网时长/套餐费/ARPU/流量/APP使用天数等）", type="csv")
    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)

        # 仅使用与训练时完全一致的特征列，多余列自动忽略
        X_batch = pd.DataFrame()
        for col in model_feature_cols:
            if col in df_batch.columns:
                X_batch[col] = df_batch[col]
            else:
                X_batch[col] = np.nan

        # 与训练时一致的预处理：先将可能带逗号的字符串数值转成纯数字，再做缺失值填充 + 标准化
        X_batch = X_batch.replace(',', '', regex=True)
        for col in X_batch.columns:
            X_batch[col] = pd.to_numeric(X_batch[col], errors='coerce')

        X_batch_imputed = model_imputer.transform(X_batch)
        X_batch_scaled = model_scaler.transform(X_batch_imputed)

        # 批量预测
        df_batch["客群标签"] = model.predict(X_batch_scaled)

        df_batch["客群名称"] = df_batch["客群标签"].map({
            0: "运动偏好客群",
            1: "网游偏好客群",
            2: "社交偏好客群",
        })

        st.divider()
        st.subheader("本次预测分布")
        pred_cnt = df_batch["客群标签"].value_counts().sort_index()
        fig_pred, ax_pred = plt.subplots(figsize=(6.2, 4.2))
        x_labels = [
            {0: "运动偏好客群", 1: "网游偏好客群", 2: "社交偏好客群"}.get(int(x), f"客群{x}")
            for x in pred_cnt.index.tolist()
        ]
        sns.barplot(
            x=x_labels,
            y=pred_cnt.values,
            ax=ax_pred,
            palette=["#60a5fa", "#f59e0b", "#22c55e"],
        )
        ax_pred.set_xlabel("预测客群")
        ax_pred.set_ylabel("人数")
        ax_pred.tick_params(axis="x", rotation=0)
        st.pyplot(fig_pred)

        st.subheader("关键特征命中/缺失情况")
        present_ratio = (X_batch.notna().mean() * 100.0).round(1)
        miss_ratio = (100.0 - present_ratio).round(1)
        miss_df = pd.DataFrame(
            {
                "特征列": present_ratio.index,
                "命中率%": present_ratio.values,
                "缺失率%": miss_ratio.values,
            }
        ).sort_values(by=["缺失率%", "特征列"], ascending=[False, True])
        st.dataframe(miss_df, use_container_width=True, height=260)

        # 展示结果（核心字段+预测客群）
        display_cols = [col for col in ["用户ID", "AGE", "年龄", "月均消费"] if col in df_batch.columns]
        display_cols += ["客群名称"]
        st.dataframe(df_batch[display_cols], use_container_width=True)

        # 下载结果（可选，提升实用性）
        st.download_button(
            label="下载批量预测结果",
            data=df_batch.to_csv(index=False),
            file_name="z_gen_batch_result.csv",
            mime="text/csv",
        )

elif page == "💬 AI智能查询":
    st.markdown(
        """
        <style>
          .ai-hero { text-align: center; padding: 40px 0 10px 0; }
          .ai-hero h1 { font-size: 34px; margin-bottom: 8px; color: #111827; }
          .ai-hero p { margin: 0; color: #6b7280; font-size: 15px; }
          .ai-card { background: #ffffff; border: 1px solid #eef0f4; border-radius: 16px; padding: 18px 18px 14px 18px; box-shadow: 0 6px 22px rgba(17, 24, 39, 0.06); }
          .ai-hint { color: #6b7280; font-size: 13px; margin-top: 6px; }

          /* Input looks */
          div[data-testid="stTextArea"] label { display: none !important; }
          div[data-testid="stTextArea"] { margin-top: 0 !important; padding-top: 0 !important; }
          div[data-testid="stTextArea"] > div { margin-top: 0 !important; padding-top: 0 !important; }
          div[data-testid="stTextArea"] textarea {
            border-radius: 14px;
            border: 1px solid #e6e8ef;
            background: #fbfcff;
            padding: 14px 14px;
            font-size: 15px;
            line-height: 1.5;
          }

          /* Primary button (send) */
          .stButton > button[kind="primary"] {
            background: #ff4d4f;
            border: 1px solid #ff4d4f;
          }
          .stButton > button[kind="primary"]:hover {
            background: #ff3b3d;
            border: 1px solid #ff3b3d;
          }
        </style>
        <div class="ai-hero">
          <h1>你好，我是小梧桐</h1>
          <p>支持客群人数查询、客群对比、细分维度分析（基于当前已加载数据集）。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "ai_query_prefill" in st.session_state:
        st.session_state["ai_query_input"] = st.session_state.pop("ai_query_prefill")

    # ====================== 第一步：核心配置（可根据你的数据调整）======================
    # 1. 客群标签映射（需与你的df_all中“客群标签”列一致）
    CLUSTER_MAPPING = {
        0: {"name": "运动偏好客群", "color": "#66b3ff"},
        1: {"name": "网游偏好客群", "color": "#ff9999"},
        2: {"name": "社交偏好客群", "color": "#99ff99"},
    }

    # 2. 数据维度配置（映射df_all的列名）
    DIMENSION_MAPPING = {
        "人数": {"col": "用户ID", "agg": "count"},
        "年龄": {"col": "年龄", "agg": "mean"},
        "消费": {"col": "月均消费", "agg": "mean"},
        "职业": {"col": "职业", "agg": "mode"},
        "性别": {"col": "性别", "agg": "value_counts"}
    }
    # 3. 运营建议模板（贴合中国移动业务场景）
    OP_SUGGESTIONS = {
        0: "可推出运动/户外类APP定向流量包、户外场景基站信号优化服务",
        1: "可设计网游专属流量套餐、游戏延迟优化增值服务",
        2: "可推广高清语音通话套餐、社交APP免流服务",
    }


    # ====================== 第二步：基础层 - 增强版规则引擎（必选）======================
    # 1. 解析用户问题（关键词分层匹配）
    def parse_query(query):
        query = query.lower().strip()
        parsed = {
            "cluster_labels": [],  # 提取的客群标签列表
            "dimension": None,  # 提取的分析维度
            "operation": None  # 提取的操作类型（查询/对比/建议）
        }

        # 提取客群标签
        for label, info in CLUSTER_MAPPING.items():
            if info["name"][:2] in query or info["name"].replace("偏好客群", "") in query:
                parsed["cluster_labels"].append(label)

        # 提取分析维度
        for dim_name, dim_info in DIMENSION_MAPPING.items():
            if dim_name in query:
                parsed["dimension"] = dim_name
                break

        # 提取操作类型
        if any(k in query for k in ["多少", "分布", "占比", "有多少"]):
            parsed["operation"] = "查询"
        elif any(k in query for k in ["对比", "谁高", "谁低", "区别"]):
            parsed["operation"] = "对比"
        elif any(k in query for k in ["建议", "运营", "推什么", "设计"]):
            parsed["operation"] = "建议"

        return parsed


    # 2. 生成动态回答（基于解析结果+真实数据）
    def generate_rule_based_answer(parsed, df):
        # 无有效解析结果时的兜底
        if not parsed["cluster_labels"] and not parsed["dimension"]:
            return "💡 建议补充具体分析维度或客群类型，例如：\n- 网游偏好客群有多少人？\n- 运动和网游客群的消费谁高？"

        # 场景1：单客群查询（核心场景）
        if parsed["operation"] == "查询" and len(parsed["cluster_labels"]) == 1:
            cluster_label = parsed["cluster_labels"][0]
            cluster_name = CLUSTER_MAPPING[cluster_label]["name"]
            df_cluster = df[df["客群标签"] == cluster_label]

            # 无维度时默认查询人数
            dim_name = parsed["dimension"] or "人数"
            dim_info = DIMENSION_MAPPING[dim_name]
            dim_col = dim_info["col"]

            # 计算维度统计值
            if dim_info["agg"] == "count":
                stat_value = len(df_cluster)
                stat_ratio = stat_value / len(df) * 100
                answer = f"📊 {cluster_name}共{stat_value}人，占Z时代总用户的{stat_ratio:.1f}%。"
            elif dim_info["agg"] == "mean":
                stat_value = df_cluster[dim_col].mean()
                overall_mean = df[dim_col].mean()
                answer = f"📊 {cluster_name}的{dim_name}均值为{stat_value:.1f}（Z时代整体均值：{overall_mean:.1f}）。"
            elif dim_info["agg"] == "mode":
                stat_value = df_cluster[dim_col].mode().iloc[0] if len(df_cluster[dim_col].mode()) > 0 else "无"
                answer = f"📊 {cluster_name}的主要{dim_name}为：{stat_value}。"
            elif dim_info["agg"] == "value_counts":
                stat_value = df_cluster[dim_col].value_counts(normalize=True).head(1)
                answer = f"📊 {cluster_name}中{stat_value.index[0]}占比{stat_value.values[0] * 100:.1f}%。"

            # 补充业务建议（加分项）
            answer += f"\n💼 运营建议：{OP_SUGGESTIONS[cluster_label]}"
            return answer

        # 场景2：多客群对比
        elif parsed["operation"] == "对比" and len(parsed["cluster_labels"]) >= 2:
            dim_name = parsed["dimension"] or "消费"
            dim_info = DIMENSION_MAPPING[dim_name]
            dim_col = dim_info["col"]

            answer = "📊 客群对比结果：\n"
            stat_dict = {}
            for label in parsed["cluster_labels"][:2]:  # 最多对比2个客群
                cluster_name = CLUSTER_MAPPING[label]["name"]
                stat_value = df[df["客群标签"] == label][dim_col].mean()
                stat_dict[label] = stat_value
                answer += f"- {cluster_name}：{stat_value:.1f}\n"

            # 对比结论
            max_label = max(stat_dict, key=stat_dict.get)
            answer += f"\n💡 结论：{CLUSTER_MAPPING[max_label]['name']}的{dim_name}更高。"
            answer += f"\n💼 运营建议：优先向{CLUSTER_MAPPING[max_label]['name']}推广高价值通信服务。"
            return answer

        # 场景3：运营建议
        elif parsed["operation"] == "建议" and len(parsed["cluster_labels"]) >= 1:
            cluster_label = parsed["cluster_labels"][0]
            cluster_name = CLUSTER_MAPPING[cluster_label]["name"]
            answer = f"📋 {cluster_name}运营建议（基于中国移动业务）：\n1. {OP_SUGGESTIONS[cluster_label]}\n2. 针对该客群年龄特征（{df[df['客群标签'] == cluster_label]['年龄'].mean():.1f}岁），在抖音/小红书投放定向广告；\n3. 推出“客群专属权益包”（如网游礼包、运动会员），提升用户粘性。"
            return answer


    # 3. 生成关联图表（增强可视化）
    def generate_chart(parsed, df):
        if not parsed["cluster_labels"]:
            return None

        cluster_label = parsed["cluster_labels"][0]
        df_cluster = df[df["客群标签"] == cluster_label]
        dim_name = parsed["dimension"] or "人数"
        dim_col = DIMENSION_MAPPING[dim_name]["col"]
        cluster_color = CLUSTER_MAPPING[cluster_label]["color"]

        # 没数据就不画图
        if df_cluster is None or df_cluster.empty:
            return None

        fig, ax = plt.subplots(figsize=(8, 4))
        # 根据维度选择图表类型
        if dim_name == "人数" or dim_col == "用户ID":
            # 人数问题：画各客群人数柱状图（避免空图）
            vc = df["客群标签"].value_counts().sort_index()
            if vc.empty:
                plt.close(fig)
                return None

            label_name_map = {
                0: "运动偏好客群",
                1: "网游偏好客群",
                2: "社交偏好客群",
            }
            x_idx = vc.index.astype(int).tolist()
            x_names = [label_name_map.get(int(i), f"客群{i}") for i in x_idx]
            colors = [
                (cluster_color if int(i) == int(cluster_label) else "#cbd5e1")
                for i in x_idx
            ]

            sns.barplot(x=x_names, y=vc.values, ax=ax, palette=colors)
            ax.set_xlabel("客群")
            ax.set_ylabel("人数")
            ax.set_title("各客群人数分布")
            ax.tick_params(axis='x', labelrotation=0)

        elif dim_col == "月均消费":
            s = df_cluster["月均消费"].dropna()
            if s.empty:
                plt.close(fig)
                return None
            sns.histplot(s, bins=12, ax=ax, color=cluster_color)
            ax.set_xlabel("月均消费（元）")
            ax.set_ylabel("人数")
            ax.set_title(f"{CLUSTER_MAPPING[cluster_label]['name']}-消费分布")

        elif dim_col == "年龄":
            s = df_cluster["年龄"].dropna()
            if s.empty:
                plt.close(fig)
                return None
            sns.histplot(s, bins=10, kde=True, ax=ax, color=cluster_color)
            ax.set_xlabel("年龄")
            ax.set_ylabel("人数")
            ax.set_title(f"{CLUSTER_MAPPING[cluster_label]['name']}-年龄分布")

        elif dim_col == "职业":
            s = df_cluster["职业"].dropna()
            if s.empty:
                plt.close(fig)
                return None
            top = s.astype(str).value_counts().head(10)
            sns.barplot(x=top.values, y=top.index, ax=ax, color=cluster_color)
            ax.set_xlabel("人数")
            ax.set_ylabel("职业")
            ax.set_title(f"{CLUSTER_MAPPING[cluster_label]['name']}-职业分布")

        elif dim_col == "性别":
            s = df_cluster["性别"].dropna()
            if s.empty:
                plt.close(fig)
                return None
            sns.countplot(x=s, ax=ax, color=cluster_color)
            ax.set_xlabel("性别")
            ax.set_ylabel("人数")
            ax.set_title(f"{CLUSTER_MAPPING[cluster_label]['name']}-性别分布")

        else:
            plt.close(fig)
            return None

        if not ax.has_data():
            plt.close(fig)
            return None

        return fig


    # ====================== 第三步：扩展层 - 开源模型/公开API（可选）======================
    # 开关：是否启用扩展层（根据技术储备选择True/False）
    # 你已经在 .streamlit/secrets.toml 中配置了 tongyi_api_key，这里直接开启
    ENABLE_EXTENSION = True


    # 1. 开源模型本地部署（以Qwen-1.8B为例）
    def load_open_source_model():
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4"
            )
            tokenizer = AutoTokenizer.from_pretrained("qwen/Qwen-1_8B-Chat")
            model = AutoModelForCausalLM.from_pretrained(
                "qwen/Qwen-1_8B-Chat", quantization_config=bnb_config, device_map="auto"
            )
            return tokenizer, model
        except Exception as e:
            st.warning(f"开源模型加载失败：{str(e)}，自动切换为规则引擎")
            return None, None


    # 2. 公开API调用（以通义千问为例）
    def call_public_api(query, df):
        try:
            import requests
            # 从环境变量读取阿里云百炼的API Key（仅需这一个密钥）
            api_key = (
                os.getenv("DASHSCOPE_API_KEY")
                or os.getenv("TONGYI_API_KEY")
                or TONGYI_API_KEY
            )
            if not api_key:
                return "未配置阿里云百炼API Key，自动切换为规则引擎"

            # 1. 阿里云百炼的API地址（以“通义千问Qwen-2-7B-Chat”为例）
            api_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"

            # 2. 构建请求头（仅需携带API Key）
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }

            # 3. 构建提示词（绑定当前数据集统计摘要，让回答更“像根据数据在说话”）
            def _safe_pct(n, d):
                if d is None or d == 0:
                    return 0.0
                return float(n) / float(d) * 100.0

            def _top_k_str(series, k=3):
                try:
                    vc = series.dropna().astype(str).value_counts().head(k)
                    if vc.empty:
                        return "无"
                    parts = [f"{idx}({int(cnt)})" for idx, cnt in vc.items()]
                    return "、".join(parts)
                except Exception:
                    return "无"

            name_map = {
                0: "运动偏好客群",
                1: "网游偏好客群",
                2: "社交偏好客群",
            }

            total_n = len(df)
            if "客群标签" in df.columns:
                labels = [c for c in df["客群标签"].dropna().unique().tolist()]
            else:
                labels = []
            labels = sorted([int(x) for x in labels])[:6]

            cluster_desc_lines = []
            for cid_int in labels:
                cname = name_map.get(cid_int, f"客群{cid_int}")
                df_c = df[df.get("客群标签") == cid_int] if "客群标签" in df.columns else df.iloc[0:0]
                cnt = len(df_c)
                ratio = _safe_pct(cnt, total_n)

                age_mean = float(df_c["年龄"].mean()) if ("年龄" in df_c.columns and cnt > 0) else float("nan")
                fee_mean = float(df_c["月均消费"].mean()) if ("月均消费" in df_c.columns and cnt > 0) else float("nan")

                gender_line = "无"
                if "性别" in df_c.columns and cnt > 0:
                    male = int((df_c["性别"] == "男").sum())
                    female = int((df_c["性别"] == "女").sum())
                    gender_line = f"男{_safe_pct(male, cnt):.1f}% / 女{_safe_pct(female, cnt):.1f}%"

                top_job = _top_k_str(df_c["职业"], k=3) if "职业" in df_c.columns else "无"

                age_str = f"{age_mean:.1f}岁" if np.isfinite(age_mean) else "无"
                fee_str = f"{fee_mean:.0f}元" if np.isfinite(fee_mean) else "无"

                cluster_desc_lines.append(
                    f"- {cname}（标签{cid_int}）：{cnt}人（{ratio:.1f}%），均龄{age_str}，均消费{fee_str}，性别{gender_line}，Top职业：{top_job}。"
                )

            cluster_desc = "\n".join(cluster_desc_lines) if cluster_desc_lines else "- 当前数据中未发现客群标签统计。"

            overall_gender = "无"
            if "性别" in df.columns and total_n > 0:
                male = int((df["性别"] == "男").sum())
                female = int((df["性别"] == "女").sum())
                overall_gender = f"男{_safe_pct(male, total_n):.1f}% / 女{_safe_pct(female, total_n):.1f}%"

            core_data = f"""
你叫“小梧桐”，是中国移动的Z时代客群分析专家与产品运营顾问。
你要像真人同事一样交流：语气自然、友好、干练，不要机械模板句。

数据约束（非常重要）：
1）你只能使用“当前数据集统计摘要”中的信息作答；
2）不允许编造任何额外数据或未经摘要支持的结论；
3）如果摘要里缺少回答所需信息，请直接说“当前数据未提供该统计”，并建议用户换一种问法。

【当前数据集统计摘要】
- 总用户数：{total_n}
- 整体性别：{overall_gender}
{cluster_desc}

【输出格式（更像人说话）】
1）先用1-2句话给出直观结论（可以用“我先给你一句话总结：...”）；
2）再给2-5条“数据依据”（必须包含具体数字/占比/均值等）；
3）最后给2-4条可落地的运营/产品建议（结合人群特征）；
4）中文回答，建议150-350字；除非用户明确要求，否则不要列长篇大段定义。
"""

            # 4. 构建请求体（使用通义千问3-Max模型）
            payload = {
                "model": "qwen3-max",
                "input": {
                    "messages": [
                        {"role": "system", "content": core_data},
                        {"role": "user", "content": query},
                    ]
                },
                "parameters": {
                    "temperature": 0.8,
                    "max_tokens": 800,
                },
            }

            # 5. 调用API
            res = requests.post(api_url, headers=headers, json=payload)
            res.raise_for_status()  # 捕获HTTP错误

            data = res.json()

            # 兼容不同的返回格式
            # 1）经典格式：{"output": {"text": "..."}}
            if isinstance(data, dict) and "output" in data:
                output = data["output"]
                if isinstance(output, dict):
                    if "text" in output:
                        return output["text"]
                    # 2）新版可能返回 choices/message 结构
                    if "choices" in output and output["choices"]:
                        choice = output["choices"][0]
                        # OpenAI 风格：{"choices":[{"message":{"content":"..."}}]}
                        if "message" in choice and isinstance(choice["message"], dict):
                            msg = choice["message"]
                            if isinstance(msg.get("content"), str):
                                return msg["content"]
                        # 兼容 content 为列表的情况
                        if "content" in choice:
                            content = choice["content"]
                            if isinstance(content, str):
                                return content
                            if isinstance(content, list):
                                # 拼接所有文本片段
                                parts = [c.get("text", "") if isinstance(c, dict) else str(c) for c in content]
                                return "".join(parts)

            # 如果到这里还没返回，说明格式与预期不符，回传原始JSON方便定位
            return f"通义API返回格式无法解析：{data}"
        except Exception as e:
            st.warning(f"通义API调用失败：{str(e)}，自动切换为规则引擎")
            return None


    center_l, center_c, center_r = st.columns([1, 3, 1])
    with center_c:
        st.markdown('<div class="ai-card">', unsafe_allow_html=True)

        user_query = st.text_area(
            "向助手提问",
            placeholder="例如：网游偏好客群有多少人？\n例如：运动和网游客群的消费谁高？\n例如：20岁女生属于哪个客群最多？",
            key="ai_query_input",
            height=110,
            label_visibility="collapsed",
        )

        btn_l, btn_r = st.columns([5, 2])
        with btn_r:
            ask_clicked = st.button("发送", type="primary", key="ai_query_btn", use_container_width=True)

        st.markdown(
            '<div class="ai-hint">提示：问题中包含“运动/网游/社交”、以及“人数/年龄/消费/职业/性别”等关键词，回答会更准确。</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")

    quick = [
        "网游偏好客群有多少人？",
        "运动和网游客群的消费谁高？",
        "20岁女生属于哪个客群最多？",
    ]
    ql, qc, qr = st.columns([1, 3, 1])
    with qc:
        st.caption("示例问题（点击即可自动填充）：")
        b1, b2, b3 = st.columns(3)
        if b1.button(quick[0], use_container_width=True, key="ai_quick_1"):
            st.session_state["ai_query_prefill"] = quick[0]
            st.rerun()
        if b2.button(quick[1], use_container_width=True, key="ai_quick_2"):
            st.session_state["ai_query_prefill"] = quick[1]
            st.rerun()
        if b3.button(quick[2], use_container_width=True, key="ai_quick_3"):
            st.session_state["ai_query_prefill"] = quick[2]
            st.rerun()

    if ask_clicked:
        if not user_query or not str(user_query).strip():
            st.warning("⚠️ 请输入查询问题！")
        else:
            with st.spinner("AI正在分析..."):
                parsed_result = parse_query(user_query)

                final_answer = None
                if ENABLE_EXTENSION:
                    final_answer = call_public_api(user_query, df_all)

                if not final_answer:
                    final_answer = generate_rule_based_answer(parsed_result, df_all)

                st.chat_message("assistant", avatar="🤖").write(final_answer)

                chart_fig = generate_chart(parsed_result, df_all)
                if chart_fig:
                    st.subheader("📈 数据支撑图表")
                    st.pyplot(chart_fig)
