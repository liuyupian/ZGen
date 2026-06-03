# 基于 KMeans 客群细分与 LightGBM 识别的 Z 时代客群及偏好分析应用平台

本项目为比赛作品/可运行应用：
- **画像分析**：按筛选条件查看用户画像与客群分布
- **客群识别**：上传 CSV 批量预测用户所属客群
- **AI 智能查询（小梧桐）**：基于当前加载数据的统计结果进行对话式分析

---

## 1. 环境准备

- 推荐 Python 版本：**Python 3.9+**（建议 3.9 或 3.10）

安装依赖：

```bash
pip install -r requirements.txt
```

---

## 2. 一键运行

在项目根目录执行：

```bash
streamlit run app.py
```

启动后浏览器会打开应用页面。

（为完整演示所有功能，AI交互功能调用通义千问大模型 api ,因此启动应用必须为计算机联网状态下进行 ）

---

## 3. 数据与启动方式

应用支持通过“上传原始数据 CSV”启动：

1) 打开应用首页
2) 上传原始数据 CSV（特别重要！！！）
    上传的CSV文件必须按照 `赛题CSV数据字段要求.xlsx` 即 “数据建模平台” 中 "hdfs://cxq-ns1/srv/multi-tenant/defteant/dev/user/p5_wtcup/AI_Application/zgen_profile_extract.csv"的字段格式

3) 点击“上传数据以启动应用”
4) 系统将自动执行：

   - 特征清洗与数值化
   - KMeans 聚类生成 `cluster_label`
   - 训练 LightGBM 多分类模型并保存到 `model/model1.pkl`
   - 导出处理后数据到 `demo/output_data/z_gen_processed_with_cluster.csv`
5) 训练完成后应用自动进入主页面

### 3.1 处理后数据格式
训练会生成一份字段风格与示例一致的 CSV：

- 路径：`demo/output_data/z_gen_processed_with_cluster.csv`
- 主要字段：`USER_ID + 关键特征 + cluster_label`

---

## 4. 功能说明

### 4.1 Tab1：画像分析
- 支持年龄、消费、客群等条件筛选
- 展示指标卡与可视化图表

### 4.2 Tab2：客群识别（仅保留批量上传）
- 上传 CSV，批量预测客群标签
- 依赖本地模型 `model/model1.pkl`

### 4.3 Tab3：AI 智能查询（小梧桐）
回答依据为**当前加载的数据 df_all 的统计结果**：
- 若配置了通义 API Key：
  - 会先从 df_all 统计出“客群人数/占比/均龄/均消费/性别结构/Top职业”等摘要
  - 再交由通义模型用更自然的口吻组织为答案（强约束：不得编造数据口径）
- 若 API 未配置或失败：自动回退到规则引擎直接基于 df_all 计算回答

**数据支撑图表**：
- 避免生成空图；无有效数据则不展示
- “人数/多少人”类问题会展示各客群人数柱状图并高亮目标客群

---

## 5. 通义千问 API 配置（可选）

若需启用 Tab3 的通义增强能力，请在本地创建：

- 文件：`.streamlit/secrets.toml`（文件中的 api_key 为该作品作者所有，公开是为方便应用的展示，切勿他用！）
- 内容示例：

```toml
tongyi_api_key = "YOUR_API_KEY_HERE"
```

## 6. 可能的问题（FAQ）


- **Q：上传 CSV 预测报缺少字段？**
  - A：上传文件需至少包含训练时使用的关键数值字段（见第 3 节）。

---

## 8. 项目结构

```text
Z_Gen_Analysis/
  app.py                      # Streamlit 主应用
  demo/model_train1.py        # 训练脚本（上传原始CSV后由 app.py 调用）
  demo/output_data/           # 训练输出（处理后数据/画像/结果）
  model/model1.pkl            # 训练后模型（自动生成）
  data/                       # 示例数据+原始数据（z_gen_raw_data.csv）+演示数据（Tab2_test.csv）
  .streamlit/secrets.toml     # 通义 API key（上传文件不能只能时格式，因此我会删除它）
  static/image                # 应用图标
  requirements.py            # 依赖
```
