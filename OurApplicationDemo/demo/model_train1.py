import os
import argparse

import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, recall_score

import lightgbm as lgb


def main(data_path_override=None):
    """基于平台全量字段说明的本地建模脚本示例。

    注意：
    - 在平台上运行时，将 data_path 改为平台实际CSV路径；
    - 在本地运行时，可指向你下载/复制的小样本或全量数据。
    """
    # 使用脚本所在目录作为基准，兼容不同当前工作目录
    base_dir = os.path.dirname(__file__)
    data_path = data_path_override or os.path.join(base_dir, '..', 'data', 'z_gen_raw_data.csv')
    data = pd.read_csv(data_path)

    print("原始数据形状：", data.shape)

    # 1. 特征选择：画像 / 消费 / 流量 / APP偏好 / 校园特征
    feature_cols = [
        # 基础画像
        'AGE',                  # 年龄
        'INNET_DURA',           # 在网时长
        'PRI_PACKAGE_FEE',      # 主套餐资费

        # 消费能力
        'N3M_AVG_DIS_ARPU',     # 近3月月均折扣后ARPU
        'ACCT_BAL',             # 账户余额

        # 流量与语音行为
        'day_flux', 'night_flux',
        'L3M_AVG_FLUX_USE_CNT',
        'cm_total_mou',

        # OTT偏好：使用天数
        'N3M_AVG_VIDEO_APP_USE_DAYS',
        'N3M_AVG_GAME_APP_USE_DAYS',
        'N3M_AVG_SOCIAL_APP_USE_DAYS',
        'N3M_AVG_LEARN_APP_USE_DAYS',
        'N3M_AVG_READ_APP_USE_DAYS',
        'N3M_AVG_SHOP_APP_USE_DAYS',

        # OTT偏好：使用次数
        'N3M_AVG_VIDEO_APP_USE_CNT',
        'N3M_AVG_GAME_APP_USE_CNT',
        'N3M_AVG_SOCIAL_APP_USE_CNT',
        'N3M_AVG_LEARN_APP_USE_CNT',
        'N3M_AVG_READ_APP_USE_CNT',
        'N3M_AVG_SHOP_APP_USE_CNT',

        # 校园/公司驻留特征
        'T_school_resident',
        'T_school_night_resident',
        'T_company_resident',
    ]

    # 只保留实际存在的列
    feature_cols = [c for c in feature_cols if c in data.columns]
    print("实际使用特征数：", len(feature_cols))

    X = data[feature_cols].copy()

    # 数值化：去掉逗号并转为数值
    X = X.replace(',', '', regex=True)
    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors='coerce')

    print("数值化后缺失情况：")
    print(X.isna().mean().head())

    # 缺失值填充
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)

    # 标准化（供聚类使用）
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    # 2. 无监督聚类：细分客群（回到 3 类，更均衡、便于解释）
    best_k = 3
    print("使用固定聚类数 best_k =", best_k)

    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init='auto')
    cluster_label = kmeans.fit_predict(X_scaled)
    data['cluster_label'] = cluster_label

    print("各客群占比：")
    print(data['cluster_label'].value_counts(normalize=True))

    # ===== 3. 主客群画像（按 cluster_label = 0/1/2）======
    # 为避免原始 data 中出现字符串类型，这里直接使用已经数值化+填充后的特征矩阵 X_imputed
    X_df = pd.DataFrame(X_imputed, columns=feature_cols, index=data.index)
    X_df["cluster_label"] = cluster_label

    # 使用全部建模特征进行客群画像，方便全面观察6类差异
    profile_cols = feature_cols

    cluster_profile = X_df.groupby('cluster_label')[profile_cols].agg(['mean', 'median'])
    print("\n客群画像概览（主客群，按特征维度展开，含各客群均值/中位数）：")
    # 转置后每一行是一个特征-统计指标（如 AGE-mean），每一列是一个cluster
    cluster_profile_t = cluster_profile.T
    print(cluster_profile_t)

    # 将主客群画像概览导出为CSV，便于在Excel中查看和做PPT
    profile_output_dir = os.path.join(os.path.dirname(__file__), 'output_data')
    os.makedirs(profile_output_dir, exist_ok=True)
    profile_csv_path = os.path.join(profile_output_dir, 'cluster_profile3.csv')
    cluster_profile_t.to_csv(profile_csv_path)
    print(f"主客群画像概览已保存为: {profile_csv_path}")

    # 4. LightGBM 客群识别模型
    # 目标：保证验证集标签一定是训练集标签的子集，避免 LightGBM 因 unseen labels 报错。
    unique, counts = np.unique(cluster_label, return_counts=True)
    label_counts = dict(zip(unique.tolist(), counts.tolist()))
    rare_labels = {lab for lab, cnt in label_counts.items() if cnt < 2}

    idx_all = np.arange(len(cluster_label))
    idx_rare = idx_all[np.isin(cluster_label, list(rare_labels))] if rare_labels else np.array([], dtype=int)
    idx_rest = idx_all[~np.isin(idx_all, idx_rare)]

    # 先把稀有类全部放入训练集
    train_idx = idx_rare.tolist()
    valid_idx = []

    if len(idx_rest) >= 2:
        # 对剩余样本再切分（尽量分层）
        rest_labels = cluster_label[idx_rest]
        rest_unique, rest_counts = np.unique(rest_labels, return_counts=True)
        can_stratify = rest_counts.min() >= 2

        X_rest = X_scaled[idx_rest]
        y_rest = rest_labels

        X_train_rest, X_valid_rest, y_train_rest, y_valid_rest, idx_train_rest, idx_valid_rest = train_test_split(
            X_rest,
            y_rest,
            idx_rest,
            test_size=0.2,
            random_state=42,
            stratify=y_rest if can_stratify else None,
        )

        train_idx += idx_train_rest.tolist()
        valid_idx += idx_valid_rest.tolist()

    # 组装最终训练/验证
    X_train = X_scaled[train_idx]
    y_train = cluster_label[train_idx]

    use_valid = len(valid_idx) > 0 and set(np.unique(cluster_label[valid_idx]).tolist()).issubset(set(np.unique(y_train).tolist()))
    if use_valid:
        X_valid = X_scaled[valid_idx]
        y_valid = cluster_label[valid_idx]
        print("训练集大小：", X_train.shape, "验证集大小：", X_valid.shape)
    else:
        X_valid, y_valid = None, None
        print("训练集大小：", X_train.shape, "验证集大小：0（样本不足或无法保证标签覆盖，跳过验证集）")

    lgb_clf = lgb.LGBMClassifier(
        objective='multiclass',
        num_class=best_k,
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=64,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
    )

    if X_valid is not None:
        lgb_clf.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric='multi_logloss',
        )

        y_pred = lgb_clf.predict(X_valid)

        acc = accuracy_score(y_valid, y_pred)
        macro_f1 = f1_score(y_valid, y_pred, average='macro')
        macro_recall = recall_score(y_valid, y_pred, average='macro')

        print(f"验证集 Accuracy: {acc:.4f}")
        print(f"验证集 Macro-F1: {macro_f1:.4f}")
        print(f"验证集 Macro-Recall: {macro_recall:.4f}")
        print("\n详细分类报告：")
        print(classification_report(y_valid, y_pred))
    else:
        lgb_clf.fit(
            X_train,
            y_train,
        )
        print("提示：未构建验证集，仅完成训练。")

    # 5. 输出聚类结果结构（供平台评分或本地抽样）
    output_dir = os.path.join(os.path.dirname(__file__), 'output_data')
    os.makedirs(output_dir, exist_ok=True)

    user_id_col = 'USER_ID' if 'USER_ID' in data.columns else 'MSISDN'

    # 5.1 仅包含USER_ID与客群标签的结果文件（保持兼容）
    result = data[[user_id_col, 'cluster_label']]
    csv_path = os.path.join(output_dir, 'zgen_cluster_result1.csv')
    result.to_csv(csv_path, index=False)
    print(f"已生成 {csv_path}，包含用户ID与客群标签。")

    # 5.2 输出“全字段处理后数据”（用于App默认加载与AI查询）
    export_cols = [
        user_id_col,
        "AGE",
        "INNET_DURA",
        "PRI_PACKAGE_FEE",
        "N3M_AVG_DIS_ARPU",
        "day_flux",
        "night_flux",
        "N3M_AVG_VIDEO_APP_USE_DAYS",
        "N3M_AVG_GAME_APP_USE_DAYS",
        "N3M_AVG_SOCIAL_APP_USE_DAYS",
        "cluster_label",
    ]
    export_cols = [c for c in export_cols if c in data.columns]
    df_processed = data[export_cols].copy()
    processed_csv_path = os.path.join(output_dir, 'z_gen_processed_with_cluster.csv')
    df_processed.to_csv(processed_csv_path, index=False)
    print(f"已生成 {processed_csv_path}，包含全字段特征与客群标签，可用于App默认加载。")

    # 6. 保存模型和预处理器，供 app.py 加载
    # 注意：app.py 从项目根目录下的 model/model1.pkl 读取
    project_root = os.path.join(os.path.dirname(__file__), '..')
    model_dir = os.path.join(project_root, 'model')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'model1.pkl')
    joblib.dump((lgb_clf, feature_cols, imputer, scaler), model_path)
    print(f"已保存模型到 {model_path}（包含模型、特征列、imputer、scaler）。")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default=None)
    args = parser.parse_args()
    main(data_path_override=args.data_path)
