"""
阶段二（Part 2）：双轨风控建模（白盒评分卡 + LightGBM）+ 概率校准 + SHAP 归因 + PSI/CSI 监控
"""
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import calibration_curve
import lightgbm as lgb
import shap

warnings.filterwarnings("ignore")
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = Path(r"D:\Projects\金融风控\01_credit_risk_lending_club")
DATA_PATH = PROJECT_DIR / "data" / "processed" / "feature_mart.parquet"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
REPORTS_DIR = PROJECT_DIR / "reports"
FIG_DIR = REPORTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 严格无泄露特征清单（不含 bm_grade / bm_sub_grade / bm_int_rate / bm_installment）
NUM_FEATURES = [
    "loan_amnt",
    "term_months",
    "annual_inc",
    "dti",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "mort_acc",
    "mort_acc_missing",
    "pub_rec_bankruptcies",
    "emp_length_num",
    "credit_history_months",
    "loan_to_income",
    "principal_to_monthly_inc",
    "revol_bal_to_inc",
    "open_to_total_acc",
    "closed_acc",
    "avg_revol_bal_per_acc",
    "has_pub_rec",
    "has_bankruptcy",
    "has_mort_acc",
]

CAT_FEATURES = [
    "home_ownership",
    "verification_status",
    "purpose",
    "initial_list_status",
    "application_type",
    "addr_state",
]


# -------------------------
# 1. 风控核心指标函数
# -------------------------
def calc_ks(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(np.abs(tpr - fpr)))


def calc_top_decile_lift(y_true: np.ndarray, y_prob: np.ndarray, top_pct: float = 0.10) -> float:
    n_top = max(int(len(y_true) * top_pct), 1)
    idx = np.argsort(-y_prob)[:n_top]
    return float(np.mean(y_true[idx]) / np.mean(y_true))


def calc_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            ece += np.mean(mask) * abs(np.mean(y_true[mask]) - np.mean(y_prob[mask]))
    return float(ece)


def calc_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    eps = 1e-6
    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(expected[~np.isnan(expected)], quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(expected[~np.isnan(expected)], bins=edges)
    act_counts, _ = np.histogram(actual[~np.isnan(actual)], bins=edges)
    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1), eps, 1)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1), eps, 1)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def prob_to_score(prob: np.ndarray, base_score: float = 600.0, base_odds: float = 0.25, pdo: float = 50.0) -> np.ndarray:
    """将违约概率映射为标准信用分（300~850，分数越高风险越低）"""
    p = np.clip(prob, 1e-5, 1 - 1e-5)
    odds = p / (1.0 - p)
    factor = pdo / np.log(2.0)
    offset = base_score + factor * np.log(base_odds)
    score = offset - factor * np.log(odds)
    return np.clip(np.round(score, 1), 300.0, 850.0)


# -------------------------
# 2. WOE / IV 分箱器（支持单调合并与缺失单独成箱）
# -------------------------
class WOEBinner:
    def __init__(self, max_bins: int = 8, min_bin_pct: float = 0.03):
        self.max_bins = max_bins
        self.min_bin_pct = min_bin_pct
        self.bin_rules_ = {}
        self.iv_ = {}
        self.woe_tables_ = {}

    def _fit_numeric(self, x: pd.Series, y: pd.Series, col: str):
        non_null = x.dropna()
        nunique = non_null.nunique()
        if nunique <= 1:
            return None

        if nunique <= self.max_bins:
            vals = sorted(non_null.unique())
            edges = [-np.inf] + [(vals[i] + vals[i + 1]) / 2.0 for i in range(len(vals) - 1)] + [np.inf]
        else:
            qs = np.linspace(0, 1, self.max_bins + 1)
            edges = np.unique(np.quantile(non_null, qs)).tolist()
            edges[0] = -np.inf
            edges[-1] = np.inf

        # 迭代合并以尽量满足单调性（至少保留 2 个非空箱）
        while len(edges) > 3:
            binned = pd.cut(x, bins=edges, include_lowest=True)
            stats = pd.DataFrame({"bin": binned, "y": y}).dropna().groupby("bin", observed=False)["y"].agg(["count", "mean"])
            if len(stats) <= 2:
                break
            rates = stats["mean"].values
            is_inc = np.all(np.diff(rates) >= -1e-4)
            is_dec = np.all(np.diff(rates) <= 1e-4)
            small_bins = stats["count"].values / max(len(non_null), 1) < self.min_bin_pct
            if (is_inc or is_dec) and not np.any(small_bins):
                break
            # 合并相邻坏账率差异最小的一对箱
            diffs = np.abs(np.diff(rates))
            merge_idx = int(np.argmin(diffs))
            edges.pop(merge_idx + 1)

        binned = pd.cut(x, bins=edges, include_lowest=True).astype(object).fillna("MISSING")
        tbl, iv = self._calc_woe_table(binned, y, col)
        self.bin_rules_[col] = {"type": "num", "edges": edges, "woe_map": dict(zip(tbl["bin"], tbl["woe"]))}
        self.iv_[col] = iv
        self.woe_tables_[col] = tbl

    def _fit_categorical(self, x: pd.Series, y: pd.Series, col: str):
        s = x.fillna("MISSING").astype(str)
        freq = s.value_counts(normalize=True)
        keep = set(freq[freq >= 0.01].index)
        s_clean = s.where(s.isin(keep), "RARE_OTHER")
        tbl, iv = self._calc_woe_table(s_clean, y, col)
        self.bin_rules_[col] = {"type": "cat", "keep": keep, "woe_map": dict(zip(tbl["bin"], tbl["woe"]))}
        self.iv_[col] = iv
        self.woe_tables_[col] = tbl

    @staticmethod
    def _calc_woe_table(binned: pd.Series, y: pd.Series, col: str):
        eps = 0.5
        df_tmp = pd.DataFrame({"bin": binned.astype(str), "y": y.values})
        g = df_tmp.groupby("bin", sort=False)["y"].agg(total="count", bad="sum").reset_index()
        g["good"] = g["total"] - g["bad"]
        total_bad = g["bad"].sum()
        total_good = g["good"].sum()
        g["bad_rate"] = g["bad"] / g["total"]
        g["dist_bad"] = (g["bad"] + eps) / (total_bad + eps * len(g))
        g["dist_good"] = (g["good"] + eps) / (total_good + eps * len(g))
        g["woe"] = np.log(g["dist_bad"] / g["dist_good"])
        g["iv_part"] = (g["dist_bad"] - g["dist_good"]) * g["woe"]
        g["feature"] = col
        iv = float(g["iv_part"].sum())
        return g, iv

    def fit(self, df: pd.DataFrame, y: pd.Series, num_cols: list[str], cat_cols: list[str]):
        for col in num_cols:
            self._fit_numeric(df[col], y, col)
        for col in cat_cols:
            self._fit_categorical(df[col], y, col)
        return self

    def transform(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        for col in cols:
            rule = self.bin_rules_[col]
            if rule["type"] == "num":
                b = pd.cut(df[col], bins=rule["edges"], include_lowest=True).astype(object).fillna("MISSING").astype(str)
            else:
                s = df[col].fillna("MISSING").astype(str)
                b = s.where(s.isin(rule["keep"]), "RARE_OTHER")
            out[col] = b.map(rule["woe_map"]).fillna(0.0).astype(float)
        return out


def main():
    df = pd.read_parquet(DATA_PATH)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    oot_df = df[df["split"] == "oot"].copy()

    y_train = train_df["target"].values
    y_val = val_df["target"].values
    y_oot = oot_df["target"].values

    print(f"样本规模: Train={len(train_df):,}, Val={len(val_df):,}, OOT={len(oot_df):,}")

    # =====================================================
    # 轨道一：白盒逻辑回归标准评分卡（WOE/IV + LR）
    # =====================================================
    print("\n--- [轨道一] 构建 WOE/IV 与逻辑回归标准评分卡 ---")
    binner = WOEBinner(max_bins=6, min_bin_pct=0.04)
    binner.fit(train_df, train_df["target"], NUM_FEATURES, CAT_FEATURES)

    iv_df = pd.DataFrame([{"feature": k, "iv": round(v, 4)} for k, v in binner.iv_.items()]).sort_values("iv", ascending=False)
    iv_df.to_csv(REPORTS_DIR / "feature_iv_summary.csv", index=False)
    print("Top 15 特征 IV 值:")
    print(iv_df.head(15).to_string(index=False))

    # 筛选 IV >= 0.02 并剔除高度共线特征 (|corr| > 0.85)
    cand_cols = iv_df[iv_df["iv"] >= 0.02]["feature"].tolist()
    X_train_woe_all = binner.transform(train_df, cand_cols)
    corr = X_train_woe_all.corr().abs()
    selected_woe_cols = []
    for c in cand_cols:
        if all(corr.loc[c, kept] <= 0.85 for kept in selected_woe_cols):
            selected_woe_cols.append(c)

    print(f"最终入模评分卡特征 ({len(selected_woe_cols)} 个): {selected_woe_cols}")

    X_train_woe = X_train_woe_all[selected_woe_cols]
    X_val_woe = binner.transform(val_df, selected_woe_cols)
    X_oot_woe = binner.transform(oot_df, selected_woe_cols)

    lr = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
    lr.fit(X_train_woe, y_train)

    lr_train_pd = lr.predict_proba(X_train_woe)[:, 1]
    lr_val_pd = lr.predict_proba(X_val_woe)[:, 1]
    lr_oot_pd = lr.predict_proba(X_oot_woe)[:, 1]

    # 用 Val (2014H2) 对评分卡做 Platt 校准，适应宏观风险抬升
    lr_cal = LogisticRegression(C=1e6)
    lr_cal.fit(np.log(np.clip(lr_val_pd, 1e-5, 1 - 1e-5) / (1 - np.clip(lr_val_pd, 1e-5, 1 - 1e-5))).reshape(-1, 1), y_val)
    lr_oot_pd_cal = lr_cal.predict_proba(
        np.log(np.clip(lr_oot_pd, 1e-5, 1 - 1e-5) / (1 - np.clip(lr_oot_pd, 1e-5, 1 - 1e-5))).reshape(-1, 1)
    )[:, 1]

    # 导出标准评分卡分值表 (Base=600, Odds=0.25, PDO=50)
    factor = 50.0 / np.log(2.0)
    base_points = 600.0 + factor * np.log(0.25) - factor * float(lr.intercept_[0])
    sc_rows = [{"feature": "BASE_SCORE", "bin": "基础分", "total": len(train_df), "bad_rate": round(y_train.mean(), 4), "woe": 0.0, "coef": 0.0, "points": round(base_points, 1)}]
    for col, coef in zip(selected_woe_cols, lr.coef_[0]):
        tbl = binner.woe_tables_[col].copy()
        tbl["coef"] = round(float(coef), 4)
        tbl["points"] = (-factor * coef * tbl["woe"]).round(1)
        for _, r in tbl.iterrows():
            sc_rows.append({
                "feature": col,
                "bin": r["bin"],
                "total": int(r["total"]),
                "bad_rate": round(float(r["bad_rate"]), 4),
                "woe": round(float(r["woe"]), 4),
                "coef": r["coef"],
                "points": r["points"],
            })
    pd.DataFrame(sc_rows).to_csv(REPORTS_DIR / "scorecard_table.csv", index=False)

    # =====================================================
    # 轨道二：黑盒 LightGBM + 概率校准 + SHAP 归因
    # =====================================================
    print("\n--- [轨道二] 训练 LightGBM 模型 ---")
    all_features = NUM_FEATURES + CAT_FEATURES

    def prep_lgb(d: pd.DataFrame) -> pd.DataFrame:
        out = d[all_features].copy()
        for c in CAT_FEATURES:
            out[c] = out[c].fillna("MISSING").astype("category")
        return out

    X_train_lgb = prep_lgb(train_df)
    X_val_lgb = prep_lgb(val_df)
    X_oot_lgb = prep_lgb(oot_df)

    lgb_model = lgb.LGBMClassifier(
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=6,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=5.0,
        reg_lambda=10.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_model.fit(
        X_train_lgb,
        y_train,
        eval_set=[(X_val_lgb, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    print(f"LightGBM 最佳迭代轮数: {lgb_model.best_iteration_}")

    lgb_train_pd = lgb_model.predict_proba(X_train_lgb)[:, 1]
    lgb_val_pd = lgb_model.predict_proba(X_val_lgb)[:, 1]
    lgb_oot_pd_raw = lgb_model.predict_proba(X_oot_lgb)[:, 1]

    # 概率校准（在 2014H2 Val 上拟合，应用到 2015 OOT）
    iso_cal = IsotonicRegression(out_of_bounds="clip")
    iso_cal.fit(lgb_val_pd, y_val)
    lgb_oot_pd_iso = iso_cal.predict(lgb_oot_pd_raw)

    logit_val = np.log(np.clip(lgb_val_pd, 1e-5, 1 - 1e-5) / (1 - np.clip(lgb_val_pd, 1e-5, 1 - 1e-5))).reshape(-1, 1)
    logit_oot = np.log(np.clip(lgb_oot_pd_raw, 1e-5, 1 - 1e-5) / (1 - np.clip(lgb_oot_pd_raw, 1e-5, 1 - 1e-5))).reshape(-1, 1)
    platt_cal = LogisticRegression(C=1e6)
    platt_cal.fit(logit_val, y_val)
    lgb_oot_pd_platt = platt_cal.predict_proba(logit_oot)[:, 1]

    # 基准对照：Lending Club 原始利率（反映其内部 sub_grade 排序能力）
    bm_oot_score = oot_df["bm_int_rate"].values

    # =====================================================
    # 3. 全面指标评估表（Train / Val / OOT）
    # =====================================================
    metrics_rows = []
    eval_items = [
        ("White-box 评分卡 (原始)", y_train, lr_train_pd, "Train"),
        ("White-box 评分卡 (原始)", y_val, lr_val_pd, "Val"),
        ("White-box 评分卡 (原始)", y_oot, lr_oot_pd, "OOT"),
        ("White-box 评分卡 (Val校准)", y_oot, lr_oot_pd_cal, "OOT"),
        ("LightGBM (原始)", y_train, lgb_train_pd, "Train"),
        ("LightGBM (原始)", y_val, lgb_val_pd, "Val"),
        ("LightGBM (原始)", y_oot, lgb_oot_pd_raw, "OOT"),
        ("LightGBM (Platt校准)", y_oot, lgb_oot_pd_platt, "OOT"),
        ("LightGBM (Isotonic校准)", y_oot, lgb_oot_pd_iso, "OOT"),
        ("Benchmark: 原平台利率排序", y_oot, bm_oot_score / 100.0, "OOT"),
    ]
    for name, yt, yp, sp in eval_items:
        metrics_rows.append({
            "Model": name,
            "Split": sp,
            "AUC": round(roc_auc_score(yt, yp), 4),
            "KS": round(calc_ks(yt, yp), 4),
            "Top10%_Lift": round(calc_top_decile_lift(yt, yp), 3),
            "Brier": round(brier_score_loss(yt, np.clip(yp, 0, 1)), 4),
            "ECE": round(calc_ece(yt, np.clip(yp, 0, 1)), 4),
            "Mean_PD_%": round(float(np.mean(yp)) * 100, 2),
            "Actual_Bad_%": round(float(np.mean(yt)) * 100, 2),
        })
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(REPORTS_DIR / "model_evaluation_summary.csv", index=False)
    print("\n=== 双轨模型评估总表 ===")
    print(metrics_df.to_string(index=False))

    # 模型 PSI & 特征 CSI 稳定性监控（Train vs OOT）
    lr_psi = calc_psi(lr_train_pd, lr_oot_pd)
    lgb_psi = calc_psi(lgb_train_pd, lgb_oot_pd_raw)
    print(f"\n=== 跨时间稳定性 PSI (Train 2012-2014H1 vs OOT 2015) ===")
    print(f"White-box 评分卡 PSI: {lr_psi:.4f}  |  LightGBM PSI: {lgb_psi:.4f}  (<0.10 稳定, 0.10~0.25 轻度漂移)")

    csi_rows = []
    for col in NUM_FEATURES:
        csi = calc_psi(train_df[col].values.astype(float), oot_df[col].values.astype(float))
        csi_rows.append({"feature": col, "csi": round(csi, 4)})
    csi_df = pd.DataFrame(csi_rows).sort_values("csi", ascending=False)
    csi_df.to_csv(REPORTS_DIR / "feature_csi_summary.csv", index=False)
    print("\nTop 8 漂移特征 CSI (Train vs OOT):")
    print(csi_df.head(8).to_string(index=False))

    # =====================================================
    # 4. SHAP 可解释性与单样本拒贷原因码（Reason Codes）
    # =====================================================
    print("\n--- 计算 SHAP 归因与单样本拒贷 Reason Codes ---")
    shap_sample = X_oot_lgb.sample(n=4000, random_state=42)
    explainer = shap.TreeExplainer(lgb_model)
    shap_vals = explainer.shap_values(shap_sample)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, shap_sample, max_display=15, show=False)
    plt.title("LightGBM 违约风险 SHAP 归因（OOT 2015 样本）")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 抽取 OOT 中风险最高的 10 笔贷款，输出 Top 3 拒绝原因码
    sample_probs = lgb_model.predict_proba(shap_sample)[:, 1]
    top_risk_idx = np.argsort(-sample_probs)[:10]
    reason_rows = []
    feat_names = list(shap_sample.columns)
    for rank, idx in enumerate(top_risk_idx, 1):
        sv = shap_vals[idx]
        top3 = np.argsort(-sv)[:3]
        reasons = [f"{feat_names[j]}={shap_sample.iloc[idx, j]} (+{sv[j]:.2f})" for j in top3]
        reason_rows.append({
            "rank": rank,
            "pred_pd_raw_%": round(float(sample_probs[idx]) * 100, 1),
            "reason_1": reasons[0],
            "reason_2": reasons[1],
            "reason_3": reasons[2],
        })
    reason_df = pd.DataFrame(reason_rows)
    reason_df.to_csv(REPORTS_DIR / "sample_reason_codes.csv", index=False)

    # =====================================================
    # 5. 输出核心可视化图表
    # =====================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (1) OOT ROC 曲线
    ax = axes[0, 0]
    for label, prob, style in [
        ("White-box 评分卡", lr_oot_pd, "--"),
        ("LightGBM (独立特征)", lgb_oot_pd_raw, "-"),
        ("Benchmark: 原平台利率", bm_oot_score / 100.0, ":"),
    ]:
        fpr, tpr, _ = roc_curve(y_oot, prob)
        ax.plot(fpr, tpr, linestyle=style, linewidth=2, label=f"{label} (AUC={roc_auc_score(y_oot, prob):.4f})")
    ax.plot([0, 1], [0, 1], color="gray", alpha=0.5)
    ax.set_title("OOT (2015) ROC 曲线对比")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")

    # (2) OOT KS 曲线（LightGBM）
    ax = axes[0, 1]
    fpr, tpr, _ = roc_curve(y_oot, lgb_oot_pd_raw)
    ks_val = np.max(tpr - fpr)
    ks_idx = np.argmax(tpr - fpr)
    pct_pop = np.linspace(0, 1, len(tpr))
    ax.plot(pct_pop, tpr, label="累计坏客户占比 (TPR)", color="#E45756", linewidth=2)
    ax.plot(pct_pop, fpr, label="累计好客户占比 (FPR)", color="#4C78A8", linewidth=2)
    ax.vlines(pct_pop[ks_idx], fpr[ks_idx], tpr[ks_idx], colors="black", linestyles="--", label=f"KS = {ks_val:.4f}")
    ax.set_title("OOT (2015) LightGBM KS 区分度曲线")
    ax.set_xlabel("按风险降序累计样本占比")
    ax.set_ylabel("累计占比")
    ax.legend()

    # (3) 概率校准 Reliability Curve（校准前 vs 校准后）
    ax = axes[1, 0]
    for label, prob, col in [
        (f"LightGBM 校准前 (ECE={calc_ece(y_oot, lgb_oot_pd_raw):.4f})", lgb_oot_pd_raw, "#F58518"),
        (f"LightGBM Platt校准后 (ECE={calc_ece(y_oot, lgb_oot_pd_platt):.4f})", lgb_oot_pd_platt, "#2E7D32"),
        (f"LightGBM Isotonic校准后 (ECE={calc_ece(y_oot, lgb_oot_pd_iso):.4f})", lgb_oot_pd_iso, "#4C78A8"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_oot, prob, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=2, label=label, color=col)
    ax.plot([0, 0.6], [0, 0.6], "k--", alpha=0.6, label="完美校准线")
    ax.set_title("OOT (2015) 概率校准曲线（应对宏观坏账率抬升）")
    ax.set_xlabel("模型预测违约概率 (Predicted PD)")
    ax.set_ylabel("实际违约率 (Actual Bad Rate)")
    ax.legend(fontsize=9)

    # (4) OOT 评分分布（好客户 vs 坏客户）
    ax = axes[1, 1]
    oot_scores = prob_to_score(lgb_oot_pd_platt)
    ax.hist(oot_scores[y_oot == 0], bins=35, density=True, alpha=0.6, color="#4C78A8", label="好客户 (Fully Paid)")
    ax.hist(oot_scores[y_oot == 1], bins=35, density=True, alpha=0.6, color="#E45756", label="坏客户 (Charged Off)")
    ax.set_title("OOT (2015) 标准信用分分布（好/坏客群分离度）")
    ax.set_xlabel("信用分 (300 ~ 850，越高越优质)")
    ax.set_ylabel("密度")
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_model_roc_ks_calibration.png", dpi=150)
    plt.close()

    # 图 4：IV Top 15 & Feature CSI 稳定性
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    top_iv = iv_df.head(15).iloc[::-1]
    axes[0].barh(top_iv["feature"], top_iv["iv"], color="#4C78A8")
    axes[0].axvline(0.02, color="gray", linestyle="--", label="弱特征阈值 (0.02)")
    axes[0].axvline(0.10, color="#E45756", linestyle="--", label="中等强特征 (0.10)")
    axes[0].set_title("Top 15 贷前特征信息价值 (IV)")
    axes[0].set_xlabel("IV 值")
    axes[0].legend()

    top_csi = csi_df.head(12).iloc[::-1]
    colors = ["#E45756" if v >= 0.10 else "#54A24B" for v in top_csi["csi"]]
    axes[1].barh(top_csi["feature"], top_csi["csi"], color=colors)
    axes[1].axvline(0.10, color="#E45756", linestyle="--", label="轻度漂移预警线 (0.10)")
    axes[1].set_title("特征跨时间稳定性 CSI (Train vs OOT 2015)")
    axes[1].set_xlabel("CSI 值")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_iv_and_csi_stability.png", dpi=150)
    plt.close()

    # =====================================================
    # 6. 保存 OOT 预测结果与模型，供阶段三策略与阶段四看板使用
    # =====================================================
    oot_out = oot_df[[
        "target", "issue_ym", "bm_grade", "bm_sub_grade", "bm_int_rate", "bm_installment",
        "loan_amnt", "term_months", "annual_inc", "dti", "revol_util", "loan_to_income",
        "credit_history_months", "home_ownership", "purpose", "addr_state"
    ]].copy()
    oot_out["scorecard_pd_raw"] = lr_oot_pd
    oot_out["scorecard_pd_cal"] = lr_oot_pd_cal
    oot_out["scorecard_score"] = prob_to_score(lr_oot_pd_cal)
    oot_out["lgbm_pd_raw"] = lgb_oot_pd_raw
    oot_out["lgbm_pd_platt"] = lgb_oot_pd_platt
    oot_out["lgbm_pd_iso"] = lgb_oot_pd_iso
    oot_out["lgbm_score"] = prob_to_score(lgb_oot_pd_platt)
    oot_out.to_parquet(PROCESSED_DIR / "oot_predictions.parquet", index=False)

    joblib.dump(
        {"binner": binner, "selected_woe_cols": selected_woe_cols, "lr": lr, "lgb_model": lgb_model, "platt_cal": platt_cal, "iso_cal": iso_cal},
        PROCESSED_DIR / "models.joblib",
    )
    print(f"\n阶段二全部产物已保存至 {PROCESSED_DIR} 和 {REPORTS_DIR}")


if __name__ == "__main__":
    main()
