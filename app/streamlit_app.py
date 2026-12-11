r"""
阶段四：消费信贷风控策略与商业收益交互式决策模拟器 (Streamlit)
启动方式:
    D:\DevTools\PythonEnvs\main\python.exe -m streamlit run D:\Projects\金融风控\01_credit_risk_lending_club\app\streamlit_app.py
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(page_title="消费信贷风控策略决策模拟器", page_icon="🛡️", layout="wide")

PROJECT_DIR = Path(r"D:\Projects\金融风控\01_credit_risk_lending_club")
OOT_PATH = PROJECT_DIR / "data" / "processed" / "oot_predictions.parquet"
MODELS_PATH = PROJECT_DIR / "data" / "processed" / "models.joblib"
REPORTS_DIR = PROJECT_DIR / "reports"


@st.cache_data
def load_oot():
    return pd.read_parquet(OOT_PATH)


@st.cache_data
def load_csv(name: str):
    return pd.read_csv(REPORTS_DIR / name)


@st.cache_resource
def load_models():
    return joblib.load(MODELS_PATH)


def amortized_interest(principal: np.ndarray, annual_rate: np.ndarray, months: np.ndarray) -> np.ndarray:
    r_m = annual_rate / 12.0
    factor = np.where(r_m > 1e-8, (r_m * np.power(1 + r_m, months)) / (np.power(1 + r_m, months) - 1), 1.0 / months)
    return principal * factor * months - principal


def calc_profits(df: pd.DataFrame, funding_rate: float, orig_fee_rate: float, lgd: float, acq_cost: float) -> np.ndarray:
    p = df["loan_amnt"].values.astype(float)
    n = df["term_months"].values.astype(float)
    r = df["bm_int_rate"].values.astype(float) / 100.0
    y = df["target"].values.astype(int)
    rev = amortized_interest(p, r, n)
    fee = p * orig_fee_rate
    fc = amortized_interest(p, np.full_like(r, funding_rate), n)
    return np.where(y == 0, rev + fee - fc - acq_cost, fee - lgd * p - acq_cost)


def solve_breakeven_apr(pd_val: float, avg_p: float, avg_n: float, funding_rate: float, orig_fee_rate: float, lgd: float, acq_cost: float) -> float:
    if pd_val >= 0.65:
        return np.nan
    fc = float(amortized_interest(np.array([avg_p]), np.array([funding_rate]), np.array([avg_n]))[0])
    fee = avg_p * orig_fee_rate
    needed = fc + (pd_val * lgd * avg_p + acq_cost - fee) / max(1.0 - pd_val, 1e-6)
    if needed <= 0:
        return 1.0
    lo, hi = 0.01, 1.00
    for _ in range(35):
        mid = (lo + hi) / 2.0
        rev = float(amortized_interest(np.array([avg_p]), np.array([mid]), np.array([avg_n]))[0])
        if rev < needed:
            lo = mid
        else:
            hi = mid
    return round(hi * 100.0, 2)


# =========================================================
# 侧边栏：单位经济模型与策略控制台
# =========================================================
st.sidebar.title("🎛️ 风控策略与成本控制台")
st.sidebar.markdown("实时调整成本假设与 Cut-off 阈值，观察 2015 年 OOT (94,264 笔) 的商业收益变化。")

model_choice = st.sidebar.radio(
    "选择主风控模型",
    ["LightGBM (Isotonic 校准)", "White-box 逻辑回归评分卡"],
    index=0,
)
pd_col = "lgbm_pd_iso" if "LightGBM" in model_choice else "scorecard_pd_cal"

approval_pct = st.sidebar.slider("目标审批通过率 (%)", min_value=20, max_value=100, value=93, step=1)
st.sidebar.divider()
st.sidebar.subheader("单位经济成本参数")
funding_rate = st.sidebar.slider("年化资金成本 (%)", 2.0, 10.0, 5.0, 0.5) / 100.0
orig_fee_rate = st.sidebar.slider("前期放款服务费 (%)", 0.0, 6.0, 3.5, 0.5) / 100.0
lgd = st.sidebar.slider("净违约损失率 LGD (%)", 40.0, 85.0, 60.0, 5.0) / 100.0
acq_cost = st.sidebar.slider("单笔获客与运营成本 ($)", 50, 300, 150, 25)

df = load_oot().copy()
df["profit"] = calc_profits(df, funding_rate, orig_fee_rate, lgd, acq_cost)

st.title("🛡️ 消费信贷贷前风控策略与商业收益模拟器")
st.caption("数据基础：Lending Club 2012–2015 成熟样本（335,988 笔） | 策略回测集：2015 全年 OOT（94,264 笔，严格零泄露）")

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 交互式 Cut-off 与收益模拟",
    "💰 5 档授信定价 & 宏观压力测试",
    "🧠 双轨 ML 评估与可解释性",
    "🔍 单笔贷前实时审批 Demo",
])

# =========================================================
# Tab 1: Cut-off 模拟器 + Swap-in/out
# =========================================================
with tab1:
    df_sorted = df.sort_values(pd_col, ascending=True).reset_index(drop=True)
    n_app = int(round(len(df) * approval_pct / 100.0))
    selected = df_sorted.iloc[:n_app]

    bm_all_profit = df["profit"].sum() / 1e6
    bm_abcd_mask = df["bm_grade"].isin(["A", "B", "C", "D"])
    bm_abcd_profit = df.loc[bm_abcd_mask, "profit"].sum() / 1e6
    bm_abcd_rate = bm_abcd_mask.mean() * 100

    sel_profit = selected["profit"].sum() / 1e6
    sel_vol = selected["loan_amnt"].sum() / 1e6
    sel_br = selected["target"].mean() * 100
    sel_roi = (sel_profit / max(sel_vol, 1e-6)) * 100
    pd_cut = selected[pd_col].iloc[-1] * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("当前通过率", f"{approval_pct}%", f"PD 阈值 ≤ {pd_cut:.1f}%")
    c2.metric("组合坏账率", f"{sel_br:.2f}%", f"{sel_br - df['target'].mean()*100:+.2f}% vs 全量", delta_color="inverse")
    c3.metric("组合总净收益", f"${sel_profit:.2f}M", f"{sel_profit - bm_all_profit:+.2f}M vs 全量")
    c4.metric("资产净收益率 (ROI)", f"{sel_roi:.2f}%", f"放款规模 ${sel_vol:.0f}M")
    c5.metric("对比原平台 A-D 策略", f"{sel_profit - bm_abcd_profit:+.2f}M", f"原 A-D 净利 ${bm_abcd_profit:.2f}M")

    # 扫描通过率曲线
    pcts = np.arange(15, 101, 2)
    profits_curve, br_curve = [], []
    for p in pcts:
        k = int(round(len(df) * p / 100.0))
        sub = df_sorted.iloc[:k]
        profits_curve.append(sub["profit"].sum() / 1e6)
        br_curve.append(sub["target"].mean() * 100)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=pcts, y=profits_curve, name="组合总净收益 ($M)", line=dict(color="#2E7D32", width=3)), secondary_y=False)
    fig.add_trace(go.Scatter(x=pcts, y=br_curve, name="组合坏账率 (%)", line=dict(color="#E45756", width=2.5, dash="dash")), secondary_y=True)
    fig.add_vline(x=approval_pct, line_dash="dot", line_color="#4C78A8", annotation_text=f"当前 Cut-off ({approval_pct}%)")
    fig.add_hline(y=0, line_dash="dot", line_color="gray", secondary_y=False)
    fig.update_layout(title=f"{model_choice}：通过率 vs 总净收益 & 坏账率实时权衡曲线", height=420, hovermode="x unified")
    fig.update_xaxes(title_text="审批通过率 (%)")
    fig.update_yaxes(title_text="总净收益 ($ Million)", secondary_y=False)
    fig.update_yaxes(title_text="组合坏账率 (%)", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

    # 动态 Swap-in / Swap-out（同通过率对比原平台 A-D）
    st.subheader(f"🔄 Swap-in / Swap-out 交叉对比（锁定与原平台 A-D 同等通过率 {bm_abcd_rate:.1f}%）")
    cut_same = float(df[pd_col].quantile(bm_abcd_mask.mean()))
    new_app = df[pd_col] <= cut_same
    swap_rows = []
    for lbl, m in [
        ("Both Approve (共同通过)", bm_abcd_mask & new_app),
        ("Swap-in (原策略拒 / 新策略捞回)", (~bm_abcd_mask) & new_app),
        ("Swap-out (原策略放 / 新策略拦截)", bm_abcd_mask & (~new_app)),
        ("Both Reject (共同拒绝)", (~bm_abcd_mask) & (~new_app)),
    ]:
        s = df[m]
        swap_rows.append({
            "象限": lbl,
            "笔数": len(s),
            "占比 (%)": round(len(s) * 100.0 / len(df), 2),
            "实际坏账率 (%)": round(s["target"].mean() * 100, 2),
            "笔均放款 ($)": round(s["loan_amnt"].mean(), 0),
            "净收益贡献 ($M)": round(s["profit"].sum() / 1e6, 2),
        })
    st.dataframe(pd.DataFrame(swap_rows), use_container_width=True, hide_index=True)

# =========================================================
# Tab 2: 5 档风险定价 + 宏观压力测试
# =========================================================
with tab2:
    st.subheader("💎 5 档分层授信与实时风险定价矩阵")
    bins = [-0.01, 0.12, 0.18, 0.25, 0.35, 1.01]
    labels = ["T1_极优客群", "T2_优质客群", "T3_稳健客群", "T4_次级慎放", "T5_高危拒绝"]
    actions = ["自动通过 + 提额优价", "自动通过 + 标准定价", "通过 + 风险加价", "限额降额 + 高息/复核", "直接拒绝"]
    mults = ["1.2x", "1.0x", "0.8x", "0.5x", "0.0x"]
    df["tier"] = pd.cut(df[pd_col], bins=bins, labels=labels)

    t_rows = []
    for lb, act, mult in zip(labels, actions, mults):
        sub = df[df["tier"] == lb]
        mpd = float(sub[pd_col].mean())
        be = solve_breakeven_apr(mpd, float(sub["loan_amnt"].mean()), float(sub["term_months"].mean()), funding_rate, orig_fee_rate, lgd, acq_cost)
        t_rows.append({
            "风险分层": lb,
            "建议动作": act,
            "额度系数": mult,
            "笔数占比 (%)": round(len(sub) * 100.0 / len(df), 2),
            "预测均 PD (%)": round(mpd * 100, 2),
            "实际坏账率 (%)": round(sub["target"].mean() * 100, 2),
            "原均价 APR (%)": round(sub["bm_int_rate"].mean(), 2),
            "盈亏平衡 APR (%)": be,
            "建议定价 APR (+2%)": round(be + 2.0, 2) if pd.notna(be) else np.nan,
            "当前净收益 ($M)": round(sub["profit"].sum() / 1e6, 2),
        })
    tier_df = pd.DataFrame(t_rows)
    st.dataframe(tier_df, use_container_width=True, hide_index=True)

    st.subheader("🌪️ 宏观经济衰退压力测试（基于当前侧边栏 Cut-off 与成本参数）")
    cut_pd = float(selected[pd_col].iloc[-1])
    cur_mask = df[pd_col] <= cut_pd
    scenarios = [
        ("基准情景 (Base)", 1.00, lgd, funding_rate),
        ("轻度衰退 (PD+15%, LGD+5%)", 1.15, min(lgd + 0.05, 0.95), funding_rate + 0.005),
        ("中度衰退 (PD+25%, LGD+10%)", 1.25, min(lgd + 0.10, 0.95), funding_rate + 0.010),
        ("极端危机 (PD+40%, LGD+15%)", 1.40, min(lgd + 0.15, 0.95), funding_rate + 0.015),
    ]
    p_arr = df["loan_amnt"].values.astype(float)
    n_arr = df["term_months"].values.astype(float)
    r_arr = df["bm_int_rate"].values.astype(float) / 100.0
    rev_arr = amortized_interest(p_arr, r_arr, n_arr)
    fee_arr = p_arr * orig_fee_rate

    s_rows = []
    for s_name, pm, s_lgd, s_fc in scenarios:
        pd_s = np.clip(df[pd_col].values * pm, 0.0, 0.99)
        fc_arr = amortized_interest(p_arr, np.full_like(r_arr, s_fc), n_arr)
        exp_p = (1.0 - pd_s) * (rev_arr - fc_arr) + fee_arr - pd_s * s_lgd * p_arr - acq_cost
        s_rows.append({
            "压力情景": s_name,
            "全量放款 ($M)": round(exp_p.sum() / 1e6, 2),
            "原平台 A-D ($M)": round(exp_p[bm_abcd_mask].sum() / 1e6, 2),
            f"当前新策略 ({approval_pct}% 通过率) ($M)": round(exp_p[cur_mask].sum() / 1e6, 2),
        })
    stress_df = pd.DataFrame(s_rows)
    st.dataframe(stress_df, use_container_width=True, hide_index=True)

# =========================================================
# Tab 3: 双轨 ML 评估、硬规则与可解释性
# =========================================================
with tab3:
    st.subheader("📊 双轨模型评估总表（Train / Val / OOT）")
    st.dataframe(load_csv("model_evaluation_summary.csv"), use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.image(str(REPORTS_DIR / "figures" / "02_model_roc_ks_calibration.png"), caption="OOT ROC / KS / 概率校准曲线")
    with col_b:
        st.image(str(REPORTS_DIR / "figures" / "03_shap_summary.png"), caption="LightGBM SHAP 全局归因")

    st.subheader("🧱 准入硬规则效果评估表")
    st.dataframe(load_csv("hard_rules_evaluation.csv"), use_container_width=True, hide_index=True)

    st.subheader("📋 单样本 Top 3 拒贷原因码示例 (Reason Codes)")
    st.dataframe(load_csv("sample_reason_codes.csv"), use_container_width=True, hide_index=True)

# =========================================================
# Tab 4: 单笔贷前实时审批 Demo
# =========================================================
with tab4:
    st.subheader("🔍 单笔借款申请实时风控审批引擎")
    st.markdown("输入借款人申请与征信信息，实时调用已训练的 **LightGBM + Isotonic 校准模型** 输出违约概率、信用分、盈亏平衡定价与审批决策。")

    col1, col2, col3 = st.columns(3)
    with col1:
        in_loan = st.number_input("申请借款金额 ($)", 1000, 40000, 15000, 1000)
        in_term = st.selectbox("借款期限 (月)", [36, 60], index=0)
        in_inc = st.number_input("税前年收入 ($)", 15000, 300000, 65000, 5000)
        in_dti = st.slider("负债收入比 DTI (%)", 0.0, 45.0, 18.0, 0.5)
    with col2:
        in_util = st.slider("循环信用额度使用率 (%)", 0.0, 100.0, 52.0, 1.0)
        in_hist = st.slider("信用历史时长 (月)", 12, 400, 160, 6)
        in_emp = st.slider("工作年限 (年)", 0.5, 10.0, 5.0, 0.5)
        in_mort = st.number_input("房贷账户数 (mort_acc)", 0, 10, 1)
    with col3:
        in_home = st.selectbox("住房情况", ["MORTGAGE", "RENT", "OWN", "OTHER"], index=0)
        in_verif = st.selectbox("收入核验状态", ["Not Verified", "Source Verified", "Verified"], index=1)
        in_purp = st.selectbox("借款用途", ["debt_consolidation", "credit_card", "home_improvement", "small_business", "car", "major_purchase", "other"], index=0)
        in_state = st.selectbox("所在州", ["CA", "NY", "TX", "FL", "IL", "NJ", "OH", "PA", "GA", "VA"], index=0)

    if st.button("🚀 执行实时风控审批", type="primary"):
        art = load_models()
        lgb_model = art["lgb_model"]
        iso_cal = art["iso_cal"]

        lti = in_loan / max(in_inc, 1)
        p_to_m = (in_loan / in_term) / max(in_inc / 12.0, 1)
        row = pd.DataFrame([{
            "loan_amnt": float(in_loan),
            "term_months": int(in_term),
            "annual_inc": float(in_inc),
            "dti": float(in_dti),
            "open_acc": 10.0,
            "pub_rec": 0.0,
            "revol_bal": float(in_inc * 0.2),
            "revol_util": float(in_util),
            "total_acc": 22.0,
            "mort_acc": float(in_mort),
            "mort_acc_missing": 0,
            "pub_rec_bankruptcies": 0.0,
            "emp_length_num": float(in_emp),
            "credit_history_months": float(in_hist),
            "loan_to_income": round(lti, 4),
            "principal_to_monthly_inc": round(p_to_m, 4),
            "revol_bal_to_inc": 0.2,
            "open_to_total_acc": round(10.0 / 22.0, 4),
            "closed_acc": 12.0,
            "avg_revol_bal_per_acc": float(in_inc * 0.02),
            "has_pub_rec": 0,
            "has_bankruptcy": 0,
            "has_mort_acc": 1 if in_mort > 0 else 0,
            "home_ownership": in_home,
            "verification_status": in_verif,
            "purpose": in_purp,
            "initial_list_status": "w",
            "application_type": "INDIVIDUAL",
            "addr_state": in_state,
        }])
        for c in ["home_ownership", "verification_status", "purpose", "initial_list_status", "application_type", "addr_state"]:
            row[c] = row[c].astype("category")

        pd_raw = float(lgb_model.predict_proba(row)[0, 1])
        pd_cal = float(iso_cal.predict([pd_raw])[0])
        odds = np.clip(pd_cal, 1e-5, 1 - 1e-5) / (1 - np.clip(pd_cal, 1e-5, 1 - 1e-5))
        score = float(np.clip(600 + (50 / np.log(2)) * np.log(0.25) - (50 / np.log(2)) * np.log(odds), 300, 850))
        be_apr = solve_breakeven_apr(pd_cal, in_loan, in_term, funding_rate, orig_fee_rate, lgd, acq_cost)

        # 硬规则命中检查
        hit_rules = []
        if in_term == 60 and in_dti > 28:
            hit_rules.append("R1: 60期 & DTI > 28%")
        if in_dti > 30 and in_util > 85:
            hit_rules.append("R3: DTI > 30% & 透支 > 85%")
        if in_home == "RENT" and lti > 0.35:
            hit_rules.append("R5: 租房 & LTI > 0.35")

        if hit_rules or pd_cal >= 0.35:
            decision = "❌ 拒绝 (REJECT)"
            color = "error"
        elif pd_cal >= 0.25:
            decision = "⚠️ 降额限放 / 人工复核 (LIMIT 0.5x)"
            color = "warning"
        elif pd_cal >= 0.18:
            decision = "✅ 通过 + 风险加价 (APPROVE 0.8x)"
            color = "info"
        else:
            decision = "✅ 自动秒批 + 优质定价 (AUTO APPROVE)"
            color = "success"

        getattr(st, color)(f"### 审批决策：{decision}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("标准信用分", f"{score:.0f} / 850")
        m2.metric("校准违约概率 (PD)", f"{pd_cal*100:.2f}%")
        m3.metric("盈亏平衡 APR", f"{be_apr:.2f}%" if pd.notna(be_apr) else "不可定价")
        m4.metric("建议定价 APR", f"{be_apr+2.0:.2f}%" if pd.notna(be_apr) else "拒贷")
        if hit_rules:
            st.warning("触发硬拒绝规则：" + "；".join(hit_rules))
