"""
阶段三：业务策略落地与商业收益测算
包含：
1. 准入硬拒绝规则挖掘与效果评估（命中率 / 坏账率 / Lift / 误杀率）
2. 精确等额本息单笔收益建模与 Cut-off 寻优（利润最大化 / 控风险 / 扩规模）
3. Swap-in / Swap-out 交叉矩阵（对比 Lending Club 原始 Grade 评级策略）
4. 5 档分层授信与风险定价矩阵（Break-Even APR + 目标利差定价 + 额度系数）
5. 宏观经济压力测试（基准 / 轻度 / 中度 / 极端衰退）
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = Path(r"D:\Projects\金融风控\01_credit_risk_lending_club")
OOT_PATH = PROJECT_DIR / "data" / "processed" / "oot_predictions.parquet"
REPORTS_DIR = PROJECT_DIR / "reports"
FIG_DIR = REPORTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 行业真实单位经济模型假设（对标 Lending Club 真实财报与国内助贷口径）
FUNDING_COST_ANNUAL = 0.05    # 年化资金成本 5.0%
ORIGINATION_FEE_RATE = 0.035  # 放款服务费/前期手续费 3.5%（Lending Club 历史均值为 3%~5%）
ACQ_COST_PER_LOAN = 150.0     # 单笔获客与运营成本 $150
LGD = 0.60                    # 净违约损失率 60%（扣除违约前已还本息与催收回收约 40%）


def amortized_total_interest(principal: np.ndarray, annual_rate: np.ndarray, months: np.ndarray) -> np.ndarray:
    """精确计算等额本息总利息（避免单利高估利息收入）"""
    r_m = annual_rate / 12.0
    factor = np.where(r_m > 1e-8, (r_m * np.power(1 + r_m, months)) / (np.power(1 + r_m, months) - 1), 1.0 / months)
    total_payment = principal * factor * months
    return total_payment - principal


def calc_loan_profit(
    df: pd.DataFrame,
    funding_rate: float = FUNDING_COST_ANNUAL,
    lgd: float = LGD,
    acq_cost: float = ACQ_COST_PER_LOAN,
    orig_fee_rate: float = ORIGINATION_FEE_RATE,
) -> np.ndarray:
    """计算 OOT 每笔贷款的实际已实现净收益（美元）"""
    p = df["loan_amnt"].values.astype(float)
    n = df["term_months"].values.astype(float)
    r = df["bm_int_rate"].values.astype(float) / 100.0
    y = df["target"].values.astype(int)

    rev_interest = amortized_total_interest(p, r, n)
    orig_fee = p * orig_fee_rate
    fund_cost = amortized_total_interest(p, np.full_like(r, funding_rate), n)

    good_profit = rev_interest + orig_fee - fund_cost - acq_cost
    bad_profit = orig_fee - lgd * p - acq_cost
    return np.where(y == 0, good_profit, bad_profit)


def solve_breakeven_apr(
    pd_val: float,
    avg_principal: float,
    avg_months: float = 42.0,
    funding_rate: float = FUNDING_COST_ANNUAL,
    lgd: float = LGD,
    acq_cost: float = ACQ_COST_PER_LOAN,
    orig_fee_rate: float = ORIGINATION_FEE_RATE,
) -> float:
    """数值求解使单笔期望净利润=0的盈亏平衡年化利率 (Break-Even APR %)"""
    if pd_val >= 0.65:
        return np.nan
    fund_c = float(amortized_total_interest(np.array([avg_principal]), np.array([funding_rate]), np.array([avg_months]))[0])
    orig_fee = avg_principal * orig_fee_rate
    # 需满足 (1 - pd) * (rev(r) - fund_c) + orig_fee - pd * lgd * P - acq_cost = 0
    needed_rev = fund_c + (pd_val * lgd * avg_principal + acq_cost - orig_fee) / max(1.0 - pd_val, 1e-6)
    if needed_rev <= 0:
        return 1.0
    lo, hi = 0.01, 1.00
    for _ in range(40):
        mid = (lo + hi) / 2.0
        rev_mid = float(amortized_total_interest(np.array([avg_principal]), np.array([mid]), np.array([avg_months]))[0])
        if rev_mid < needed_rev:
            lo = mid
        else:
            hi = mid
    return round(hi * 100.0, 2)


def main():
    df = pd.read_parquet(OOT_PATH)
    df["realized_profit"] = calc_loan_profit(df)
    base_bad_rate = df["target"].mean()
    total_loans = len(df)
    total_good = int((df["target"] == 0).sum())
    print(f"OOT (2015) 总样本: {total_loans:,} 笔 | 大盘坏账率: {base_bad_rate*100:.2f}% | 全量放款总净收益: ${df['realized_profit'].sum()/1e6:.2f}M")

    # =====================================================
    # 1. 准入硬拒绝规则挖掘与效果评估
    # =====================================================
    rules = {
        "R1_长周期高负债 (60期 & DTI>28%)": (df["term_months"] == 60) & (df["dti"] > 28),
        "R2_长周期高贷收比 (60期 & LTI>0.32)": (df["term_months"] == 60) & (df["loan_to_income"] > 0.32),
        "R3_高负债高透支 (DTI>30% & 额度使用率>85%)": (df["dti"] > 30) & (df["revol_util"] > 85),
        "R4_长周期小微经营贷 (60期 & small_business)": (df["term_months"] == 60) & (df["purpose"] == "small_business"),
        "R5_租房高贷收比 (RENT & LTI>0.35)": (df["home_ownership"] == "RENT") & (df["loan_to_income"] > 0.35),
    }

    rule_rows = []
    any_hit = np.zeros(len(df), dtype=bool)
    for rname, mask in rules.items():
        m = mask.values
        any_hit |= m
        hit_cnt = int(m.sum())
        bad_cnt = int(df.loc[m, "target"].sum())
        good_killed = hit_cnt - bad_cnt
        br = bad_cnt / max(hit_cnt, 1)
        rule_rows.append({
            "规则名称": rname,
            "命中笔数": hit_cnt,
            "命中率_%": round(hit_cnt * 100.0 / total_loans, 2),
            "命中坏账率_%": round(br * 100.0, 2),
            "Lift_提升度": round(br / base_bad_rate, 2),
            "误杀好客户占比_%": round(good_killed * 100.0 / total_good, 2),
            "拦截避免净亏损_$M": round(-df.loc[m, "realized_profit"].sum() / 1e6, 2),
        })

    # 规则集并集效果
    hit_cnt = int(any_hit.sum())
    bad_cnt = int(df.loc[any_hit, "target"].sum())
    br = bad_cnt / max(hit_cnt, 1)
    rule_rows.append({
        "规则名称": "【组合】硬规则层并集 (任一命中即拒)",
        "命中笔数": hit_cnt,
        "命中率_%": round(hit_cnt * 100.0 / total_loans, 2),
        "命中坏账率_%": round(br * 100.0, 2),
        "Lift_提升度": round(br / base_bad_rate, 2),
        "误杀好客户占比_%": round((hit_cnt - bad_cnt) * 100.0 / total_good, 2),
        "拦截避免净亏损_$M": round(-df.loc[any_hit, "realized_profit"].sum() / 1e6, 2),
    })
    rules_df = pd.DataFrame(rule_rows)
    rules_df.to_csv(REPORTS_DIR / "hard_rules_evaluation.csv", index=False)
    print("\n=== 1. 准入硬规则评估表 (OOT 2015) ===")
    print(rules_df.to_string(index=False))

    # =====================================================
    # 2. Cut-off 寻优曲线（LightGBM vs 白盒评分卡 vs 原平台评级）
    # =====================================================
    # 以 LightGBM 校准违约概率 (lgbm_pd_iso) 作为主排序，扫描通过率 10% ~ 100%
    df_lgb_sorted = df.sort_values("lgbm_pd_iso", ascending=True).reset_index(drop=True)
    df_sc_sorted = df.sort_values("scorecard_pd_cal", ascending=True).reset_index(drop=True)

    pcts = np.linspace(0.10, 1.00, 91)
    curve_rows = []
    for p in pcts:
        n_app = int(round(total_loans * p))
        sub_lgb = df_lgb_sorted.iloc[:n_app]
        sub_sc = df_sc_sorted.iloc[:n_app]
        curve_rows.append({
            "approval_rate_pct": round(p * 100, 1),
            "lgb_pd_cutoff": round(float(sub_lgb["lgbm_pd_iso"].iloc[-1]), 4),
            "lgb_score_cutoff": round(float(sub_lgb["lgbm_score"].min()), 1),
            "lgb_bad_rate_pct": round(sub_lgb["target"].mean() * 100, 2),
            "lgb_profit_m": round(sub_lgb["realized_profit"].sum() / 1e6, 2),
            "lgb_volume_m": round(sub_lgb["loan_amnt"].sum() / 1e6, 1),
            "sc_bad_rate_pct": round(sub_sc["target"].mean() * 100, 2),
            "sc_profit_m": round(sub_sc["realized_profit"].sum() / 1e6, 2),
        })
    curve_df = pd.DataFrame(curve_rows)
    curve_df.to_csv(REPORTS_DIR / "cutoff_curve.csv", index=False)

    # 基准策略 B0: 全量放款; 基准策略 B1: 原平台拒绝 E/F/G 级 (保留 A/B/C/D)
    bm_abcd_mask = df["bm_grade"].isin(["A", "B", "C", "D"])
    bm_app_rate = bm_abcd_mask.mean()
    bm_bad_rate = df.loc[bm_abcd_mask, "target"].mean()
    bm_profit_m = df.loc[bm_abcd_mask, "realized_profit"].sum() / 1e6

    # 策略 1: 利润最大化模式
    opt_idx = curve_df["lgb_profit_m"].idxmax()
    opt_row = curve_df.loc[opt_idx]

    # 策略 2: 控风险模式（与原平台 A-D 策略同等通过率）
    same_app_n = int(bm_abcd_mask.sum())
    ctrl_risk_sub = df_lgb_sorted.iloc[:same_app_n]

    # 策略 3: 扩规模模式（与原平台 A-D 策略同等坏账率）
    expand_candidates = curve_df[curve_df["lgb_bad_rate_pct"] <= bm_bad_rate * 100]
    exp_row = expand_candidates.iloc[-1] if len(expand_candidates) > 0 else curve_df.iloc[0]

    # 白盒评分卡最优利润点
    sc_opt_row = curve_df.loc[curve_df["sc_profit_m"].idxmax()]

    strategy_summary = pd.DataFrame([
        {
            "策略方案": "基准0: 原平台全量放款 (A-G)",
            "通过率_%": 100.0,
            "放款规模_$M": round(df["loan_amnt"].sum() / 1e6, 1),
            "坏账率_%": round(base_bad_rate * 100, 2),
            "总净收益_$M": round(df["realized_profit"].sum() / 1e6, 2),
            "资产净收益率_ROI_%": round(df["realized_profit"].sum() * 100.0 / df["loan_amnt"].sum(), 2),
        },
        {
            "策略方案": "基准1: 原平台准入策略 (仅放 A-D，拒 E-G)",
            "通过率_%": round(bm_app_rate * 100, 2),
            "放款规模_$M": round(df.loc[bm_abcd_mask, "loan_amnt"].sum() / 1e6, 1),
            "坏账率_%": round(bm_bad_rate * 100, 2),
            "总净收益_$M": round(bm_profit_m, 2),
            "资产净收益率_ROI_%": round(df.loc[bm_abcd_mask, "realized_profit"].sum() * 100.0 / df.loc[bm_abcd_mask, "loan_amnt"].sum(), 2),
        },
        {
            "策略方案": "策略A (推荐): LightGBM 利润最大化模式",
            "通过率_%": opt_row["approval_rate_pct"],
            "放款规模_$M": opt_row["lgb_volume_m"],
            "坏账率_%": opt_row["lgb_bad_rate_pct"],
            "总净收益_$M": opt_row["lgb_profit_m"],
            "资产净收益率_ROI_%": round(opt_row["lgb_profit_m"] * 100.0 / opt_row["lgb_volume_m"], 2),
        },
        {
            "策略方案": "策略B (控风险): 与基准1同通过率",
            "通过率_%": round(bm_app_rate * 100, 2),
            "放款规模_$M": round(ctrl_risk_sub["loan_amnt"].sum() / 1e6, 1),
            "坏账率_%": round(ctrl_risk_sub["target"].mean() * 100, 2),
            "总净收益_$M": round(ctrl_risk_sub["realized_profit"].sum() / 1e6, 2),
            "资产净收益率_ROI_%": round(ctrl_risk_sub["realized_profit"].sum() * 100.0 / ctrl_risk_sub["loan_amnt"].sum(), 2),
        },
        {
            "策略方案": "策略C (扩规模): 与基准1同坏账率",
            "通过率_%": exp_row["approval_rate_pct"],
            "放款规模_$M": exp_row["lgb_volume_m"],
            "坏账率_%": exp_row["lgb_bad_rate_pct"],
            "总净收益_$M": exp_row["lgb_profit_m"],
            "资产净收益率_ROI_%": round(exp_row["lgb_profit_m"] * 100.0 / exp_row["lgb_volume_m"], 2),
        },
        {
            "策略方案": "对照: 白盒评分卡 利润最大化模式",
            "通过率_%": sc_opt_row["approval_rate_pct"],
            "放款规模_$M": round(df_sc_sorted.iloc[:int(round(total_loans * sc_opt_row["approval_rate_pct"] / 100))]["loan_amnt"].sum() / 1e6, 1),
            "坏账率_%": sc_opt_row["sc_bad_rate_pct"],
            "总净收益_$M": sc_opt_row["sc_profit_m"],
            "资产净收益率_ROI_%": round(sc_opt_row["sc_profit_m"] * 100.0 / (df_sc_sorted.iloc[:int(round(total_loans * sc_opt_row["approval_rate_pct"] / 100))]["loan_amnt"].sum() / 1e6), 2),
        },
    ])
    strategy_summary.to_csv(REPORTS_DIR / "strategy_comparison_summary.csv", index=False)
    print("\n=== 2. 核心业务策略收益对比表 (OOT 2015) ===")
    print(strategy_summary.to_string(index=False))

    # =====================================================
    # 3. Swap-in / Swap-out 交叉矩阵（同通过率下对比基准1）
    # =====================================================
    lgb_cutoff_same_app = float(df["lgbm_pd_iso"].quantile(bm_app_rate))
    new_app = df["lgbm_pd_iso"] <= lgb_cutoff_same_app
    old_app = bm_abcd_mask

    swap_rows = []
    for label, m in [
        ("Both Approve (共同通过)", old_app & new_app),
        ("Swap-in (原策略拒 / 新策略捞回)", (~old_app) & new_app),
        ("Swap-out (原策略放 / 新策略拦截)", old_app & (~new_app)),
        ("Both Reject (共同拒绝)", (~old_app) & (~new_app)),
    ]:
        sub = df[m]
        swap_rows.append({
            "象限": label,
            "笔数": len(sub),
            "占比_%": round(len(sub) * 100.0 / total_loans, 2),
            "实际坏账率_%": round(sub["target"].mean() * 100, 2),
            "笔均放款_$": round(sub["loan_amnt"].mean(), 0),
            "净收益贡献_$M": round(sub["realized_profit"].sum() / 1e6, 2),
        })
    swap_df = pd.DataFrame(swap_rows)
    swap_df.to_csv(REPORTS_DIR / "swap_in_out_matrix.csv", index=False)
    print("\n=== 3. Swap-in / Swap-out 交叉矩阵（同通过率对比） ===")
    print(swap_df.to_string(index=False))

    # =====================================================
    # 4. 5 档分层授信与风险定价矩阵
    # =====================================================
    # 基于校准后 PD 分 5 档：极优(<12%), 优质(12-18%), 稳健(18-25%), 次级(25-35%), 高危(>=35%)
    bins = [-0.01, 0.12, 0.18, 0.25, 0.35, 1.01]
    labels = ["T1_极优客群", "T2_优质客群", "T3_稳健客群", "T4_次级慎放", "T5_高危拒绝"]
    actions = ["自动通过 + 提额优价", "自动通过 + 标准定价", "通过 + 风险加价", "限额降额 + 高息/人工复核", "直接拒绝"]
    limit_mult = ["1.2x", "1.0x", "0.8x", "0.5x", "0.0x (拒贷)"]

    df["risk_tier"] = pd.cut(df["lgbm_pd_iso"], bins=bins, labels=labels)
    tier_rows = []
    for t_label, act, mult in zip(labels, actions, limit_mult):
        sub = df[df["risk_tier"] == t_label]
        mean_pd = float(sub["lgbm_pd_iso"].mean())
        actual_br = float(sub["target"].mean())
        avg_p = float(sub["loan_amnt"].mean())
        avg_n = float(sub["term_months"].mean())
        be_apr = solve_breakeven_apr(mean_pd, avg_p, avg_n)
        rec_apr = round(be_apr + 2.0, 2) if pd.notna(be_apr) else np.nan
        tier_rows.append({
            "风险分层": t_label,
            "策略动作": act,
            "额度系数": mult,
            "笔数占比_%": round(len(sub) * 100.0 / total_loans, 2),
            "预测平均PD_%": round(mean_pd * 100, 2),
            "实际坏账率_%": round(actual_br * 100, 2),
            "原平台均价APR_%": round(sub["bm_int_rate"].mean(), 2),
            "盈亏平衡APR_%": be_apr,
            "建议定价APR_%": rec_apr,
            "当前净收益_$M": round(sub["realized_profit"].sum() / 1e6, 2),
        })
    tier_df = pd.DataFrame(tier_rows)
    tier_df.to_csv(REPORTS_DIR / "risk_pricing_matrix.csv", index=False)
    print("\n=== 4. 5 档分层授信与风险定价矩阵 (OOT 2015) ===")
    print(tier_df.to_string(index=False))

    # =====================================================
    # 5. 宏观经济压力测试（基准 / 轻度 / 中度 / 极端衰退）
    # =====================================================
    # 在基准0(全量)、基准1(A-D)、策略A(LightGBM最优利润) 三套策略下对比压力情景
    opt_cutoff_pd = float(opt_row["lgb_pd_cutoff"])
    opt_mask = df["lgbm_pd_iso"] <= opt_cutoff_pd

    scenarios = [
        ("基准情景 (Base)", 1.00, 0.60, 0.050),
        ("轻度衰退 (PD+15%, LGD=65%)", 1.15, 0.65, 0.055),
        ("中度衰退 (PD+25%, LGD=70%)", 1.25, 0.70, 0.060),
        ("极端危机 (PD+40%, LGD=75%)", 1.40, 0.75, 0.065),
    ]
    stress_rows = []
    for s_name, pd_mult, s_lgd, s_fund in scenarios:
        # 基于校准后 PD 乘以压力系数计算期望组合净收益（更平滑科学）
        p = df["loan_amnt"].values.astype(float)
        n = df["term_months"].values.astype(float)
        r = df["bm_int_rate"].values.astype(float) / 100.0
        pd_stressed = np.clip(df["lgbm_pd_iso"].values * pd_mult, 0.0, 0.99)
        rev = amortized_total_interest(p, r, n)
        orig_fee = p * ORIGINATION_FEE_RATE
        fc = amortized_total_interest(p, np.full_like(r, s_fund), n)
        exp_profit = (1.0 - pd_stressed) * (rev - fc) + orig_fee - pd_stressed * s_lgd * p - ACQ_COST_PER_LOAN

        stress_rows.append({
            "压力情景": s_name,
            "全量放款净收益_$M": round(exp_profit.sum() / 1e6, 2),
            "原平台A-D策略净收益_$M": round(exp_profit[bm_abcd_mask].sum() / 1e6, 2),
            "新策略(LightGBM最优)净收益_$M": round(exp_profit[opt_mask].sum() / 1e6, 2),
        })
    stress_df = pd.DataFrame(stress_rows)
    stress_df.to_csv(REPORTS_DIR / "macro_stress_test.csv", index=False)
    print("\n=== 5. 宏观经济压力测试 (预期组合净收益 $M) ===")
    print(stress_df.to_string(index=False))

    # =====================================================
    # 6. 生成 3 张高质感策略决策图表
    # =====================================================
    # 图 5: Cut-off 权衡曲线（通过率 vs 净收益 & 坏账率）
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ax = axes[0]
    ax.plot(curve_df["approval_rate_pct"], curve_df["lgb_profit_m"], color="#2E7D32", linewidth=2.5, label="LightGBM (校准) 净收益")
    ax.plot(curve_df["approval_rate_pct"], curve_df["sc_profit_m"], color="#4C78A8", linestyle="--", linewidth=2, label="White-box 评分卡净收益")
    ax.scatter([opt_row["approval_rate_pct"]], [opt_row["lgb_profit_m"]], color="#E45756", s=80, zorder=5,
               label=f"最优 Cut-off (通过率 {opt_row['approval_rate_pct']}%, 净赚 ${opt_row['lgb_profit_m']}M)")
    ax.scatter([bm_app_rate * 100], [bm_profit_m], color="#F58518", marker="^", s=90, zorder=5,
               label=f"基准1 原平台A-D (通过率 {bm_app_rate*100:.1f}%, ${bm_profit_m:.1f}M)")
    ax.axhline(0, color="gray", linestyle=":", alpha=0.7)
    ax.set_title("Cut-off 利润寻优曲线：通过率 vs 组合净收益 (OOT 2015)")
    ax.set_xlabel("通过率 (%)")
    ax.set_ylabel("总净收益 ($ Million)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(curve_df["approval_rate_pct"], curve_df["lgb_bad_rate_pct"], color="#E45756", linewidth=2.5, label="LightGBM 坏账率")
    ax.plot(curve_df["approval_rate_pct"], curve_df["sc_bad_rate_pct"], color="#F58518", linestyle="--", linewidth=2, label="White-box 评分卡坏账率")
    ax.axhline(bm_bad_rate * 100, color="#4C78A8", linestyle=":", linewidth=1.8, label=f"基准1 原平台A-D 坏账率 ({bm_bad_rate*100:.2f}%)")
    ax.set_title("通过率 - 坏账率权衡曲线 (Approval vs Bad Rate)")
    ax.set_xlabel("通过率 (%)")
    ax.set_ylabel("组合坏账率 (%)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_cutoff_profit_curve.png", dpi=150)
    plt.close()

    # 图 6: Swap-in/out 对比 + 5 档风险定价对比
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ax = axes[0]
    swap_colors = ["#54A24B", "#4C78A8", "#F58518", "#E45756"]
    bars = ax.bar(range(len(swap_df)), swap_df["实际坏账率_%"], color=swap_colors, alpha=0.88)
    ax.set_xticks(range(len(swap_df)))
    ax.set_xticklabels(["共同通过", "Swap-in\n(新策略捞回)", "Swap-out\n(新策略拦截)", "共同拒绝"], fontsize=9.5)
    for b, v in zip(bars, swap_df["实际坏账率_%"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_title("Swap-in / Swap-out 交叉分析（同通过率 89.2%）")
    ax.set_ylabel("实际坏账率 (%)")
    ax.set_ylim(0, swap_df["实际坏账率_%"].max() + 8)

    ax = axes[1]
    x = np.arange(len(tier_df))
    w = 0.35
    ax.bar(x - w / 2, tier_df["原平台均价APR_%"], w, color="#4C78A8", label="原平台实际均价 APR (%)")
    ax.bar(x + w / 2, tier_df["盈亏平衡APR_%"].fillna(0), w, color="#E45756", alpha=0.85, label="模型测算盈亏平衡 APR (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(["T1 极优", "T2 优质", "T3 稳健", "T4 次级", "T5 高危"], fontsize=9.5)
    ax.set_title("5 档风险分层：原平台定价 vs 盈亏平衡线")
    ax.set_ylabel("年化利率 APR (%)")
    ax.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_swap_and_pricing_matrix.png", dpi=150)
    plt.close()

    # 图 7: 宏观经济压力测试
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(stress_df))
    w = 0.25
    ax.bar(x - w, stress_df["全量放款净收益_$M"], w, color="#B0BEC5", label="基准0: 全量放款 (A-G)")
    ax.bar(x, stress_df["原平台A-D策略净收益_$M"], w, color="#F58518", label="基准1: 原平台 A-D 策略")
    ax.bar(x + w, stress_df["新策略(LightGBM最优)净收益_$M"], w, color="#2E7D32", label="新策略: LightGBM 利润最优策略")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(stress_df["压力情景"], fontsize=9.5)
    ax.set_title("宏观经济压力测试：不同衰退情景下的预期组合净收益对比")
    ax.set_ylabel("预期净收益 ($ Million)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_macro_stress_test.png", dpi=150)
    plt.close()
    print(f"\n阶段三全部策略表与图表已保存至 {REPORTS_DIR}")


if __name__ == "__main__":
    main()
