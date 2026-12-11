"""
阶段一：Lending Club 数据盘点与资产质量诊断（基于 DuckDB SQL）
"""
from pathlib import Path
import duckdb
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

PROJECT_DIR = Path(r"D:\Projects\金融风控\01_credit_risk_lending_club")
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FIG_DIR = PROJECT_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def find_main_csv() -> Path:
    for name in ["lending_club_loan_two.csv", "accepted_2007_to_2018Q4.csv.gz", "accepted_2007_to_2018Q4.csv"]:
        p = RAW_DIR / name
        if p.exists() and p.stat().st_size > 10 * 1024 * 1024:
            return p
    raise FileNotFoundError(f"未在 {RAW_DIR} 找到完整的 Lending Club 数据文件")


def main():
    csv_file = find_main_csv()
    print(f"使用数据文件: {csv_file.name} ({csv_file.stat().st_size / 1024 / 1024:.2f} MB)")

    con = duckdb.connect()
    csv_path = str(csv_file).replace("\\", "/")

    # 0. 字段与总行数检查
    cols_df = con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{csv_path}', ignore_errors=true)").df()
    print(f"\n=== 0. 字段概览（共 {len(cols_df)} 列） ===")
    print(", ".join(cols_df["column_name"].tolist()))

    # 1. 贷款状态分布
    print("\n=== 1. 总量与贷款状态分布 ===")
    status_df = con.execute(f"""
        SELECT
            loan_status,
            COUNT(*) AS cnt,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS pct
        FROM read_csv_auto('{csv_path}', ignore_errors=true)
        WHERE loan_status IS NOT NULL
        GROUP BY loan_status
        ORDER BY cnt DESC
    """).df()
    print(status_df.to_string(index=False))

    # 2. 按放款年份盘点：放款规模、坏账率、平均利率、平均借款额
    print("\n=== 2. 按放款年份资产质量演变 ===")
    yearly_df = con.execute(f"""
        WITH base AS (
            SELECT
                CAST(RIGHT(issue_d, 4) AS INTEGER) AS issue_year,
                TRY_CAST(loan_amnt AS DOUBLE) AS loan_amnt,
                TRY_CAST(int_rate AS DOUBLE) AS int_rate,
                loan_status
            FROM read_csv_auto('{csv_path}', ignore_errors=true)
            WHERE issue_d IS NOT NULL AND LENGTH(issue_d) >= 4
        )
        SELECT
            issue_year,
            COUNT(*) AS total_loans,
            ROUND(SUM(loan_amnt) / 1e6, 1) AS total_amnt_m,
            ROUND(AVG(loan_amnt), 0) AS avg_loan_amnt,
            ROUND(AVG(int_rate), 2) AS avg_int_rate,
            SUM(CASE WHEN loan_status IN ('Charged Off', 'Default') THEN 1 ELSE 0 END) AS bad_cnt,
            ROUND(
                SUM(CASE WHEN loan_status IN ('Charged Off', 'Default') THEN 1 ELSE 0 END) * 100.0 / COUNT(*),
                2
            ) AS bad_rate_pct
        FROM base
        WHERE issue_year BETWEEN 2007 AND 2018
        GROUP BY issue_year
        ORDER BY issue_year
    """).df()
    print(yearly_df.to_string(index=False))

    # 3. 按信用等级 (Grade) 拆解风险与定价
    print("\n=== 3. 按信用等级 (Grade) 风险与定价分布 ===")
    grade_df = con.execute(f"""
        SELECT
            grade,
            COUNT(*) AS cnt,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS pct,
            ROUND(AVG(TRY_CAST(int_rate AS DOUBLE)), 2) AS avg_int_rate,
            ROUND(AVG(TRY_CAST(loan_amnt AS DOUBLE)), 0) AS avg_loan_amnt,
            ROUND(SUM(CASE WHEN loan_status IN ('Charged Off', 'Default') THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS bad_rate_pct
        FROM read_csv_auto('{csv_path}', ignore_errors=true)
        WHERE grade IS NOT NULL
        GROUP BY grade
        ORDER BY grade
    """).df()
    print(grade_df.to_string(index=False))

    # 4. 按借款期限 (Term) & 贷款用途 (Purpose) Top 8
    print("\n=== 4. 按借款期限 (Term) 风险分布 ===")
    term_df = con.execute(f"""
        SELECT
            TRIM(term) AS term,
            COUNT(*) AS cnt,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS pct,
            ROUND(AVG(TRY_CAST(int_rate AS DOUBLE)), 2) AS avg_int_rate,
            ROUND(SUM(CASE WHEN loan_status IN ('Charged Off', 'Default') THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS bad_rate_pct
        FROM read_csv_auto('{csv_path}', ignore_errors=true)
        GROUP BY TRIM(term)
        ORDER BY term
    """).df()
    print(term_df.to_string(index=False))

    print("\n=== 5. 按贷款用途 (Purpose Top 8) 风险分布 ===")
    purpose_df = con.execute(f"""
        SELECT
            purpose,
            COUNT(*) AS cnt,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS pct,
            ROUND(AVG(TRY_CAST(int_rate AS DOUBLE)), 2) AS avg_int_rate,
            ROUND(SUM(CASE WHEN loan_status IN ('Charged Off', 'Default') THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS bad_rate_pct
        FROM read_csv_auto('{csv_path}', ignore_errors=true)
        GROUP BY purpose
        ORDER BY cnt DESC
        LIMIT 8
    """).df()
    print(purpose_df.to_string(index=False))

    # 6. 字段缺失率盘点
    print("\n=== 6. 存在缺失值的字段 ===")
    total_rows = int(status_df["cnt"].sum())
    null_checks = ", ".join([f"SUM(CASE WHEN \"{c}\" IS NULL THEN 1 ELSE 0 END) AS \"{c}\"" for c in cols_df["column_name"]])
    null_row = con.execute(f"SELECT {null_checks} FROM read_csv_auto('{csv_path}', ignore_errors=true)").df().iloc[0]
    null_df = pd.DataFrame({
        "column": null_row.index,
        "null_cnt": null_row.values,
        "null_pct": (null_row.values * 100.0 / total_rows).round(2)
    })
    null_df = null_df[null_df["null_cnt"] > 0].sort_values("null_pct", ascending=False)
    print(null_df.to_string(index=False))

    # 7. 生成资产质量概览图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax1 = axes[0]
    ax1.bar(yearly_df["issue_year"], yearly_df["total_loans"] / 1000, color="#4C78A8", alpha=0.82, label="放款笔数 (千笔)")
    ax1.set_xlabel("放款年份")
    ax1.set_ylabel("放款笔数 (千笔)", color="#4C78A8")
    ax1.set_title("Lending Club 年度放款规模与坏账率演变")
    ax1_r = ax1.twinx()
    ax1_r.plot(yearly_df["issue_year"], yearly_df["bad_rate_pct"], color="#E45756", marker="o", linewidth=2, label="坏账率 (%)")
    ax1_r.set_ylabel("坏账率 (%)", color="#E45756")

    ax2 = axes[1]
    ax2.bar(grade_df["grade"], grade_df["bad_rate_pct"], color="#F58518", alpha=0.85, label="坏账率 (%)")
    ax2.set_xlabel("Lending Club 信用等级 (Grade)")
    ax2.set_ylabel("坏账率 (%)", color="#F58518")
    ax2.set_title("各信用等级坏账率 vs 平均利率")
    ax2_r = ax2.twinx()
    ax2_r.plot(grade_df["grade"], grade_df["avg_int_rate"], color="#2E7D32", marker="s", linewidth=2, label="平均利率 (%)")
    ax2_r.set_ylabel("平均利率 (%)", color="#2E7D32")

    plt.tight_layout()
    fig_path = FIG_DIR / "01_asset_quality_overview.png"
    plt.savefig(fig_path, dpi=150)
    print(f"\n图表已保存至: {fig_path}")

    yearly_df.to_csv(PROCESSED_DIR / "audit_yearly.csv", index=False)
    grade_df.to_csv(PROCESSED_DIR / "audit_grade.csv", index=False)
    term_df.to_csv(PROCESSED_DIR / "audit_term.csv", index=False)
    purpose_df.to_csv(PROCESSED_DIR / "audit_purpose.csv", index=False)


if __name__ == "__main__":
    main()
