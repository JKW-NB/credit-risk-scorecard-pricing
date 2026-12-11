"""
阶段二（Part 1）：执行 SQL 构建无泄露特征宽表并导出 Parquet
"""
from pathlib import Path
import duckdb

PROJECT_DIR = Path(r"D:\Projects\金融风控\01_credit_risk_lending_club")
CSV_PATH = PROJECT_DIR / "data" / "raw" / "lending_club_loan_two.csv"
SQL_PATH = PROJECT_DIR / "sql" / "02_build_feature_mart.sql"
OUT_PARQUET = PROJECT_DIR / "data" / "processed" / "feature_mart.parquet"


def main():
    sql = SQL_PATH.read_text(encoding="utf-8").replace("{csv_path}", str(CSV_PATH).replace("\\", "/"))
    con = duckdb.connect()
    df = con.execute(sql).df()
    df.to_parquet(OUT_PARQUET, index=False)

    print(f"特征宽表已生成: {OUT_PARQUET} (shape={df.shape})")
    summary = (
        df.groupby("split", observed=False)
        .agg(
            cnt=("target", "count"),
            bad_cnt=("target", "sum"),
            bad_rate_pct=("target", lambda s: round(s.mean() * 100, 2)),
            min_ym=("issue_ym", "min"),
            max_ym=("issue_ym", "max"),
        )
        .reindex(["train", "val", "oot"])
    )
    print("\n=== 数据集切分汇总 ===")
    print(summary.to_string())


if __name__ == "__main__":
    main()
