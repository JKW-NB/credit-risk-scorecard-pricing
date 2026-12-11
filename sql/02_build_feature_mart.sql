-- 阶段二：构建无泄露贷前特征宽表（2012-2015 成熟样本）
-- 严格遵守业务合规边界：
--   1. 剔除 2007-2011 早期极小样本与 2016 右删失截断样本
--   2. grade / sub_grade / int_rate / installment 仅保留为 benchmark 元数据，严禁入模（防止循环论证与利率隐式泄露）

WITH parsed AS (
    SELECT
        -- 目标变量
        CASE WHEN loan_status IN ('Charged Off', 'Default') THEN 1 ELSE 0 END AS target,

        -- 时间维度（用于严格 OOT 切分）
        issue_d,
        CAST(RIGHT(issue_d, 4) AS INTEGER) AS issue_year,
        STRPTIME(issue_d, '%b-%Y') AS issue_date,
        STRPTIME(earliest_cr_line, '%b-%Y') AS earliest_cr_date,

        -- Benchmark 元数据（不入模，仅用于阶段三 Swap-in/out 与收益测算）
        grade AS bm_grade,
        sub_grade AS bm_sub_grade,
        TRY_CAST(int_rate AS DOUBLE) AS bm_int_rate,
        TRY_CAST(installment AS DOUBLE) AS bm_installment,

        -- 原始申请与征信特征（100% 贷前可得）
        TRY_CAST(loan_amnt AS DOUBLE) AS loan_amnt,
        CASE WHEN TRIM(term) = '60 months' THEN 60 ELSE 36 END AS term_months,
        TRY_CAST(annual_inc AS DOUBLE) AS annual_inc,
        TRY_CAST(dti AS DOUBLE) AS dti,
        TRY_CAST(open_acc AS DOUBLE) AS open_acc,
        TRY_CAST(pub_rec AS DOUBLE) AS pub_rec,
        TRY_CAST(revol_bal AS DOUBLE) AS revol_bal,
        TRY_CAST(revol_util AS DOUBLE) AS revol_util,
        TRY_CAST(total_acc AS DOUBLE) AS total_acc,
        TRY_CAST(mort_acc AS DOUBLE) AS mort_acc,
        TRY_CAST(pub_rec_bankruptcies AS DOUBLE) AS pub_rec_bankruptcies,

        -- 工作年限数值化
        CASE
            WHEN emp_length IS NULL THEN NULL
            WHEN emp_length = '< 1 year' THEN 0.5
            WHEN emp_length = '10+ years' THEN 10.0
            ELSE TRY_CAST(REGEXP_EXTRACT(emp_length, '([0-9]+)', 1) AS DOUBLE)
        END AS emp_length_num,

        -- 类别特征
        CASE
            WHEN home_ownership IN ('MORTGAGE', 'RENT', 'OWN') THEN home_ownership
            ELSE 'OTHER'
        END AS home_ownership,
        verification_status,
        purpose,
        initial_list_status,
        application_type,

        -- 从地址提取州与邮编前缀（地域风险特征）
        REGEXP_EXTRACT(address, ' ([A-Z]{2}) [0-9]{5}', 1) AS addr_state,
        REGEXP_EXTRACT(address, ' ([0-9]{5})$', 1) AS zip_code
    FROM read_csv_auto('{csv_path}', ignore_errors=true)
    WHERE issue_d IS NOT NULL
      AND CAST(RIGHT(issue_d, 4) AS INTEGER) BETWEEN 2012 AND 2015
      AND loan_status IN ('Fully Paid', 'Charged Off', 'Default')
)
SELECT
    -- 数据集切分标签（严格按时间防穿越）
    CASE
        WHEN issue_year IN (2012, 2013) OR (issue_year = 2014 AND MONTH(issue_date) <= 6) THEN 'train'
        WHEN issue_year = 2014 AND MONTH(issue_date) > 6 THEN 'val'
        ELSE 'oot'
    END AS split,
    target,
    issue_year,
    STRFTIME(issue_date, '%Y-%m') AS issue_ym,

    -- Benchmark 字段
    bm_grade,
    bm_sub_grade,
    bm_int_rate,
    bm_installment,

    -- 基础特征
    loan_amnt,
    term_months,
    annual_inc,
    LEAST(GREATEST(dti, 0), 60) AS dti,
    open_acc,
    pub_rec,
    revol_bal,
    LEAST(GREATEST(revol_util, 0), 150) AS revol_util,
    total_acc,
    mort_acc,
    CASE WHEN mort_acc IS NULL THEN 1 ELSE 0 END AS mort_acc_missing,
    pub_rec_bankruptcies,
    emp_length_num,
    home_ownership,
    verification_status,
    purpose,
    initial_list_status,
    application_type,
    addr_state,
    LEFT(zip_code, 3) AS zip3,

    -- 风控业务衍生特征（无利率泄露）
    DATEDIFF('month', earliest_cr_date, issue_date) AS credit_history_months,
    ROUND(loan_amnt / NULLIF(annual_inc, 0), 4) AS loan_to_income,
    ROUND((loan_amnt / term_months) / NULLIF(annual_inc / 12.0, 0), 4) AS principal_to_monthly_inc,
    ROUND(revol_bal / NULLIF(annual_inc, 0), 4) AS revol_bal_to_inc,
    ROUND(open_acc / NULLIF(total_acc, 0), 4) AS open_to_total_acc,
    GREATEST(total_acc - open_acc, 0) AS closed_acc,
    ROUND(revol_bal / NULLIF(open_acc, 0), 2) AS avg_revol_bal_per_acc,
    CASE WHEN pub_rec > 0 THEN 1 ELSE 0 END AS has_pub_rec,
    CASE WHEN pub_rec_bankruptcies > 0 THEN 1 ELSE 0 END AS has_bankruptcy,
    CASE WHEN mort_acc > 0 THEN 1 ELSE 0 END AS has_mort_acc
FROM parsed
