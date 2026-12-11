# 消费信贷贷前风控策略、机器学习评分卡与风险定价全链路项目

基于 Lending Club 真实信贷数据，构建**“SQL 数仓取数 → 资产质量诊断 → 评分卡与树模型双轨建模 → 概率校准与拒绝推断 → 准入策略/风险定价/收益测算 → 交互式决策模拟器”**全链路业务风控项目。

## 目录结构

```text
01_credit_risk_lending_club/
├── data/
│   ├── raw/          # 原始 Kaggle Lending Club CSV 文件放置处
│   └── processed/    # 清洗后的 Parquet / DuckDB 数仓文件
├── sql/              # DuckDB SQL 取数、宽表构建与资产监控脚本
├── src/              # 模块化 Python 代码（特征工程、评分卡、ML建模、策略收益测算）
├── notebooks/        # 分阶段探索与实验记录
├── reports/          # 业务分析报告与核心图表输出
│   └── figures/
├── app/              # Streamlit 交互式风控策略与利润模拟器
└── pyproject.toml    # uv / Python 依赖配置
```

## 项目推进路线与核心拍板节点

1. **阶段一：数据导入与资产质量诊断（SQL + 业务视角）**
   - 拍板点 1：好坏样本定义（Bad Definition）、灰样本处理、Train / Test / OOT 时间切分窗口
2. **阶段二：风险特征工程与双轨 ML 建模**
   - 白盒模型：最优单调分箱 + WOE/IV + 逻辑回归标准评分卡（300~850 分）
   - 黑盒模型：LightGBM + SHAP（输出全局重要性 & 单样本 Top 3 拒贷 Reason Code）
   - 进阶风控 ML：概率校准（Calibration）、OOT 跨时间稳定性（KS / PSI / CSI）、拒绝推断（Reject Inference）对比实验
3. **阶段三：业务策略落地与商业收益测算**
   - 拍板点 2：风险偏好选择（保规模 vs 控风险 vs 利润最大化）
   - 拍板点 3：资金成本、获客成本、坏账回收率假设
   - 核心产出：硬拒绝规则表、Cut-off 寻优曲线、Swap-in / Swap-out 矩阵、5 档分层授信与风险定价矩阵、宏观压力测试
4. **阶段四：上线监控预案与作品集封装**
   - 产出《贷前风控策略升级评审报告》+ Streamlit 交互式策略模拟器
