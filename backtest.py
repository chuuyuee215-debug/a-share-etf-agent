import os
import numpy as np
import pandas as pd


def load_etf_data(data_dir: str = "data") -> dict[str, pd.DataFrame]:
    """读取 data 目录下所有 ETF 的 CSV 行情数据"""
    etf_dfs = {}
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"找不到数据目录: {data_dir}")

    for fname in sorted(os.listdir(data_dir)):
        if fname.endswith(".csv"):
            code = fname[:-4]
            fpath = os.path.join(data_dir, fname)
            df = pd.read_csv(fpath)
            df["date"] = pd.to_datetime(df["date"])
            df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
            df["close"] = pd.to_numeric(df["close"], errors="coerce")
            df = df.dropna(subset=["close"]).reset_index(drop=True)
            if len(df) > 30:
                etf_dfs[code] = df

    if not etf_dfs:
        raise ValueError(f"{data_dir} 目录下没有可用的 ETF CSV 数据")
    return etf_dfs


def run_etf_rotation_backtest(
    etf_dfs: dict[str, pd.DataFrame],
    lookback_days: int = 20,
    rebalance_days: int = 10,
    top_k: int = 1,
    use_ma_filter: bool = True,
    ma_days: int = 60,
    fee_rate: float = 0.0003,
    benchmark_code: str = "510300",
) -> dict:
    """
    简单的 ETF 动量轮动回测（日频）：
    - 在 t 日收盘后计算过去 lookback_days 收益率（动量）与 ma_days 均线
    - 若开启均线过滤，仅允许 close > MA(ma_days) 的标的入选；若无符合条件标的，则空仓持有现金
    - 每隔 rebalance_days 个交易日更新目标权重，在 t+1 日收益上生效，扣减调仓手续费
    """
    # 对齐所有 ETF 的收盘价时间轴
    close_df = pd.DataFrame({code: df.set_index("date")["close"] for code, df in etf_dfs.items()}).sort_index()
    close_df = close_df.ffill()  # 少量停牌/错位日用前一日收盘价对齐

    # 统一从所有标的都已有数据的日期开始，避免早期缺失导致偏误
    first_valid_idx = close_df.apply(lambda s: s.first_valid_index()).max()
    close_df = close_df.loc[first_valid_idx:].copy()
    close_df = close_df.dropna(how="all")

    if len(close_df) <= max(lookback_days, ma_days) + 5:
        raise ValueError("有效回测交易日太少，请调小 lookback_days 或 ma_days")

    dates = close_df.index
    codes = list(close_df.columns)
    n_days = len(dates)

    # 计算动量（过去 lookback_days 涨跌幅）与均线
    momentum = close_df.pct_change(periods=lookback_days)
    ma_series = close_df.rolling(window=ma_days).mean()

    # 目标仓位矩阵（行：日期，列：标的；未选中的部分资金留作现金，权重为 0）
    target_weights = pd.DataFrame(0.0, index=dates, columns=codes)
    current_w = pd.Series(0.0, index=codes)

    start_idx = max(lookback_days, ma_days if use_ma_filter else 1)
    for i in range(start_idx, n_days):
        if (i - start_idx) % rebalance_days == 0:
            mom_today = momentum.iloc[i].dropna()
            eligible = []
            for c in mom_today.index:
                m_val = mom_today[c]
                if np.isnan(m_val) or m_val <= 0:
                    continue
                if use_ma_filter:
                    ma_val = ma_series.iloc[i][c]
                    if np.isnan(ma_val) or close_df.iloc[i][c] <= ma_val:
                        continue
                eligible.append((c, m_val))

            # 按动量从高到低排序，选前 top_k 只等权配置
            eligible.sort(key=lambda x: x[1], reverse=True)
            selected = [c for c, _ in eligible[:top_k]]

            new_w = pd.Series(0.0, index=codes)
            if selected:
                w_each = 1.0 / len(selected)
                for c in selected:
                    new_w[c] = w_each
            current_w = new_w

        target_weights.iloc[i] = current_w

    # 信号在 t 日收盘形成，于 t+1 日取得日收益率（避免未来函数）
    asset_returns = close_df.pct_change().fillna(0.0)
    applied_weights = target_weights.shift(1).fillna(0.0)

    # 换手率按仓位变化绝对值的一半估算，扣减手续费
    turnover = (applied_weights - applied_weights.shift(1).fillna(0.0)).abs().sum(axis=1) / 2.0
    costs = turnover * fee_rate

    gross_ret = (applied_weights * asset_returns).sum(axis=1)
    net_ret = gross_ret - costs

    # 净值曲线（起点 1.0）
    nav = (1.0 + net_ret).cumprod()
    nav.iloc[0] = 1.0

    # 基准净值
    if benchmark_code in close_df.columns:
        bench_ret = close_df[benchmark_code].pct_change().fillna(0.0)
        bench_nav = (1.0 + bench_ret).cumprod()
        bench_nav.iloc[0] = 1.0
    else:
        bench_nav = pd.Series(1.0, index=dates)

    # 计算核心绩效指标
    total_return = nav.iloc[-1] - 1.0
    bench_total_return = bench_nav.iloc[-1] - 1.0
    excess_return = total_return - bench_total_return

    years = max(n_days / 252.0, 1e-6)
    ann_return = (nav.iloc[-1] ** (1.0 / years)) - 1.0
    bench_ann_return = (bench_nav.iloc[-1] ** (1.0 / years)) - 1.0

    ann_vol = net_ret.std() * np.sqrt(252.0)
    sharpe = (ann_return - 0.02) / ann_vol if ann_vol > 1e-9 else 0.0  # 假设无风险利率 2%

    rolling_max = nav.cummax()
    drawdown = nav / rolling_max - 1.0
    max_drawdown = drawdown.min()

    # 胜率与总换手次数
    active_days = net_ret[net_ret != 0]
    win_rate = (active_days > 0).mean() if len(active_days) > 0 else 0.0
    rebalance_events = int((turnover > 1e-6).sum())

    metrics = {
        "标的池": ", ".join(codes),
        "回测区间": f"{dates[0].strftime('%Y-%m-%d')} ~ {dates[-1].strftime('%Y-%m-%d')}",
        "交易日天数": int(n_days),
        "累计收益率": round(float(total_return), 4),
        "基准累计收益率": round(float(bench_total_return), 4),
        "超额收益率": round(float(excess_return), 4),
        "年化收益率": round(float(ann_return), 4),
        "基准年化收益率": round(float(bench_ann_return), 4),
        "年化波动率": round(float(ann_vol), 4),
        "夏普比率(Rf=2%)": round(float(sharpe), 4),
        "最大回撤": round(float(max_drawdown), 4),
        "日胜率(非零日)": round(float(win_rate), 4),
        "调仓触发天数": rebalance_events,
        "累计单边换手率": round(float(turnover.sum()), 2),
        "参数配置": {
            "lookback_days": lookback_days,
            "rebalance_days": rebalance_days,
            "top_k": top_k,
            "use_ma_filter": use_ma_filter,
            "ma_days": ma_days,
            "fee_rate": fee_rate,
        },
    }

    return {
        "metrics": metrics,
        "nav": nav,
        "bench_nav": bench_nav,
        "drawdown": drawdown,
        "target_weights": target_weights,
    }


def main():
    etf_dfs = load_etf_data("data")
    result = run_etf_rotation_backtest(
        etf_dfs=etf_dfs,
        lookback_days=20,
        rebalance_days=10,
        top_k=1,
        use_ma_filter=True,
        ma_days=60,
        fee_rate=0.0003,
        benchmark_code="510300",
    )

    print("=== ETF 轮动回测结果 ===")
    for k, v in result["metrics"].items():
        if k != "参数配置":
            if isinstance(v, float) and "比率" not in k and "换手率" not in k:
                print(f"{k}: {v * 100:.2f}%")
            else:
                print(f"{k}: {v}")
    print("参数配置:", result["metrics"]["参数配置"])


if __name__ == "__main__":
    main()