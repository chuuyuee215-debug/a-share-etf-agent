import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager

def init_cjk_font():
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    for p in candidates:
        path = Path(p)
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            prop = font_manager.FontProperties(fname=str(path))
            name = prop.get_name()
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name

    # 兜底：从已扫描字体里找 CJK
    for f in font_manager.fontManager.ttflist:
        if any(k in (f.name or "").lower() for k in ("noto cjk", "noto sans cjk", "wenquanyi", "droid sans fallback")):
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [f.name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return f.name

    plt.rcParams["axes.unicode_minus"] = False
    return None

from agents import run_multi_agent_cycle
from backtest import load_etf_data, run_etf_rotation_backtest

# 解决 matplotlib 中文显示乱码的常见设置
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="A股 ETF 轮动 AI Agent 量化平台", layout="wide")
st.title("A股 ETF 轮动策略 × 多 Agent 量化投研平台")
st.caption("核心原则：确定性 Python 负责回测与风控计算，多 Agent 负责策略诊断、参数建议与投研简报。")

# 1. 加载本地数据
try:
    etf_dfs = load_etf_data("data")
except Exception as e:
    st.error(f"加载 data 目录数据失败：{e}")
    st.stop()

available_codes = sorted(etf_dfs.keys())
st.sidebar.header("回测与策略参数设置")

benchmark_code = st.sidebar.selectbox(
    "选择基准 ETF",
    options=available_codes,
    index=available_codes.index("510300") if "510300" in available_codes else 0,
)
lookback_days = st.sidebar.slider("动量回看窗口（交易日）", min_value=5, max_value=60, value=20, step=5)
rebalance_days = st.sidebar.slider("调仓周期（交易日）", min_value=1, max_value=30, value=10, step=1)
top_k = st.sidebar.slider("每次入选标的数（top_k）", min_value=1, max_value=max(1, len(available_codes)), value=1, step=1)
use_ma_filter = st.sidebar.checkbox("启用均线趋势过滤", value=True)
ma_days = st.sidebar.slider("均线周期（MA）", min_value=10, max_value=120, value=60, step=5)
fee_rate = st.sidebar.number_input("单边交易费率", min_value=0.0, max_value=0.01, value=0.0003, step=0.0001, format="%.4f")

params = {
    "lookback_days": lookback_days,
    "rebalance_days": rebalance_days,
    "top_k": top_k,
    "use_ma_filter": use_ma_filter,
    "ma_days": ma_days,
    "fee_rate": fee_rate,
    "benchmark_code": benchmark_code,
}

mode = st.radio("运行模式", ["单轮策略回测", "多 Agent 会诊与调参复测"], horizontal=True)

if st.button("开始运行", type="primary"):
    if mode == "单轮策略回测":
        res = run_etf_rotation_backtest(etf_dfs=etf_dfs, **params)
        m = res["metrics"]

        st.subheader("一、 核心绩效指标")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("累计收益率", f"{m['累计收益率'] * 100:.2f}%", f"超额 {m['超额收益率'] * 100:.2f}%")
        c2.metric("基准收益率", f"{m['基准累计收益率'] * 100:.2f}%")
        c3.metric("年化收益率", f"{m['年化收益率'] * 100:.2f}%")
        c4.metric("最大回撤", f"{m['最大回撤'] * 100:.2f}%")
        c5.metric("夏普比率(Rf=2%)", f"{m['夏普比率(Rf=2%)']:.3f}")

        st.caption(
            f"标的池：{m['标的池']}｜区间：{m['回测区间']}｜"
            f"年化波动率：{m['年化波动率'] * 100:.2f}%｜累计单边换手：{m['累计单边换手率']}"
        )

        st.subheader("二、 净值曲线与回撤分析")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
        ax1.plot(res["nav"].index, res["nav"].values, label="ETF 轮动策略", linewidth=1.8)
        ax1.plot(res["bench_nav"].index, res["bench_nav"].values, label=f"基准 ({benchmark_code})", linewidth=1.4, linestyle="--")
        ax1.set_title("累计净值对比曲线")
        ax1.set_ylabel("净值（初始=1.0）")
        ax1.legend(loc="best")
        ax1.grid(True, alpha=0.3)

        ax2.fill_between(res["drawdown"].index, res["drawdown"].values * 100, 0, color="crimson", alpha=0.35)
        ax2.set_title("策略动态回撤（%）")
        ax2.set_ylabel("回撤 %")
        ax2.set_xlabel("日期")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig)

    else:
        out = run_multi_agent_cycle(etf_dfs=etf_dfs, current_params=params)
        m1 = out["round1_metrics"]
        m2 = out["round2_metrics"]

        st.subheader("一、 多 Agent 会诊报告")

        st.markdown(f"#### {out['researcher']['role']}")
        st.write(out["researcher"]["thesis"])
        st.json(out["researcher"]["proposed_params"])

        st.markdown(f"#### {out['risk']['role']}（{out['risk']['risk_level']}）")
        for w in out["risk"]["warnings"]:
            st.warning(w)

        st.markdown(f"#### {out['cio']['role']} 最终决策")
        st.code(out["cio"]["brief"], language="text")

        st.subheader("二、 第一轮 vs 第二轮（Agent 调参后）对比")
        comp_df = pd.DataFrame({
            "指标": ["累计收益率", "基准累计收益率", "超额收益率", "年化收益率", "年化波动率", "夏普比率(Rf=2%)", "最大回撤", "累计单边换手率"],
            "第一轮（初始参数）": [
                f"{m1['累计收益率'] * 100:.2f}%",
                f"{m1['基准累计收益率'] * 100:.2f}%",
                f"{m1['超额收益率'] * 100:.2f}%",
                f"{m1['年化收益率'] * 100:.2f}%",
                f"{m1['年化波动率'] * 100:.2f}%",
                f"{m1['夏普比率(Rf=2%)']:.4f}",
                f"{m1['最大回撤'] * 100:.2f}%",
                str(m1["累计单边换手率"]),
            ],
            "第二轮（Agent 调参后）": [
                f"{m2['累计收益率'] * 100:.2f}%",
                f"{m2['基准累计收益率'] * 100:.2f}%",
                f"{m2['超额收益率'] * 100:.2f}%",
                f"{m2['年化收益率'] * 100:.2f}%",
                f"{m2['年化波动率'] * 100:.2f}%",
                f"{m2['夏普比率(Rf=2%)']:.4f}",
                f"{m2['最大回撤'] * 100:.2f}%",
                str(m2["累计单边换手率"]),
            ],
        })
        st.table(comp_df)

        r2 = out["round2_result"]
        st.subheader("三、 调参后净值与回撤曲线")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
        ax1.plot(r2["nav"].index, r2["nav"].values, label="Agent 调参后策略", linewidth=1.8)
        ax1.plot(r2["bench_nav"].index, r2["bench_nav"].values, label=f"基准 ({benchmark_code})", linewidth=1.4, linestyle="--")
        ax1.set_title("第二轮累计净值对比曲线")
        ax1.set_ylabel("净值（初始=1.0）")
        ax1.legend(loc="best")
        ax1.grid(True, alpha=0.3)

        ax2.fill_between(r2["drawdown"].index, r2["drawdown"].values * 100, 0, color="crimson", alpha=0.35)
        ax2.set_title("第二轮动态回撤（%）")
        ax2.set_ylabel("回撤 %")
        ax2.set_xlabel("日期")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig)
from fetch_data import update_etf_data_incremental


@st.cache_data(ttl=60)
def cached_load_etf_data(data_dir: str = "data"):
    return load_etf_data(data_dir)


st.sidebar.header("数据管理")
# 默认列出当前 data 目录里已有的标的，也可手动输入/选择其他代码
existing_codes = sorted([p.stem for p in Path("data").glob("*.csv")]) if Path("data").exists() else ["510300", "510500", "588000", "512890"]
codes_to_update = st.sidebar.multiselect(
    "选择要增量更新的 ETF",
    options=existing_codes,
    default=existing_codes,
)

if st.sidebar.button("更新本地行情数据"):
    if not codes_to_update:
        st.sidebar.warning("请至少选择一只 ETF。")
    else:
        with st.spinner("正在增量拉取最新日线数据..."):
            upd_report = update_etf_data_incremental(codes=codes_to_update, data_dir="data")
        cached_load_etf_data.clear()

        for c, info in upd_report.items():
            if info["status"] in ("ok", "up_to_date", "no_new_data"):
                st.sidebar.success(f"{c}：{info['msg']}")
            else:
                st.sidebar.error(f"{c}：{info['msg']}")

etf_dfs = cached_load_etf_data("data")
