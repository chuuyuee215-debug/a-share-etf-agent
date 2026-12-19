import json
from backtest import load_etf_data, run_etf_rotation_backtest

def strategy_researcher_agent(metrics: dict) -> dict:
    """
    角色 1：策略研究员 Agent
    兼顾超额收益、换手率与回撤状态，提出下一轮参数调整假设
    """
    params = metrics["参数配置"]
    ann_ret = metrics["年化收益率"]
    excess_ret = metrics["超额收益率"]
    turnover = metrics["累计单边换手率"]
    mdd = metrics["最大回撤"]

    lookback = params["lookback_days"]
    rebalance = params["rebalance_days"]
    ma_days = params["ma_days"]
    use_ma = params["use_ma_filter"]

    # 1. 若回撤已严重恶化，优先配合防守，避免盲目拉长周期导致滞后挨打
    if mdd < -0.35:
        next_params = {
            **params,
            "lookback_days": max(lookback - 5, 10),
            "rebalance_days": max(rebalance - 5, 5),
            "use_ma_filter": True,
        }
        rationale = (
            "当前组合最大回撤较深，长周期参数在风格切换时易出现滞后承压。"
            "建议适度缩短动量回看与调仓周期，提高对市场拐点的响应速度。"
        )
    # 2. 回撤可控且具备显著超额，但绝对收益偏低：拉长周期过滤震荡噪音
    elif excess_ret > 0.10 and ann_ret < 0.06:
        next_params = {
            **params,
            "lookback_days": min(lookback + 10, 45),
            "rebalance_days": min(rebalance + 5, 20),
            "ma_days": max(ma_days, 60),
            "use_ma_filter": True,
        }
        rationale = (
            "策略相对基准具备显著正超额，但年化绝对收益偏低。"
            "在当前回撤可控的前提下，适当延长动量窗口并降低调仓频率，有助于过滤震荡市噪音、捕捉主升趋势。"
        )
    # 3. 换手率过高导致摩擦成本侵蚀收益
    elif turnover > 60:
        next_params = {
            **params,
            "rebalance_days": min(rebalance + 5, 25),
            "lookback_days": min(lookback + 5, 45),
        }
        rationale = "累计单边换手偏高，交易摩擦与反复切换损耗较大，建议拉长调仓周期以提升持仓稳定性。"
    # 4. 常规微调
    else:
        next_params = {
            **params,
            "lookback_days": max(lookback - 5, 10),
            "rebalance_days": rebalance,
            "use_ma_filter": not use_ma if ann_ret < 0 else True,
        }
        rationale = "各项指标处于均衡区间，尝试微调动量灵敏度，观察收益弹性与波动的边际变化。"

    return {
        "role": "策略研究员",
        "thesis": rationale,
        "proposed_params": next_params,
    }


def risk_critic_agent(metrics: dict) -> dict:
    """
    角色 2：风控与回测诊断 Agent
    审视最大回撤、波动率、夏普与持仓集中度，并给出可落地的风控修正参数
    """
    mdd = metrics["最大回撤"]
    vol = metrics["年化波动率"]
    sharpe = metrics["夏普比率(Rf=2%)"]
    params = metrics["参数配置"]
    top_k = params.get("top_k", 1)
    ma_days = params.get("ma_days", 60)

    warnings = []
    risk_adjustments = {}

    # 分级评估最大回撤
    if mdd < -0.35:
        warnings.append(f"最大回撤达到 {mdd * 100:.2f}%，已触及深度回撤警戒线，需优先收紧趋势过滤与分散持仓")
        risk_adjustments["use_ma_filter"] = True
        if ma_days > 40:
            risk_adjustments["ma_days"] = 40
            warnings.append(f"当前 {ma_days} 日均线在急跌中反应偏慢，建议缩短至 40 日均线以加快离场保护")
        if top_k == 1:
            risk_adjustments["top_k"] = 2
            warnings.append("单标的集中轮动（top_k=1）在风格反转时缺乏缓冲，建议分散至 top_k=2")
    elif mdd < -0.25:
        warnings.append(f"最大回撤达到 {mdd * 100:.2f}%，回撤控制偏弱，组合抗风险能力与持有体验仍需加强")
        risk_adjustments["use_ma_filter"] = True
        if top_k == 1:
            risk_adjustments["top_k"] = 2
            warnings.append("当前为单标的集中轮动（top_k=1），风格反转时容易单边承压，建议测试分散至 top_k=2")

    # 评估波动率
    if vol > 0.18:
        warnings.append(f"年化波动率 {vol * 100:.2f}% 偏高，需通过趋势过滤或均衡配置平滑净值曲线")

    # 评估风险收益比
    if sharpe < 0.5:
        warnings.append(f"夏普比率仅为 {sharpe:.3f}，单位风险承担后的超额收益性价比仍需提升")

    if not warnings:
        warnings.append("当前回撤、波动率与夏普表现均处于稳健区间，可维持现有风控约束")

    if mdd < -0.35:
        risk_level = "高风险（触发深度回撤预警）"
    elif mdd < -0.25 or vol > 0.20:
        risk_level = "中高风险（需优化回撤与波动）"
    else:
        risk_level = "中低风险（整体可控）"

    return {
        "role": "风控诊断员",
        "risk_level": risk_level,
        "warnings": warnings,
        "risk_adjustments": risk_adjustments,
    }


def cio_summary_agent(metrics: dict, researcher_out: dict, risk_out: dict) -> dict:
    """
    角色 3：投研总监 Agent
    权衡研究员与风控意见，解决参数冲突，输出最终决策简报与下一轮执行参数
    """
    res_params = dict(researcher_out["proposed_params"])
    risk_adj = risk_out["risk_adjustments"]
    final_params = dict(res_params)

    # 冲突检测与裁决
    overridden_items = []
    for k, v in risk_adj.items():
        if final_params.get(k) != v:
            overridden_items.append(f"{k}: {final_params.get(k)} → {v}")
        final_params[k] = v

    if overridden_items:
        tradeoff_note = (
            f"由于当前处于「{risk_out['risk_level']}」，风控硬约束优先于进攻性调参，"
            f"已覆盖研究员部分参数（{', '.join(overridden_items)}），优先保障净值下行保护。"
        )
    elif risk_adj:
        tradeoff_note = "研究员与风控在防守方向上达成一致，全量采纳风控与趋势协同参数。"
    else:
        tradeoff_note = "当前风险指标可控，全量采纳策略研究员的进攻/调优参数以测试收益弹性。"

    cleaned_warnings = [w.rstrip("。；;") for w in risk_out["warnings"]]
    risk_text = "；".join(cleaned_warnings) + "。"

    brief = (
        f"【投研决策简报】\n"
        f"- 基准对比：累计收益 {metrics['累计收益率'] * 100:.2f}% vs 基准 {metrics['基准累计收益率'] * 100:.2f}% "
        f"（超额 {metrics['超额收益率'] * 100:.2f}%）。\n"
        f"- 核心痛点：最大回撤 {metrics['最大回撤'] * 100:.2f}%、夏普 {metrics['夏普比率(Rf=2%)']:.3f}。\n"
        f"- 研究员观点：{researcher_out['thesis']}\n"
        f"- 风控评估（{risk_out['risk_level']}）：{risk_text}\n"
        f"- 决策权衡：{tradeoff_note}\n"
        f"- 下一轮执行参数：{json.dumps(final_params, ensure_ascii=False)}"
    )

    return {
        "role": "投研总监",
        "final_params": final_params,
        "brief": brief,
    }
def run_multi_agent_cycle(etf_dfs: dict, current_params: dict) -> dict:
    """执行一轮：回测 -> 多 Agent 会诊 -> 生成下一轮参数并复测"""
    round1 = run_etf_rotation_backtest(etf_dfs=etf_dfs, **current_params)
    m1 = round1["metrics"]

    res_out = strategy_researcher_agent(m1)
    risk_out = risk_critic_agent(m1)
    cio_out = cio_summary_agent(m1, res_out, risk_out)

    round2 = run_etf_rotation_backtest(etf_dfs=etf_dfs, **cio_out["final_params"])
    m2 = round2["metrics"]

    return {
        "round1_metrics": m1,
        "researcher": res_out,
        "risk": risk_out,
        "cio": cio_out,
        "round2_metrics": m2,
        "round2_result": round2,
    }


def main():
    etf_dfs = load_etf_data("data")
    init_params = {
        "lookback_days": 20,
        "rebalance_days": 10,
        "top_k": 1,
        "use_ma_filter": True,
        "ma_days": 60,
        "fee_rate": 0.0003,
        "benchmark_code": "510300",
    }

    out = run_multi_agent_cycle(etf_dfs, init_params)
    print(out["cio"]["brief"])
    print("\n=== 第二轮（Agent 调参后）回测对比 ===")
    m2 = out["round2_metrics"]
    for k in ["累计收益率", "基准累计收益率", "超额收益率", "年化收益率", "年化波动率", "夏普比率(Rf=2%)", "最大回撤", "累计单边换手率"]:
        v = m2[k]
        if isinstance(v, float) and "比率" not in k and "换手率" not in k:
            print(f"{k}: {v * 100:.2f}%")
        else:
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()