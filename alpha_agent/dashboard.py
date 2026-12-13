from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _drawdown(nav: pd.Series) -> pd.Series:
    return nav / nav.cummax() - 1.0


def _escape(value: object, width: int = 80, max_chars: int = 600) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value)
    if text.lower() == "nan":
        return ""
    if len(text) > max_chars:
        text = text[:max_chars] + "..."
    text = html.escape(text)
    if width > 0 and len(text) > width:
        chunks = [text[index : index + width] for index in range(0, len(text), width)]
        text = "<br>".join(chunks)
    return text


def _number(value: object, digits: int = 4, percent: bool = False, default: str = "") -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if percent:
        return f"{number * 100:.4f}%"
    return f"{number:.{digits}f}"


def _bool_text(value: object, yes: str = "是", no: str = "否") -> str:
    if isinstance(value, bool):
        return yes if value else no
    if isinstance(value, str):
        return yes if value.lower() in {"true", "1", "yes"} else no
    return no


def _robustness_text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "未运行"
    return _bool_text(value)


def _metrics_table(metrics: dict[str, dict[str, float]]) -> go.Figure:
    rows = []
    for name, values in metrics.items():
        rows.append(
            [
                name,
                f"{values.get('cumulative_return', 0):.2%}",
                f"{values.get('annualized_return', 0):.2%}",
                f"{values.get('annualized_volatility', 0):.2%}",
                f"{values.get('sharpe', 0):.3f}",
                f"{values.get('max_drawdown', 0):.2%}",
                f"{values.get('calmar', 0):.3f}",
                f"{values.get('average_turnover', 0):.4f}",
            ]
        )
    figure = go.Figure(
        data=[
            go.Table(
                header=dict(values=["策略", "累计收益", "年化收益", "年化波动", "Sharpe", "最大回撤", "Calmar", "平均换手"]),
                cells=dict(values=list(map(list, zip(*rows)))),
            )
        ]
    )
    figure.update_layout(template="plotly_dark", height=240, margin=dict(l=10, r=10, t=30, b=10))
    return figure


def _table_figure(
    title: str,
    headers: list[str],
    rows: list[list[object]],
    widths: list[float] | None = None,
    height: int | None = None,
    font_size: int = 11,
) -> go.Figure:
    columns = list(map(list, zip(*rows))) if rows else [[] for _ in headers]
    figure = go.Figure(
        data=[
            go.Table(
                columnwidth=widths,
                header=dict(values=headers, align="left", fill_color="#1f2b45", font=dict(color="#e6edf3", size=11)),
                cells=dict(
                    values=columns,
                    align="left",
                    fill_color="#111a2e",
                    font=dict(color="#c9d6ea", size=font_size),
                    height=28,
                ),
            )
        ]
    )
    figure.update_layout(
        template="plotly_dark",
        title=title,
        height=height or max(180, 36 * max(1, len(rows)) + 60),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return figure


def _status_text(value: object) -> str:
    text = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value)
    return {"adopted": "已采纳", "provisional": "待文献", "rejected": "拒绝"}.get(text, text)


def _factor_detail_tables(details: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    core_headers = [
        "因子",
        "表达式",
        "假设",
        "IC",
        "RankIC",
        "ICIR",
        "IC t值",
        "99%显著",
        "Q1",
        "Q2",
        "Q3",
        "Q4",
        "Q5",
        "严格单调",
    ]
    core_rows = []
    gate_headers = [
        "因子",
        "Alpha191最大相关",
        "最相关基准",
        "文献评分",
        "稳健性",
        "OOS IC",
        "OOS Sharpe",
        "准入状态",
        "拒绝原因",
    ]
    gate_rows = []
    has_pool_flag = "pool_selected" in details.columns
    if has_pool_flag:
        gate_headers.insert(1, "组合选用")
    for _, row in details.iterrows():
        core_rows.append(
            [
                _escape(row.get("family", ""), width=18),
                _escape(row.get("expression", ""), width=55),
                _escape(row.get("hypothesis", ""), width=42),
                _number(row.get("valid_ic")),
                _number(row.get("valid_rank_ic")),
                _number(row.get("valid_icir")),
                _number(row.get("valid_ic_tstat"), digits=2),
                _bool_text(row.get("valid_ic_significant_99")),
                _number(row.get("valid_quintile_q1"), percent=True),
                _number(row.get("valid_quintile_q2"), percent=True),
                _number(row.get("valid_quintile_q3"), percent=True),
                _number(row.get("valid_quintile_q4"), percent=True),
                _number(row.get("valid_quintile_q5"), percent=True),
                _bool_text(row.get("valid_quintile_monotonic")),
            ]
        )
        top_name = _escape(row.get("alpha191_top_name", ""), width=14)
        top_family = _escape(row.get("alpha191_top_family", ""), width=14)
        top_label = f"{top_name}<br>{top_family}" if top_name else ""
        gate_values = [
            _escape(row.get("family", ""), width=18),
            _number(row.get("alpha191_max_corr"), digits=3),
            top_label,
            _number(row.get("literature_score"), digits=2),
            _robustness_text(row.get("robustness_passed")),
            _number(row.get("base_oos_ic")),
            _number(row.get("base_oos_top50_sharpe"), digits=3),
            _status_text(row.get("adoption_status", "")),
            _escape(row.get("rejection_reason", ""), width=50),
        ]
        if has_pool_flag:
            gate_values.insert(1, _bool_text(row.get("pool_selected")))
        gate_rows.append(gate_values)
    core_widths = [0.9, 2.2, 1.7, 0.5, 0.5, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25, 0.45]
    gate_widths = [0.9, 0.75, 0.8, 0.5, 0.45, 0.5, 0.55, 0.6, 1.9]
    if has_pool_flag:
        gate_widths.insert(1, 0.45)
    core_table = _table_figure(
        "因子核心指标与五档分层",
        core_headers,
        core_rows,
        widths=core_widths,
        font_size=10,
    )
    gate_table = _table_figure(
        "因子独立性与准入评审",
        gate_headers,
        gate_rows,
        widths=gate_widths,
        font_size=10,
    )
    return core_table, gate_table


def _quintile_figure(details: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    columns = [f"valid_quintile_q{index}" for index in range(1, 6)]
    for _, row in details.iterrows():
        values = [row.get(column) for column in columns]
        if any(value is None or (isinstance(value, float) and pd.isna(value)) for value in values):
            continue
        figure.add_trace(
            go.Bar(
                x=["Q1(低)", "Q2", "Q3", "Q4", "Q5(高)"],
                y=[float(value) * 100 for value in values],
                name=str(row.get("family", ""))[:32],
            )
        )
    figure.update_layout(
        template="plotly_dark",
        title="五档分层平均次日收益（%）",
        barmode="group",
        xaxis_title="因子分档",
        yaxis_title="平均次日收益 %",
    )
    return figure


def _alpha191_figure(details: pd.DataFrame, threshold: float = 0.70) -> go.Figure:
    figure = go.Figure()
    if "family" not in details.columns or "alpha191_max_corr" not in details.columns:
        figure.update_layout(template="plotly_dark", title="与 Alpha191 基准库的最大平均秩相关")
        return figure
    names = details["family"].astype(str).tolist()
    values = [float(value) if not pd.isna(value) else 0.0 for value in details["alpha191_max_corr"]]
    colors = [
        "#4ade80" if value <= threshold else "#f87171"
        for value in values
    ]
    figure.add_trace(go.Bar(x=names, y=values, marker_color=colors, name="最大|相关系数|"))
    figure.add_hline(y=threshold, line_dash="dash", line_color="#fbbf24", annotation_text=f"限制 {threshold:.2f}")
    figure.update_layout(
        template="plotly_dark",
        title="与 Alpha191 基准库的最大平均秩相关",
        xaxis_title="因子",
        yaxis_title="最大 |mean Spearman|",
        yaxis_range=[0, 1],
    )
    return figure


def _cards(
    details: pd.DataFrame,
    data_summary: dict[str, Any],
    unified_metrics: dict[str, float],
    multifactor_metrics: dict[str, float] | None = None,
) -> str:
    price = data_summary.get("price", {})
    sec = data_summary.get("sec", {})
    macro = data_summary.get("macro", {})
    cost_metrics = multifactor_metrics or unified_metrics
    cost_label = "多因子" if multifactor_metrics is not None else "统一策略"
    n_factors = 0 if details is None else len(details)
    n_adopted = 0 if details is None or "adoption_status" not in details else int((details["adoption_status"] == "adopted").sum())
    n_provisional = 0 if details is None or "adoption_status" not in details else int((details["adoption_status"] == "provisional").sum())
    n_rejected = 0 if details is None or "adoption_status" not in details else int((details["adoption_status"] == "rejected").sum())
    n_quant = 0 if details is None or "quant_gate_passed" not in details else int(details["quant_gate_passed"].fillna(False).astype(bool).sum())
    min_t = None
    max_corr = None
    if details is not None and not details.empty:
        if "valid_ic_tstat" in details:
            min_t = pd.to_numeric(details["valid_ic_tstat"], errors="coerce").min()
        if "alpha191_max_corr" in details:
            max_corr = pd.to_numeric(details["alpha191_max_corr"], errors="coerce").max()
    return f"""
    <div class='cards'>
      <div class='card'><h3>因子评审</h3><p>{n_factors} 个候选 · {n_quant} 个通过量化门槛</p><p>{n_adopted} 个采纳 · {n_provisional} 个待文献 · {n_rejected} 个拒绝</p></div>
      <div class='card'><h3>统计门槛</h3><p>最低 IC t 值 {('-' if min_t is None or pd.isna(min_t) else f'{min_t:.2f}')}</p><p>99% 双边阈值 2.576</p></div>
      <div class='card'><h3>Alpha191 独立性</h3><p>最大相关 {('-' if max_corr is None or pd.isna(max_corr) else f'{max_corr:.3f}')}</p><p>限制 ≤ 0.70</p></div>
      <div class='card'><h3>价格覆盖</h3><p>当前成员 {price.get('current_weighted_coverage', 0):.2%}</p><p>退市成员 {price.get('removed_weighted_coverage', 0):.2%}</p></div>
      <div class='card'><h3>SEC PIT</h3><p>{sec.get('n_tickers', 0)} 家公司</p><p>{sec.get('n_rows', 0):,} 条事实</p></div>
      <div class='card'><h3>FRED</h3><p>{macro.get('n_series', 0)} 个系列</p><p>{macro.get('n_rows', 0):,} 行</p></div>
      <div class='card'><h3>组合成本</h3><p>{cost_label} {cost_metrics.get('total_cost', 0):.4f}</p><p>平均暴露 {cost_metrics.get('average_exposure', 0):.2%}</p></div>
    </div>
    """


def _scheduler_panel(initial: dict[str, Any] | None) -> str:
    state = initial or {}
    running = bool(state.get("running", False))
    mode = str(state.get("mode") or "-")
    today = f"{state.get('adopted_today', 0)} / {state.get('quota', 0) or '∞'}"
    budget_spent = state.get("budget_spent_rmb")
    budget_limit = state.get("budget_limit_rmb", 18.0)
    budget_text = (
        f"¥{float(budget_spent):.3f} / ¥{float(budget_limit):.2f}"
        if budget_spent is not None
        else f"- / ¥{float(budget_limit):.2f}"
    )
    stage = str(state.get("current_stage") or "-")
    last_cycle = str(state.get("last_cycle_finished_at") or state.get("last_cycle_started_at") or "-")
    badge = "运行中" if running else "已停止"
    badge_class = "run" if running else "stop"
    return f"""
    <div class='panel'>
      <div class='panel-head'>
        <h2>自动挖掘控制台</h2>
        <span id='sched-badge' class='badge {badge_class}'>{badge}</span>
      </div>
      <div class='control-grid'>
        <div>
          <label>启动模式</label>
          <div class='btn-row'>
            <button id='btn-continuous' onclick="startScheduler('continuous')">24 小时连续</button>
            <button id='btn-market' onclick="startScheduler('market_hours')">每日 09:00-15:00</button>
            <button id='btn-quota' onclick="startScheduler('daily_quota')">每日有效因子配额</button>
          </div>
          <label>每日配额 <input id='quota' type='number' min='1' max='50' value='{int(state.get('quota', 3) or 3)}'></label>
        </div>
        <div>
          <label>运行控制</label>
          <div class='btn-row'>
            <button id='btn-stop' class='danger' onclick="stopScheduler()">停止</button>
            <button id='btn-once' onclick="runOnce()">立即挖掘一次</button>
            <button id='btn-refresh' onclick="rebuildDashboard()">刷新看板</button>
          </div>
          <p class='hint'>09:00-15:00 使用服务器本地时间；配额模式按自然日重置。预算到 18 元自动停止。</p>
        </div>
      </div>
      <div class='status-grid'>
        <div>状态 <b id='sched-running'>{'运行中' if running else '已停止'}</b></div>
        <div>模式 <b id='sched-mode'>{mode}</b></div>
        <div>今日已采纳 <b id='sched-today'>{today}</b></div>
        <div>预算 <b id='sched-budget'>{budget_text}</b></div>
        <div>当前阶段 <b id='sched-stage'>{stage}</b></div>
        <div>最近周期 <b id='sched-last'>{last_cycle}</b></div>
      </div>
      <pre id='sched-log'>{html.escape('\n'.join(state.get('log_tail', [])) or '未连接控制服务；请用 python -m alpha_agent.cli serve-dashboard 启动。')}</pre>
      <p class='hint'>控制按钮通过本机 API 调用；直接双击 HTML 文件时只能查看，不能启动调度。</p>
    </div>
    <script>
    const schedButtons = ['btn-continuous','btn-market','btn-quota','btn-stop','btn-once','btn-refresh'];
    let schedRunning = {str(running).lower()};
    function setButtons(running) {{
      schedRunning = running;
      for (const id of schedButtons) {{
        const el = document.getElementById(id);
        if (!el) continue;
        if (id === 'btn-stop') el.disabled = !running;
        else if (id === 'btn-once') el.disabled = running;
        else el.disabled = running;
      }}
    }}
    function modeLabel(mode) {{
      if (mode === 'continuous') return '24小时连续';
      if (mode === 'market_hours') return '每日09:00-15:00';
      if (mode === 'daily_quota') return '每日配额';
      if (mode === 'one_off') return '单次运行';
      return mode || '-';
    }}
    async function api(path, options) {{
      const response = await fetch(path, Object.assign({{headers: {{'Content-Type': 'application/json'}}}}, options || {{}}));
      if (!response.ok) {{
        const text = await response.text();
        throw new Error(text || response.statusText);
      }}
      return await response.json();
    }}
    function renderStatus(s) {{
      const badge = document.getElementById('sched-badge');
      if (badge) {{
        badge.textContent = s.running ? '运行中' : '已停止';
        badge.className = 'badge ' + (s.running ? 'run' : 'stop');
      }}
      const values = {{
        'sched-running': s.running ? '运行中' : '已停止',
        'sched-mode': modeLabel(s.mode),
        'sched-today': (s.adopted_today || 0) + ' / ' + (s.quota || '∞'),
        'sched-budget': (s.budget_spent_rmb === null || s.budget_spent_rmb === undefined ? '-' : '¥' + Number(s.budget_spent_rmb).toFixed(3)) + ' / ¥' + Number(s.budget_limit_rmb || 18).toFixed(2),
        'sched-stage': s.current_stage || '-',
        'sched-last': s.last_cycle_finished_at || s.last_cycle_started_at || '-'
      }};
      for (const [id, text] of Object.entries(values)) {{
        const el = document.getElementById(id);
        if (el) el.textContent = text;
      }}
      const log = document.getElementById('sched-log');
      if (log) {{
        let logText = (s.log_tail || []).join('\\n') || '暂无日志';
        if (s.last_error) logText = 'ERROR: ' + s.last_error + '\\n' + logText;
        log.textContent = logText;
      }}
      setButtons(!!s.running);
    }}
    async function refreshStatus() {{
      try {{
        renderStatus(await api('/api/status'));
      }} catch (error) {{
        const badge = document.getElementById('sched-badge');
        if (badge) {{ badge.textContent = '未连接'; badge.className = 'badge stop'; }}
        const log = document.getElementById('sched-log');
        if (log) log.textContent = '控制服务未连接。请运行：python -m alpha_agent.cli serve-dashboard';
        setButtons(false);
        document.getElementById('btn-stop').disabled = true;
      }}
    }}
    async function startScheduler(mode) {{
      try {{
        const body = {{mode: mode}};
        if (mode === 'daily_quota') body.quota = Number(document.getElementById('quota').value) || 3;
        await api('/api/scheduler/start', {{method: 'POST', body: JSON.stringify(body)}});
        await refreshStatus();
      }} catch (error) {{ alert('启动失败：' + error.message); }}
    }}
    async function stopScheduler() {{
      try {{
        await api('/api/scheduler/stop', {{method: 'POST', body: '{{}}'}});
        await refreshStatus();
      }} catch (error) {{ alert('停止失败：' + error.message); }}
    }}
    async function runOnce() {{
      try {{
        await api('/api/run-once', {{method: 'POST', body: '{{}}'}});
        await refreshStatus();
      }} catch (error) {{ alert('启动失败：' + error.message); }}
    }}
    async function rebuildDashboard() {{
      try {{
        await api('/api/rebuild-dashboard', {{method: 'POST', body: '{{}}'}});
        location.reload();
      }} catch (error) {{ alert('刷新失败：' + error.message); }}
    }}
    setButtons({str(running).lower()});
    refreshStatus();
    setInterval(refreshStatus, 5000);
    </script>
    """


def _alpha191_details(alpha191_factors: list[dict[str, str]] | None) -> str:
    if not alpha191_factors:
        return ""
    rows = [
        [_escape(item.get("name", ""), width=0), _escape(item.get("family", ""), width=0), _escape(item.get("expression", ""), width=80)]
        for item in alpha191_factors
    ]
    table = _table_figure(
        "Alpha191 基准子集（独立 DSL 实现）",
        ["名称", "家族", "表达式"],
        rows,
        widths=[1.0, 1.0, 4.0],
        font_size=10,
    )
    table_html = table.to_html(full_html=False, include_plotlyjs=False)
    return f"""
    <details class='panel'>
      <summary><b>Alpha191 基准库口径与公式清单（{len(alpha191_factors)} 个可计算 OHLCV 子集）</b></summary>
      <p class='hint'>公式定义来自公开的 JoinQuant Alpha191 规范，本项目用自身安全 DSL 独立实现。缺少盘中真实 VWAP/amount 时使用 (H+L+C)/3 与 close*volume 代理；需要基准指数或 DSL 未支持条件算子的公式未纳入。相关性为日度横截面 Spearman 的均值。</p>
      {table_html}
    </details>
    """


def generate_dashboard(
    unified_result: pd.DataFrame,
    unified_metrics: dict[str, float],
    always_long_result: pd.DataFrame,
    always_long_metrics: dict[str, float],
    benchmark_result: pd.DataFrame,
    benchmark_metrics: dict[str, float],
    market_state: pd.DataFrame,
    factor_expression: str,
    timing_expressions: list[str],
    data_summary: dict[str, Any],
    timing_summary: dict[str, Any],
    output_path: Path,
    multifactor_result: pd.DataFrame | None = None,
    multifactor_metrics: dict[str, float] | None = None,
    multifactor_untimed_result: pd.DataFrame | None = None,
    multifactor_untimed_metrics: dict[str, float] | None = None,
    factor_weights: pd.DataFrame | None = None,
    adoption_review: pd.DataFrame | None = None,
    factor_details: pd.DataFrame | None = None,
    scheduler_state: dict[str, Any] | None = None,
    alpha191_factors: list[dict[str, str]] | None = None,
    alpha191_threshold: float = 0.70,
    factor_pool: list[dict[str, str]] | None = None,
) -> Path:
    details = factor_details if factor_details is not None else adoption_review
    if details is None:
        details = pd.DataFrame()
    if not details.empty:
        sort_columns = [column for column in ("adoption_status", "valid_ic_tstat", "score") if column in details.columns]
        if sort_columns:
            details = details.sort_values(sort_columns, ascending=[True] + [False] * (len(sort_columns) - 1))
        details = details.head(30).reset_index(drop=True)

    warning_html = ""
    if not details.empty and "adoption_status" in details.columns:
        if not (details["adoption_status"] == "adopted").any():
            warning_html = (
                "<div class='warning'><b>研究状态提示：</b>当前因子池尚未有通过文献准入的因子。"
                "下方组合净值仅用于研究比较，不应视为已验收或可实盘策略。</div>"
            )

    nav_figure = go.Figure()
    nav_series = []
    if multifactor_result is not None:
        nav_series.append(("多因子+择时", multifactor_result))
    if multifactor_untimed_result is not None:
        nav_series.append(("多因子不择时", multifactor_untimed_result))
    nav_series.extend(
        [
            ("单因子+择时", unified_result),
            ("单因子不择时", always_long_result),
            ("动态股票池等权", benchmark_result),
        ]
    )
    for name, result in nav_series:
        nav_figure.add_trace(go.Scatter(x=result.index, y=result["nav"], mode="lines", name=name))
    nav_figure.update_layout(template="plotly_dark", title="净值曲线", xaxis_title="日期", yaxis_title="NAV")

    drawdown_figure = go.Figure()
    for name, result in nav_series:
        drawdown_figure.add_trace(go.Scatter(x=result.index, y=_drawdown(result["nav"]), mode="lines", name=name))
    drawdown_figure.update_layout(template="plotly_dark", title="回撤曲线", xaxis_title="日期", yaxis_title="Drawdown")

    exposure_figure = make_subplots(specs=[[{"secondary_y": True}]])
    exposure_figure.add_trace(
        go.Scatter(x=unified_result.index, y=unified_result["exposure"], mode="lines", name="择时暴露"),
        secondary_y=False,
    )
    state_column = "vix" if "vix" in market_state else "market_vol_20"
    exposure_figure.add_trace(
        go.Scatter(x=market_state.index, y=market_state[state_column], mode="lines", name=state_column, opacity=0.45),
        secondary_y=True,
    )
    exposure_figure.update_layout(template="plotly_dark", title="动态暴露与市场状态", xaxis_title="日期")
    exposure_figure.update_yaxes(title_text="Exposure", secondary_y=False)
    exposure_figure.update_yaxes(title_text=state_column, secondary_y=True)

    ic_figure = go.Figure()
    if "factor_ic_20" in market_state:
        ic_figure.add_trace(go.Scatter(x=market_state.index, y=market_state["factor_ic_20"], mode="lines", name="Factor IC 20D"))
    if "factor_ls_momentum_20" in market_state:
        ic_figure.add_trace(go.Scatter(x=market_state.index, y=market_state["factor_ls_momentum_20"], mode="lines", name="Factor LS Momentum 20D", opacity=0.6))
    ic_figure.update_layout(template="plotly_dark", title="因子内生状态", xaxis_title="日期")

    metrics_for_table = {}
    if multifactor_metrics is not None:
        metrics_for_table["多因子+择时"] = multifactor_metrics
    if multifactor_untimed_metrics is not None:
        metrics_for_table["多因子不择时"] = multifactor_untimed_metrics
    metrics_for_table.update(
        {
            "单因子+择时": unified_metrics,
            "单因子不择时": always_long_metrics,
            "动态股票池等权": benchmark_metrics,
        }
    )
    table_figure = _metrics_table(metrics_for_table)

    top_factors = timing_summary.get("top_factors", [])[:5]
    timing_rows = [
        [item.get("family", ""), item.get("expression", ""), f"{item.get('valid_corr_5d', 0):.3f}", f"{item.get('strategy_sharpe', 0):.3f}"]
        for item in top_factors
    ]
    timing_table = go.Figure(
        data=[
            go.Table(
                header=dict(values=["择时家族", "表达式", "5D Corr", "Sharpe"]),
                cells=dict(values=list(map(list, zip(*timing_rows))) if timing_rows else [[], [], [], []]),
            )
        ]
    )
    timing_table.update_layout(template="plotly_dark", height=280, title="Top 择时信号", margin=dict(l=10, r=10, t=30, b=10))

    factor_weight_html = ""
    if factor_weights is not None and not factor_weights.empty:
        weight_figure = go.Figure()
        for column in factor_weights.columns:
            weight_figure.add_trace(
                go.Scatter(
                    x=factor_weights.index,
                    y=factor_weights[column],
                    mode="lines",
                    stackgroup="one",
                    name=column,
                )
            )
        weight_figure.update_layout(template="plotly_dark", title="动态因子权重（ICIR 风险预算）", xaxis_title="日期", yaxis_title="Weight")
        factor_weight_html = "<h2>多因子风险预算</h2>" + weight_figure.to_html(full_html=False, include_plotlyjs=False)

    plotly_js_included = {"value": False}

    def to_html(figure: go.Figure) -> str:
        include = not plotly_js_included["value"]
        plotly_js_included["value"] = True
        return figure.to_html(full_html=False, include_plotlyjs=include)

    if not details.empty:
        core_table, gate_table = _factor_detail_tables(details)
        quintile_figure = _quintile_figure(details)
        alpha191_figure = _alpha191_figure(details, threshold=alpha191_threshold)
        factor_section = (
            "<h2>因子挖掘详情</h2>"
            + to_html(core_table)
            + to_html(quintile_figure)
            + to_html(gate_table)
            + to_html(alpha191_figure)
        )
    else:
        factor_section = "<h2>因子挖掘详情</h2><p>暂无因子评审数据。</p>"

    pool_html = ""
    if factor_pool:
        pool_items = "; ".join(
            f"{html.escape(str(item.get('name', '')))}: <code>{html.escape(str(item.get('expression', '')))}</code>"
            for item in factor_pool
        )
        pool_html = f"<p><b>多因子池：</b> {pool_items}</p>"
    sections = [
        _cards(details, data_summary, unified_metrics, multifactor_metrics),
        warning_html,
        _scheduler_panel(scheduler_state),
        factor_section,
        "<h2>绩效总览</h2>",
        to_html(table_figure),
        "<h2>净值与回撤</h2>",
        to_html(nav_figure),
        to_html(drawdown_figure),
        "<h2>动态暴露</h2>",
        to_html(exposure_figure),
        factor_weight_html,
        "<h2>因子内生状态</h2>",
        to_html(ic_figure),
        "<h2>择时信号</h2>",
        to_html(timing_table),
        _alpha191_details(alpha191_factors),
        f"<h2>策略定义</h2>{pool_html}<p><b>选股因子：</b> <code>{html.escape(factor_expression)}</code></p><p><b>择时信号：</b> "
        + "; ".join(html.escape(expression) for expression in timing_expressions)
        + "</p>",
    ]
    html_text = f"""
<!DOCTYPE html>
<html lang='zh-CN'>
<head>
<meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>Agent Alpha Research Dashboard</title>
<style>
body {{ background:#0b1020; color:#e6edf3; font-family:Arial,'Microsoft YaHei',sans-serif; margin:0; padding:24px; }}
h1,h2,h3 {{ color:#fff; }}
.container {{ max-width:1500px; margin:auto; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; margin-bottom:22px; }}
.card {{ background:#151c31; border:1px solid #263250; border-radius:12px; padding:16px; }}
.card p {{ margin:6px 0; color:#b9c7dc; }}
.panel {{ background:#111a2e; border:1px solid #263250; border-radius:12px; padding:18px; margin:22px 0; }}
.panel-head {{ display:flex; align-items:center; justify-content:space-between; gap:16px; }}
.panel-head h2 {{ margin:0 0 12px 0; }}
.badge {{ border-radius:999px; padding:4px 12px; font-size:12px; font-weight:700; }}
.badge.run {{ background:#14532d; color:#86efac; }}
.badge.stop {{ background:#450a0a; color:#fca5a5; }}
.warning {{ background:#3f2d0a; border:1px solid #b45309; color:#fde68a; border-radius:10px; padding:14px 18px; margin:0 0 22px 0; }}
.control-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:18px; margin-top:12px; }}
.btn-row {{ display:flex; flex-wrap:wrap; gap:8px; margin:8px 0 12px 0; }}
button {{ background:#1d4ed8; color:white; border:none; border-radius:8px; padding:9px 14px; cursor:pointer; font-size:13px; }}
button:hover {{ background:#2563eb; }}
button:disabled {{ background:#334155; color:#94a3b8; cursor:not-allowed; }}
button.danger {{ background:#b91c1c; }}
button.danger:hover {{ background:#dc2626; }}
input[type=number] {{ width:90px; background:#0b1020; color:#e6edf3; border:1px solid #334155; border-radius:8px; padding:7px; margin-left:8px; }}
label {{ color:#cbd5e1; font-size:13px; }}
.status-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:10px; margin:14px 0; }}
.status-grid div {{ background:#0b1020; border:1px solid #263250; border-radius:8px; padding:10px; color:#94a3b8; font-size:12px; }}
.status-grid b {{ display:block; color:#f8fafc; margin-top:4px; font-size:13px; }}
pre {{ background:#0b1020; border:1px solid #263250; border-radius:8px; padding:12px; color:#a7f3d0; max-height:220px; overflow:auto; white-space:pre-wrap; }}
.hint {{ color:#94a3b8; font-size:12px; }}
code {{ color:#8fd3ff; word-break:break-all; }}
details.panel summary {{ cursor:pointer; color:#f8fafc; }}
</style>
</head>
<body><div class='container'>
<h1>Agent Alpha Research Dashboard</h1>
<p>动态历史股票池 · Top-K 选股 · 时序择时暴露 · 交易成本 · 99% IC 显著性 · 五档单调 · Alpha191 独立性 · 验证期 2020-2024 · OOS 2025-2026</p>
{''.join(sections)}
</div></body></html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_text, encoding="utf-8")
    return output_path
