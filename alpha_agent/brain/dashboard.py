from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from plotly.offline import get_plotlyjs

from alpha_agent.brain.failures import apply_failure_classification
from alpha_agent.brain.feedback import feedback_summary
from alpha_agent.brain.hashing import cache_summary
from alpha_agent.brain.ledger import ledger_summary
from alpha_agent.brain.lineage import LineageGraph
from alpha_agent.brain.pool import apply_pool_metrics
from alpha_agent.brain.statistics import apply_statistics
from alpha_agent.brain.stress import apply_stress
from alpha_agent.brain.store import BRAIN_ROOT, REGISTRY_PATH, load_pnl, load_registry


def _number(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if number != number:
        return "—"
    return f"{number:.{digits}f}"


def _percent(value: Any, digits: int = 2) -> str:
    try:
        number = float(value) * 100.0
    except (TypeError, ValueError):
        return "—"
    if number != number:
        return "—"
    return f"{number:.{digits}f}%"


def _series_for(alpha: dict[str, Any], pnl_root: Path) -> dict[str, Any] | None:
    pnl_path = alpha.get("pnl_path")
    if not pnl_path:
        return None
    try:
        rows = load_pnl(str(pnl_path), root=pnl_root)
    except FileNotFoundError:
        return None
    if not rows:
        return None
    book_size = float(alpha.get("book_size") or 20_000_000.0)
    dates: list[str] = []
    values: list[float] = []
    for date, pnl in rows:
        dates.append(date)
        # BRAIN's pnl recordset is cumulative PnL, not a daily increment.
        values.append(1.0 + pnl / book_size)
    return {"dates": dates, "values": values}


def _status_rank(status: str) -> int:
    return {"ACTIVE": 0, "SUBMITTED": 1, "UNSUBMITTED": 2}.get(status, 3)


def _table_row(alpha: dict[str, Any], has_series: bool) -> str:
    settings = alpha.get("settings") or {}
    metrics = alpha.get("metrics") or {}
    test_metrics = alpha.get("test_metrics") or {}
    checks = alpha.get("checks") or []
    passed = sum(1 for check in checks if str(check.get("result", "")).upper() == "PASS")
    checks_text = f"{passed}/{len(checks)}" if checks else "—"
    status = str(alpha.get("status") or "")
    effective = bool(alpha.get("effective"))
    candidate = bool(alpha.get("candidate"))
    status_class = "active" if status == "ACTIVE" else "submitted" if status == "SUBMITTED" else "draft"
    effective_class = "yes" if effective else "candidate" if candidate else "no"
    effective_label = "有效" if effective else "候选" if candidate else "未通过"
    expression = html.escape(str(alpha.get("expression") or ""), quote=True)
    expression_short = html.escape(str(alpha.get("expression") or ""), quote=False)
    if len(expression_short) > 180:
        expression_short = expression_short[:177] + "…"
    name = html.escape(str(alpha.get("name") or "(unnamed)"), quote=False)
    alpha_id = html.escape(str(alpha.get("id") or ""), quote=True)
    universe = html.escape(str(settings.get("universe") or "—"), quote=False)
    delay = html.escape(str(settings.get("delay") if settings.get("delay") is not None else "—"), quote=False)
    neutralization = html.escape(str(settings.get("neutralization") or "—"), quote=False)
    submitted = html.escape(str(alpha.get("date_submitted") or "—")[:19], quote=False)
    sharpe = _number(metrics.get("sharpe"), 3)
    fitness = _number(metrics.get("fitness"), 3)
    turnover = _percent(metrics.get("turnover"), 2)
    returns = _percent(metrics.get("returns"), 2)
    drawdown = _percent(metrics.get("drawdown"), 2)
    pnl_days = int(alpha.get("pnl_days") or 0)
    parent_ids = [str(item) for item in (alpha.get("parent_ids") or [])]
    mutation = alpha.get("mutation") or {}
    lineage_text = ", ".join(parent_ids[:3]) if parent_ids else "root"
    if mutation:
        lineage_text += "<div class=\"muted\">" + html.escape(json.dumps(mutation, ensure_ascii=False)[:90], quote=False) + "</div>"
    failure_codes = [str(item) for item in (alpha.get("failure_codes") or [])]
    failure_text = ", ".join(failure_codes[:4]) if failure_codes else "—"
    repair_actions = [str(item) for item in (alpha.get("repair_actions") or [])]
    repair_text = ", ".join(repair_actions[:3]) if repair_actions else "—"
    search_text = html.escape(str(alpha.get("search_budget_id") or "—"), quote=False)
    trial_text = html.escape(str(alpha.get("trial_key") or "—")[:20], quote=False)
    statistics = alpha.get("statistics") or {}
    deflated = statistics.get("deflated_sharpe") or {}
    stats_text = (
        f"DSR {_number(deflated.get('deflated_sharpe'), 3)} / "
        f"q {_number(statistics.get('q_value'), 3)} / "
        f"PBO {_number((statistics.get('pbo') or {}).get('pbo'), 3)}"
    )
    stress = alpha.get("stress") or {}
    cost_10 = ((stress.get("cost_stress") or {}).get("10bps") or {}).get("annualized_sharpe")
    high_vol = ((stress.get("regime_proxy") or {}).get("high_vol_sharpe"))
    stress_text = f"10bps {_number(cost_10, 3)} / high-vol {_number(high_vol, 3)}"
    pool = alpha.get("pool") or {}
    pool_text = (
        f"max|corr| {_number(pool.get('max_abs_corr'), 3)} / "
        f"resid {_number(pool.get('residual_sharpe'), 3)} / "
        f"ΔSharpe {_number(pool.get('marginal_sharpe'), 3)}"
    )
    row_class = "has-series" if has_series else "no-series"
    disabled = "" if has_series else ' title="该 alpha 没有可用的 PnL recordset"'
    search_blob = " ".join(
        [
            str(alpha.get("name") or ""),
            str(alpha.get("id") or ""),
            str(alpha.get("expression") or ""),
            " ".join(parent_ids),
            " ".join(failure_codes),
            " ".join(repair_actions),
        ]
    ).lower()
    return f"""
    <tr class="alpha-row {row_class}" data-id="{alpha_id}" data-status="{html.escape(status, quote=True)}"
        data-effective="{'1' if effective else '0'}" data-search="{html.escape(search_blob, quote=True)}"{disabled}>
      <td class="id-cell"><code>{alpha_id}</code><div class="muted">{name}</div></td>
      <td class="expr-cell"><span title="{expression}">{expression_short}</span></td>
      <td class="lineage-cell">{lineage_text}</td>
      <td>{universe} / D{delay}<div class="muted">{neutralization}</div></td>
      <td>{sharpe}</td>
      <td>{fitness}</td>
      <td>{turnover}</td>
      <td>{returns}</td>
      <td>{drawdown}</td>
      <td>{_number(test_metrics.get('sharpe'), 3)}</td>
      <td>{_number(test_metrics.get('fitness'), 3)}</td>
      <td class="stats-cell">{html.escape(stats_text, quote=False)}</td>
      <td class="stress-cell">{html.escape(stress_text, quote=False)}</td>
      <td class="pool-cell">{html.escape(pool_text, quote=False)}</td>
      <td>{checks_text}<div class="muted">{pnl_days} PnL days</div></td>
      <td class="failure-cell"><span title="{html.escape(str(alpha.get('failure_summary') or ''), quote=True)}">{html.escape(failure_text, quote=False)}</span><div class="muted">{html.escape(repair_text, quote=False)}</div></td>
      <td class="muted">{search_text}<div>{trial_text}</div></td>
      <td><span class="badge {status_class}">{html.escape(status, quote=False)}</span></td>
      <td><span class="badge {effective_class}">{effective_label}</span></td>
      <td class="muted">{submitted}</td>
    </tr>
    """


def build_brain_dashboard(
    registry_path: Path = REGISTRY_PATH,
    output_path: Path | None = None,
) -> Path:
    registry = load_registry(registry_path)
    pnl_root = Path(registry_path).parent
    lineage = LineageGraph.load(pnl_root / "lineage.json")
    lineage.merge_registry(registry)
    for alpha in registry.get("alphas", []):
        if isinstance(alpha, dict) and alpha.get("id"):
            alpha["parent_ids"] = sorted(lineage.parents(str(alpha["id"])))
    failure_counts = apply_failure_classification(registry, lineage=lineage)
    statistics_summary = apply_statistics(
        registry,
        pnl_root=pnl_root,
        ledger_path=pnl_root / "search_ledger.jsonl",
    )
    stress_summary = apply_stress(registry, pnl_root=pnl_root)
    pool_summary = apply_pool_metrics(registry, pnl_root=pnl_root)
    ledger = ledger_summary(pnl_root / "search_ledger.jsonl")
    cache = cache_summary(pnl_root / "simulation_cache.json")
    feedback = feedback_summary(pnl_root / "feedback.jsonl")
    claim_files = sorted((pnl_root / "claims").glob("*/summary.json"))
    claim_results: list[dict[str, Any]] = []
    for claim_file in claim_files[-10:]:
        try:
            payload = json.loads(claim_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, list):
            claim_results.extend(item for item in payload if isinstance(item, dict))
    claim_gate_pass = sum(1 for item in claim_results if item.get("claim_gate_pass"))
    claim_support = [float(item.get("claim_support_mean") or 0.0) for item in claim_results]
    claim_summary = {
        "graphs": len(claim_results),
        "gate_pass": claim_gate_pass,
        "support_mean": float(sum(claim_support) / len(claim_support)) if claim_support else None,
    }
    alphas = [alpha for alpha in registry.get("alphas", []) if isinstance(alpha, dict)]
    alphas.sort(
        key=lambda alpha: (
            _status_rank(str(alpha.get("status") or "")),
            0 if alpha.get("effective") else 1,
            -float((alpha.get("metrics") or {}).get("sharpe") or -999.0),
            str(alpha.get("id") or ""),
        )
    )
    series: dict[str, dict[str, Any]] = {}
    rows: list[str] = []
    for alpha in alphas:
        data = _series_for(alpha, pnl_root)
        if data:
            series[str(alpha["id"])] = {
                "label": f"{alpha['id']} · {alpha.get('name') or 'unnamed'}",
                "status": str(alpha.get("status") or ""),
                "effective": bool(alpha.get("effective")),
                **data,
            }
        rows.append(_table_row(alpha, has_series=bool(data)))

    active_ids = [str(alpha["id"]) for alpha in alphas if str(alpha.get("status")) == "ACTIVE" and str(alpha["id"]) in series]
    effective_ids = [str(alpha["id"]) for alpha in alphas if alpha.get("effective") and str(alpha["id"]) in series]
    if active_ids:
        default_ids = active_ids
    elif effective_ids:
        default_ids = effective_ids[:10]
    else:
        default_ids = list(series)[:10]

    total = len(alphas)
    n_effective = sum(1 for alpha in alphas if alpha.get("effective"))
    n_active = sum(1 for alpha in alphas if str(alpha.get("status")) == "ACTIVE")
    n_series = len(series)
    generated_at = html.escape(str(registry.get("generated_at") or "—"))
    account = html.escape(str(registry.get("account") or "—"))
    plotly_js = get_plotlyjs()
    governance_html = (
        "<h2>研究治理（P0 / P1）</h2><div class=\"cards\">"
        f"<div class=\"card\"><b>{lineage.summary()['edges']}</b><span>谱系边</span></div>"
        f"<div class=\"card\"><b>{ledger['records']}</b><span>搜索账本记录</span></div>"
        f"<div class=\"card\"><b>{ledger['unique_trials']}</b><span>唯一试验</span></div>"
        f"<div class=\"card\"><b>{cache['entries']}</b><span>模拟缓存</span></div>"
        f"<div class=\"card\"><b>{statistics_summary.get('n_with_statistics', 0)}</b><span>统计修正</span></div>"
        f"<div class=\"card\"><b>{stress_summary.get('n_with_stress', 0)}</b><span>压力矩阵</span></div>"
        f"<div class=\"card\"><b>{pool_summary.get('n_with_pool_metrics', 0)}</b><span>因子池边际</span></div>"
        f"<div class=\"card\"><b>{feedback.get('records', 0)}</b><span>人工反馈</span></div>"
        f"<div class=\"card\"><b>{claim_summary['graphs']}</b><span>claim 图</span></div>"
        f"<div class=\"card\"><b>{claim_summary['gate_pass']}</b><span>claim gate 通过</span></div>"
        "</div><div class=\"note\">失败类型："
        + html.escape(json.dumps(failure_counts, ensure_ascii=False, sort_keys=True))
        + "</div><div class=\"note\">claim 平均支持度："
        + _number(claim_summary.get("support_mean"), 3)
        + "</div>"
    )
    table_body = "\n".join(rows) if rows else '<tr><td colspan="20">暂无 BRAIN alpha 数据，请先导入浏览器会话导出文件。</td></tr>'
    data_json = json.dumps(series, ensure_ascii=False)
    default_json = json.dumps(default_ids, ensure_ascii=False)

    template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BRAIN Single-Factor Research</title>
<style>
:root { color-scheme: dark; }
body { margin:0; padding:24px; background:#0b1020; color:#e6edf3; font-family:Arial,'Microsoft YaHei',sans-serif; }
h1 { margin:0 0 4px; font-size:24px; }
h2 { margin:28px 0 12px; font-size:18px; color:#9ecbff; }
.sub { color:#8b9bb4; margin-bottom:18px; }
.cards { display:flex; gap:12px; flex-wrap:wrap; }
.card { background:#121a2e; border:1px solid #24314d; border-radius:10px; padding:14px 18px; min-width:150px; }
.card b { display:block; font-size:22px; color:#7ee787; }
.card span { color:#8b9bb4; font-size:12px; }
.toolbar { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin:14px 0; }
button { background:#17233d; color:#dbe7ff; border:1px solid #2d4166; border-radius:7px; padding:7px 11px; cursor:pointer; }
button:hover { background:#22345a; }
input[type=search] { background:#0f1729; color:#e6edf3; border:1px solid #2d4166; border-radius:7px; padding:7px 10px; min-width:260px; }
table { width:100%; border-collapse:collapse; font-size:12px; }
th,td { border-bottom:1px solid #1f2c46; padding:8px 7px; text-align:left; vertical-align:top; }
th { color:#9ecbff; position:sticky; top:0; background:#0b1020; z-index:2; }
tr.alpha-row { cursor:pointer; }
tr.alpha-row:hover { background:#121c33; }
tr.selected { background:#163055 !important; }
tr.no-series { opacity:.55; cursor:not-allowed; }
.muted { color:#7f8fa9; font-size:11px; margin-top:3px; }
.expr-cell { max-width:430px; }
.lineage-cell { max-width:190px; }
.failure-cell { max-width:220px; }
.stats-cell, .stress-cell, .pool-cell { max-width:210px; }
.expr-cell span { display:block; max-height:54px; overflow:hidden; color:#c9d8ef; }
code { color:#ffd479; }
.badge { display:inline-block; border-radius:20px; padding:2px 8px; font-size:11px; }
.badge.active { background:#123d2a; color:#7ee787; }
.badge.submitted { background:#16325c; color:#9ecbff; }
.badge.draft { background:#2a2f3e; color:#b7c3d6; }
.badge.yes { background:#123d2a; color:#7ee787; }
.badge.candidate { background:#3b3215; color:#ffd479; }
.badge.no { background:#3a1d24; color:#ff9b9b; }
.note { color:#8b9bb4; font-size:12px; line-height:1.6; }
#pnlChart { width:100%; height:520px; background:#0f1729; border:1px solid #24314d; border-radius:10px; }
a { color:#7cc4ff; }
</style>
</head>
<body>
<h1>BRAIN 单因子研究看板</h1>
<div class="sub">股票池、PnL 曲线和指标直接来自 WorldQuant BRAIN；本地只做记录、筛选和展示。账户 <b>__ACCOUNT__</b> · 导入时间 __GENERATED__</div>
<div class="cards">
  <div class="card"><b>__TOTAL__</b><span>历史 alpha</span></div>
  <div class="card"><b>__EFFECTIVE__</b><span>有效（checks 全过或 ACTIVE）</span></div>
  <div class="card"><b>__ACTIVE__</b><span>ACTIVE</span></div>
  <div class="card"><b>__SERIES__</b><span>有 PnL 曲线</span></div>
</div>
__GOVERNANCE__
<h2>单因子 PnL</h2>
<div class="note">曲线为 BRAIN PnL 的归一化值：<code>1 + PnL / book size</code>（recordset 已是累计 PnL），不是本地 S&amp;P 500 Top-50 NAV。默认显示 ACTIVE；点击表格行可切换曲线。数据包含平台 recordset 的 IS/OS 区间。</div>
<div class="toolbar">
  <button onclick="selectMode('active')">显示 ACTIVE</button>
  <button onclick="selectMode('effective')">显示有效</button>
  <button onclick="selectMode('series')">显示有曲线</button>
  <button onclick="selectMode('clear')">清空</button>
  <input id="search" type="search" placeholder="搜索 ID / 名称 / 表达式" oninput="applyFilter()">
</div>
<div id="pnlChart"></div>
<h2>全部历史 alpha</h2>
<div class="toolbar">
  <button onclick="setTableFilter('all')">全部</button>
  <button onclick="setTableFilter('effective')">仅有效</button>
  <button onclick="setTableFilter('active')">仅 ACTIVE</button>
  <span class="muted" id="rowCount"></span>
  <a href="/legacy" style="margin-left:auto">旧版本地 S&amp;P 500 看板（legacy）</a>
</div>
<table>
<thead><tr>
<th>ID / 名称</th><th>表达式</th><th>谱系</th><th>Universe / Delay</th><th>Sharpe</th><th>Fitness</th><th>Turnover</th><th>Returns</th><th>Drawdown</th><th>OOS Sharpe</th><th>OOS Fitness</th><th>统计修正</th><th>压力</th><th>因子池边际</th><th>Checks</th><th>失败 / 修复</th><th>搜索批次</th><th>状态</th><th>有效性</th><th>提交时间</th>
</tr></thead>
<tbody>
__ROWS__
</tbody>
</table>
<script>__PLOTLY_JS__</script>
<script>
const SERIES = __SERIES_JSON__;
let selected = new Set(__DEFAULT_JSON__);
let tableMode = 'all';
function renderChart() {
  if (!Object.keys(SERIES).length) {
    document.getElementById('pnlChart').innerHTML = '<div class="note" style="padding:20px">暂无可绘制的 PnL 数据。</div>';
    return;
  }
  const traces = [];
  for (const id of selected) {
    const s = SERIES[id];
    if (!s) continue;
    traces.push({
      x: s.dates, y: s.values, type: 'scatter', mode: 'lines',
      name: s.label, hovertemplate: '%{x}<br>' + s.label + '<br>NAV %{y:.3f}<extra></extra>'
    });
  }
  const layout = {
    template: 'plotly_dark', paper_bgcolor: '#0f1729', plot_bgcolor: '#0f1729',
    margin: {l: 50, r: 20, t: 30, b: 40},
    xaxis: {title: 'Date'}, yaxis: {title: 'Normalized cumulative PnL'},
    legend: {orientation: 'h', y: -0.18, font: {size: 10}},
    hovermode: 'closest'
  };
  Plotly.newPlot('pnlChart', traces, layout, {responsive: true, displaylogo: false});
}
function selectMode(mode) {
  if (mode === 'active') selected = new Set(Object.keys(SERIES).filter(id => (SERIES[id].status || '') === 'ACTIVE'));
  else if (mode === 'effective') selected = new Set(Object.keys(SERIES).filter(id => (SERIES[id].effective === true)));
  else if (mode === 'series') selected = new Set(Object.keys(SERIES));
  else selected = new Set();
  if (!selected.size && mode === 'active') selected = new Set(Object.keys(SERIES).slice(0, 10));
  renderChart();
  updateSelectedRows();
}
function toggleSeries(id) {
  if (!SERIES[id]) return;
  if (selected.has(id)) selected.delete(id); else selected.add(id);
  renderChart();
  updateSelectedRows();
}
function updateSelectedRows() {
  document.querySelectorAll('tr.alpha-row').forEach(row => {
    row.classList.toggle('selected', selected.has(row.dataset.id));
  });
}
function applyFilter() {
  const q = (document.getElementById('search').value || '').toLowerCase().trim();
  let shown = 0;
  document.querySelectorAll('tr.alpha-row').forEach(row => {
    const effective = row.dataset.effective === '1';
    const active = row.dataset.status === 'ACTIVE';
    const modeOk = tableMode === 'all' || (tableMode === 'effective' && effective) || (tableMode === 'active' && active);
    const searchOk = !q || (row.dataset.search || '').includes(q);
    const ok = modeOk && searchOk;
    row.style.display = ok ? '' : 'none';
    if (ok) shown++;
  });
  document.getElementById('rowCount').textContent = '显示 ' + shown + ' / ' + document.querySelectorAll('tr.alpha-row').length;
}
function setTableFilter(mode) { tableMode = mode; applyFilter(); }
document.querySelectorAll('tr.alpha-row').forEach(row => {
  row.addEventListener('click', () => {
    if (row.classList.contains('no-series')) return;
    toggleSeries(row.dataset.id);
  });
});
renderChart();
updateSelectedRows();
applyFilter();
</script>
</body>
</html>"""
    html_text = (
        template.replace("__ACCOUNT__", account)
        .replace("__GENERATED__", generated_at)
        .replace("__TOTAL__", str(total))
        .replace("__EFFECTIVE__", str(n_effective))
        .replace("__ACTIVE__", str(n_active))
        .replace("__SERIES__", str(n_series))
        .replace("__GOVERNANCE__", governance_html)
        .replace("__ROWS__", table_body)
        .replace("__PLOTLY_JS__", plotly_js)
        .replace("__SERIES_JSON__", data_json)
        .replace("__DEFAULT_JSON__", default_json)
    )
    target = Path(output_path) if output_path else BRAIN_ROOT / "dashboard.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html_text, encoding="utf-8")
    return target
