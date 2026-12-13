from __future__ import annotations

import json

from alpha_agent.brain.dashboard import build_brain_dashboard
from alpha_agent.brain.store import ingest_browser_export


def test_build_brain_dashboard_contains_history_and_pnl(tmp_path):
    export = {
        "account": "TEST",
        "alphas": [
            {
                "alpha": {
                    "id": "A1",
                    "name": "momentum test",
                    "status": "ACTIVE",
                    "settings": {"universe": "TOP1000", "delay": 1, "neutralization": "SUBINDUSTRY"},
                    "regular": {"code": "rank(ts_delta(close, 20))"},
                    "is": {
                        "bookSize": 20_000_000,
                        "sharpe": 1.5,
                        "fitness": 1.2,
                        "turnover": 0.1,
                        "returns": 0.08,
                        "drawdown": 0.04,
                        "checks": [{"name": "LOW_SHARPE", "result": "PASS", "value": 1.5, "limit": 1.25}],
                    },
                },
                "pnl": {"records": [["2024-01-01", 0.0], ["2024-01-02", 1_000_000.0]]},
            }
        ],
    }
    export_path = tmp_path / "export.json"
    registry_path = tmp_path / "registry.json"
    output_path = tmp_path / "dashboard.html"
    export_path.write_text(json.dumps(export), encoding="utf-8")
    ingest_browser_export(export_path, registry_path=registry_path)

    result = build_brain_dashboard(registry_path=registry_path, output_path=output_path)
    html = result.read_text(encoding="utf-8")
    assert "BRAIN 单因子研究看板" in html
    assert "A1" in html
    assert "momentum test" in html
    assert "rank(ts_delta(close, 20))" in html
    assert "1 + PnL / book size" in html
    assert output_path.exists()
