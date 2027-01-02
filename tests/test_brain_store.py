from __future__ import annotations

import json

from alpha_agent.brain.store import ingest_browser_export, load_pnl, load_registry


def _alpha(alpha_id: str, status: str, checks: list[dict[str, object]]) -> dict[str, object]:
    return {
        "id": alpha_id,
        "name": f"name-{alpha_id}",
        "status": status,
        "settings": {"universe": "TOP1000", "delay": 1, "neutralization": "SUBINDUSTRY"},
        "regular": {"code": f"rank(close + {alpha_id})"},
        "is": {
            "bookSize": 20_000_000,
            "sharpe": 1.5,
            "fitness": 1.2,
            "turnover": 0.1,
            "returns": 0.08,
            "drawdown": 0.04,
            "checks": checks,
        },
    }


def test_ingest_browser_export_writes_pnl_and_flags(tmp_path):
    export = {
        "account": "TEST",
        "alphas": [
            {
                "alpha": _alpha(
                    "A1",
                    "ACTIVE",
                    [{"name": "LOW_SHARPE", "result": "PASS", "value": 1.5, "limit": 1.25}],
                ),
                "pnl": {"records": [["2024-01-01", 0.0], ["2024-01-02", 1_000_000.0]]},
            },
            {
                "alpha": _alpha(
                    "A2",
                    "UNSUBMITTED",
                    [
                        {"name": "LOW_SHARPE", "result": "PASS", "value": 1.5, "limit": 1.25},
                        {"name": "SELF_CORRELATION", "result": "PENDING"},
                    ],
                ),
                "pnl": {"records": [["2024-01-01", 0.0], ["2024-01-02", 500_000.0]]},
            },
        ],
    }
    export_path = tmp_path / "export.json"
    registry_path = tmp_path / "registry.json"
    export_path.write_text(json.dumps(export), encoding="utf-8")

    summary = ingest_browser_export(export_path, registry_path=registry_path)
    assert summary["count"] == 2
    assert summary["added"] == 2
    assert summary["without_pnl"] == 0

    registry = load_registry(registry_path)
    by_id = {alpha["id"]: alpha for alpha in registry["alphas"]}
    assert by_id["A1"]["effective"] is True
    assert by_id["A1"]["candidate"] is False
    assert by_id["A2"]["effective"] is False
    assert by_id["A2"]["candidate"] is True
    assert by_id["A2"]["checks_pending"] is True
    assert by_id["A2"]["pnl_path"] == "pnl/A2.csv"
    assert (tmp_path / "pnl" / "A2.csv").exists()
    assert load_pnl("pnl/A2.csv", root=tmp_path) == [
        ("2024-01-01", 0.0),
        ("2024-01-02", 500_000.0),
    ]


def test_ingest_keeps_the_submitted_expression_when_the_platform_rewrites_it(tmp_path):
    import json

    from alpha_agent.brain.store import ingest_browser_export, load_registry

    submitted = "group_neutralize(rank(ts_rank(alias_field, 250)), subindustry)"
    stored = "group_neutralize(rank(ts_rank(canonical_field, 250)), subindustry)"
    export = tmp_path / "export.json"
    export.write_text(
        json.dumps(
            {
                "source": "test",
                "alphas": [
                    {
                        "alpha": {
                            "id": "A1",
                            "regular": {"code": stored},
                            "is": {"checks": [], "sharpe": 1.2},
                            "settings": {},
                        },
                        "pnl": None,
                        "submitted_expression": submitted,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    registry_path = tmp_path / "registry.json"
    ingest_browser_export(export, registry_path=registry_path)
    alpha = load_registry(registry_path)["alphas"][0]
    assert alpha["expression"] == stored
    assert alpha["submitted_expression"] == submitted
