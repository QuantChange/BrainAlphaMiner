from __future__ import annotations

from alpha_agent.brain.scan import generate_scan_candidates


def test_scan_generates_structured_field_candidates():
    catalog = {
        "fields": [
            {
                "id": "operating_income",
                "description": "Operating income",
                "type": "MATRIX",
                "coverage": 0.9,
                "user_count": 100,
                "dataset": "Fundamental",
                "semantic_tags": ["quality", "value"],
                "usable_matrix": True,
            },
            {
                "id": "scl12_sentiment",
                "description": "News sentiment",
                "type": "MATRIX",
                "coverage": 0.8,
                "user_count": 50,
                "dataset": "Sentiment",
                "semantic_tags": ["sentiment"],
                "usable_matrix": True,
            },
        ]
    }
    candidates = generate_scan_candidates(catalog, max_fields_per_tag=5, max_candidates=50)
    assert candidates
    assert any("ts_rank(operating_income" in candidate["expression"] for candidate in candidates)
    assert any("scl12_sentiment" in candidate["expression"] for candidate in candidates)
    assert all("scan" in candidate for candidate in candidates)
