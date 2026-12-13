from __future__ import annotations

from alpha_agent.brain.fields import build_catalog, catalog_summary, semantic_tags, usable_fields


def test_build_catalog_normalizes_and_tags_fields():
    raw = {
        "count": 2,
        "results": [
            {
                "id": "anl4_epsr_flag",
                "description": "Analyst EPS revision flag",
                "type": "MATRIX",
                "coverage": 0.9,
                "userCount": 100,
                "dataset": {"name": "Analyst"},
                "category": {"name": "Analyst"},
                "subcategory": {"name": "Revision"},
            },
            {
                "id": "anl4_total_rec",
                "description": "Analyst recommendation event",
                "type": "VECTOR",
                "coverage": 0.8,
                "userCount": 10,
                "dataset": {"name": "Analyst"},
                "category": {"name": "Analyst"},
                "subcategory": {"name": "Recommendation"},
            },
        ],
    }
    catalog = build_catalog(raw)
    assert catalog["count"] == 2
    assert catalog["fields"][0]["usable_matrix"] is True
    assert "analyst" in catalog["fields"][0]["semantic_tags"]
    assert catalog["fields"][1]["usable_matrix"] is False
    assert catalog_summary(catalog)["usable_matrix"] == 1
    assert usable_fields(catalog, min_coverage=0.5)[0]["id"] == "anl4_epsr_flag"


def test_semantic_tags_cover_multiple_mechanisms():
    tags = semantic_tags({"id": "implied_volatility_call_120", "description": "option implied volatility", "dataset": "Option"})
    assert "option" in tags
    assert "volatility" in tags
