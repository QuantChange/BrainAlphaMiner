from __future__ import annotations

import pandas as pd

from alpha_agent.data.sec import companyfacts_to_pit_facts, fundamentals_as_of


def test_companyfacts_are_aligned_by_filed_date() -> None:
    payload = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "val": 100.0,
                                "accn": "0001",
                                "fy": 2023,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2024-02-01",
                            },
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "val": 110.0,
                                "accn": "0002",
                                "fy": 2023,
                                "fp": "FY",
                                "form": "10-K/A",
                                "filed": "2024-03-01",
                            },
                        ]
                    }
                }
            }
        }
    }
    facts = companyfacts_to_pit_facts("TEST", 1, payload)
    early = fundamentals_as_of(facts, "TEST", "2024-02-15", ["Revenues"])
    late = fundamentals_as_of(facts, "TEST", "2024-03-15", ["Revenues"])
    assert early["value"].iloc[-1] == 100.0
    assert late["value"].iloc[-1] == 110.0
