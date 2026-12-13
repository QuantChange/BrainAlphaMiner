from __future__ import annotations

import pandas as pd
import pytest

from alpha_agent.data.fred import _parse_fred_api, _parse_fred_csv, download_fred_vintage


def test_parse_fred_csv() -> None:
    frame = _parse_fred_csv("date,value\n2020-01-01,1.5\n2020-01-02,.\n", "DGS2")
    assert len(frame) == 2
    assert pd.isna(frame["value"].iloc[1])
    assert frame["series_id"].iloc[0] == "DGS2"


def test_parse_fred_api() -> None:
    payload = {"observations": [{"date": "2020-01-01", "value": "1.5"}, {"date": "2020-01-02", "value": "."}]}
    frame = _parse_fred_api(payload, "DGS2", "2020-01-01")
    assert len(frame) == 2
    assert frame["vintage"].iloc[0] == "2020-01-01"


def test_vintage_requires_key(tmp_path) -> None:
    with pytest.raises(ValueError):
        download_fred_vintage("DGS2", "2020-01-01", tmp_path, "")
