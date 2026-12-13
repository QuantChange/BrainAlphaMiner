from __future__ import annotations

from alpha_agent.brain.lineage import LineageGraph, expression_skeleton


def _alpha(alpha_id: str, expression: str, status: str = "UNSUBMITTED"):
    return {"id": alpha_id, "expression": expression, "status": status, "name": alpha_id}


def test_lineage_edges_and_queries(tmp_path):
    graph = LineageGraph()
    for alpha in [
        _alpha("root", "ts_rank(operating_income / cap, 125)", "ACTIVE"),
        _alpha("child", "ts_rank(operating_income / cap, 180)"),
        _alpha("grandchild", "ts_rank(operating_income / cap, 252)"),
    ]:
        graph.add_node(alpha)
    assert graph.add_edge("root", "child", {"125": 180})
    assert graph.add_edge("child", "grandchild", {"180": 252})
    assert graph.add_edge("root", "child") is False
    assert graph.parents("child") == ["root"]
    assert graph.children("root") == ["child"]
    assert graph.ancestors("grandchild") == ["child", "root"]
    assert graph.descendants("root") == ["child", "grandchild"]
    assert graph.summary()["edges"] == 2
    path = graph.save(tmp_path / "lineage.json")
    loaded = LineageGraph.load(path)
    assert loaded.parents("grandchild") == ["child"]


def test_skeleton_inference_links_numeric_variants():
    registry = {
        "alphas": [
            _alpha("root", "ts_rank(operating_income / cap, 125)", "ACTIVE"),
            _alpha("variant", "ts_rank(operating_income / cap, 180)"),
            _alpha("other", "rank(close)"),
        ]
    }
    graph = LineageGraph()
    graph.merge_registry(registry)
    assert expression_skeleton("ts_rank(close, 20)") == expression_skeleton("ts_rank(close, 40)")
    assert graph.infer_skeleton_edges(registry) == 1
    assert graph.parents("variant") == ["root"]
