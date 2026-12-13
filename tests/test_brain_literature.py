from __future__ import annotations

import json

from alpha_agent.brain.literature import (
    BrainLiteratureReviewAgent,
    classify_source,
    parse_duckduckgo_results,
)


class FakeClient:
    def chat(self, messages, **kwargs):
        text = messages[-1]["content"]
        if "Generate 4 concise English queries" in text:
            return json.dumps({"academic": ["academic query"], "industry": ["broker query"]}), None
        if "Score the economic intuition" in text:
            return json.dumps(
                {
                    "economic_score": 0.62,
                    "mechanism_match": "supported mechanism",
                    "supporting_sources": [1, 2],
                    "contradicting_sources": [],
                    "evidence_summary": "supported",
                    "decision": "accept",
                }
            ), None
        raise AssertionError(f"unexpected prompt: {text[:100]}")


def _academic(query, per_page):
    return [
        {
            "id": "https://openalex.org/W1",
            "doi": "https://doi.org/10.1/test",
            "title": "Operating profitability and returns",
            "year": 2020,
            "abstract": "Evidence on profitability anomalies.",
            "cited_by_count": 100,
            "source": "Journal of Finance",
            "source_type": "academic",
            "url": "https://doi.org/10.1/test",
        }
    ]


def _web(query, per_page):
    return [
        {
            "title": "Quality investing research note",
            "url": "https://www.msci.com/research/quality",
            "snippet": "A public research note on quality and profitability factors.",
            "source": "msci.com",
            "source_type": "broker_research",
        }
    ]


def test_parse_duckduckgo_results():
    page = """
    <a rel="nofollow" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Freport&amp;rut=x" class='result-link'>Example research</a>
    <td class='result-snippet'>A public research note.</td>
    """
    results = parse_duckduckgo_results(page, "quality")
    assert results[0]["url"] == "https://example.com/report"
    assert results[0]["title"] == "Example research"
    assert results[0]["snippet"] == "A public research note."


def test_classify_source():
    assert classify_source("https://www.nber.org/papers/w1") == "academic"
    assert classify_source("https://www.goldmansachs.com/insights/report") == "broker_research"
    assert classify_source("https://www.bis.org/publ/work1.pdf") == "public_research"
    assert classify_source("https://example.com/article", "market commentary") == "web"


def test_brain_literature_accept_with_credible_sources(tmp_path):
    agent = BrainLiteratureReviewAgent(
        FakeClient(),
        min_score=0.50,
        academic_search_fn=_academic,
        web_search_fn=_web,
    )
    result = agent.review(
        {
            "family": "profitability",
            "expression": "rank(operating_income / cap)",
            "hypothesis": "Profitable firms outperform.",
            "rationale": "Profitability premium.",
        }
    )
    assert result["economic_score"] >= 0.50
    assert result["credible_source_count"] == 2
    assert result["decision"] == "accept"


def test_brain_literature_rejects_media_only():
    def media_only(query, per_page):
        return [
            {
                "title": "A blog post",
                "url": "https://medium.com/some-post",
                "snippet": "An opinion.",
                "source": "medium.com",
                "source_type": "media",
            }
        ]

    class HighScoreClient(FakeClient):
        def chat(self, messages, **kwargs):
            text = messages[-1]["content"]
            if "Generate 4 concise English queries" in text:
                return json.dumps({"academic": ["a"], "industry": ["b"]}), None
            if "Score the economic intuition" in text:
                return json.dumps(
                    {
                        "economic_score": 0.8,
                        "mechanism_match": "some",
                        "supporting_sources": [1],
                        "contradicting_sources": [],
                        "evidence_summary": "some",
                        "decision": "accept",
                    }
                ), None
            raise AssertionError(text)

    agent = BrainLiteratureReviewAgent(
        HighScoreClient(),
        min_score=0.50,
        academic_search_fn=lambda query, per_page: [],
        web_search_fn=media_only,
    )
    result = agent.review(
        {
            "family": "test",
            "expression": "rank(close)",
            "hypothesis": "Price trend.",
            "rationale": "Trend.",
        }
    )
    assert result["economic_score"] <= 0.45
    assert result["decision"] == "reject"
