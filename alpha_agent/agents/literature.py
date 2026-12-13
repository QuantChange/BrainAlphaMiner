from __future__ import annotations

import json
import os
import time
from hashlib import sha1
from pathlib import Path
from typing import Any, Callable

import requests

OPENALEX_WORKS_URL = "https://api.openalex.org/works"


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not inverted_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, indexes in inverted_index.items():
        positions.extend((index, word) for index in indexes)
    return " ".join(word for _, word in sorted(positions))


def search_openalex(query: str, per_page: int = 5, max_retries: int = 4) -> list[dict[str, Any]]:
    params = {
        "search": query,
        "per-page": per_page,
        "select": "id,doi,display_name,publication_year,abstract_inverted_index,cited_by_count,authorships,primary_location",
    }
    api_key = os.getenv("OPENALEX_API_KEY")
    if api_key:
        params["api_key"] = api_key
    mailto = os.getenv("OPENALEX_MAILTO")
    if mailto:
        params["mailto"] = mailto
    headers = {"User-Agent": "agent-alpha-research/1.0"}
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = requests.get(OPENALEX_WORKS_URL, params=params, headers=headers, timeout=45)
        except requests.RequestException as exc:
            last_error = exc
            if attempt == max_retries - 1:
                raise
            time.sleep(min(2**attempt, 8))
            continue
        if response.status_code == 429 or response.status_code >= 500:
            retry_after = response.headers.get("Retry-After")
            try:
                wait = float(retry_after) if retry_after else float(min(2**attempt, 8))
            except (TypeError, ValueError):
                wait = float(min(2**attempt, 8))
            last_error = requests.HTTPError(f"HTTP {response.status_code} from OpenAlex")
            if attempt == max_retries - 1:
                raise last_error
            time.sleep(min(max(wait, 1.0), 15.0))
            continue
        response.raise_for_status()
        results = []
        for item in response.json().get("results", []):
            authors = [
                authorship.get("author", {}).get("display_name", "")
                for authorship in item.get("authorships", [])[:5]
            ]
            source = (item.get("primary_location") or {}).get("source") or {}
            results.append(
                {
                    "id": item.get("id"),
                    "doi": item.get("doi"),
                    "title": item.get("display_name", ""),
                    "year": item.get("publication_year"),
                    "abstract": reconstruct_abstract(item.get("abstract_inverted_index")),
                    "cited_by_count": item.get("cited_by_count", 0),
                    "authors": authors,
                    "source": source.get("display_name", ""),
                }
            )
        return results
    raise last_error or RuntimeError("OpenAlex request failed")


class LiteratureReviewAgent:
    def __init__(
        self,
        client: Any,
        search_fn: Callable[[str, int], list[dict[str, Any]]] = search_openalex,
        output_dir: Path | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.client = client
        self.search_fn = search_fn
        self.output_dir = output_dir
        self.cache_dir = cache_dir

    def _synthesize_hypothesis(self, candidate: dict[str, str]) -> dict[str, str]:
        messages = [
            {
                "role": "system",
                "content": "You explain factor expressions as testable economic mechanisms. Return JSON only.",
            },
            {
                "role": "user",
                "content": f"""
Factor family: {candidate.get('family', '')}
Factor expression: {candidate.get('expression', '')}

Write a concise economic hypothesis and rationale for this factor. Do not claim empirical results.
Return: {{"hypothesis": "...", "rationale": "..."}}
""",
            },
        ]
        content, _ = self.client.chat(messages, temperature=0.0, max_tokens=600, json_mode=True, thinking=False)
        payload = json.loads(content)
        return {
            "hypothesis": str(payload.get("hypothesis", "")),
            "rationale": str(payload.get("rationale", "")),
        }

    def _propose_queries(self, candidate: dict[str, str]) -> list[str]:
        messages = [
            {
                "role": "system",
                "content": "You design concise academic literature search queries. Return JSON only.",
            },
            {
                "role": "user",
                "content": f"""
Candidate factor:
- hypothesis: {candidate.get('hypothesis', '')}
- expression: {candidate.get('expression', '')}
- family: {candidate.get('family', '')}
- rationale: {candidate.get('rationale', '')}

Generate 3 English academic search queries that test whether this mechanism is supported by economics/finance literature.
Return: {{"queries": ["query 1", "query 2", "query 3"]}}
""",
            },
        ]
        content, _ = self.client.chat(messages, temperature=0.0, max_tokens=500, json_mode=True, thinking=False)
        payload = json.loads(content)
        queries = [str(query) for query in payload.get("queries", []) if str(query).strip()]
        return queries[:3]

    def _score_evidence(self, candidate: dict[str, str], evidence: list[dict[str, Any]]) -> dict[str, Any]:
        evidence_text = "\n".join(
            f"[{index}] {item['title']} ({item['year']}) - {item['source']}\nAbstract: {item['abstract'][:800]}"
            for index, item in enumerate(evidence, 1)
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a skeptical financial economist. Evaluate whether the candidate factor's mechanism "
                    "is supported by the provided literature. The exact expression need not appear in the literature; "
                    "judge whether its economic components and mechanism are consistent with established findings. "
                    "Do not invent citations. Return JSON only."
                ),
            },
            {
                "role": "user",
                "content": f"""
Candidate:
- hypothesis: {candidate.get('hypothesis', '')}
- expression: {candidate.get('expression', '')}
- family: {candidate.get('family', '')}
- rationale: {candidate.get('rationale', '')}

Literature evidence:
{evidence_text}

Score the economic intuition from 0 to 1:
- 0.0-0.2: contradicted, implausible, or no relevant mechanism
- 0.3-0.5: only weak/indirect support
- 0.6-0.8: credible component-level support for a novel combination
- 0.9-1.0: strong direct and replicated evidence

Do not penalize novelty merely because the exact formula has not been tested. Penalize missing economic logic, contradictory evidence, or unsupported components.
Return:
{{
  "economic_score": 0.0,
  "mechanism_match": "one paragraph",
  "supporting_papers": [1, 2],
  "contradicting_papers": [],
  "evidence_summary": "one paragraph",
  "decision": "accept or reject"
}}
""",
            },
        ]
        content, _ = self.client.chat(messages, temperature=0.0, max_tokens=1500, json_mode=True, thinking=False)
        payload = json.loads(content)
        score = max(0.0, min(1.0, float(payload.get("economic_score", 0.0))))
        supporting = [index for index in payload.get("supporting_papers", []) if isinstance(index, int)]
        contradicting = [index for index in payload.get("contradicting_papers", []) if isinstance(index, int)]
        rule_applied = ""
        if len(supporting) >= 3 and not contradicting and score < 0.6:
            score = 0.6
            rule_applied = "support>=3, contradictions=0 -> floor 0.60"
        elif len(supporting) <= 1 and contradicting:
            score = min(score, 0.35)
            rule_applied = "support<=1 with contradictions -> cap 0.35"
        payload["economic_score_raw"] = float(payload.get("economic_score", 0.0))
        payload["economic_score"] = score
        payload["evidence_rule_applied"] = rule_applied
        return payload

    def review(self, candidate: dict[str, str]) -> dict[str, Any]:
        candidate = dict(candidate)
        if not candidate.get("hypothesis") or candidate.get("hypothesis", "").lower() == "nan":
            candidate.update(self._synthesize_hypothesis(candidate))
        cache_key = sha1(
            f"{candidate.get('expression', '')}|{candidate.get('hypothesis', '')}|{candidate.get('family', '')}".encode("utf-8")
        ).hexdigest()
        cache_path = self.cache_dir / f"{cache_key}.json" if self.cache_dir else None
        if cache_path and cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))
        queries = self._propose_queries(candidate)
        evidence: list[dict[str, Any]] = []
        seen: set[str] = set()
        search_errors: list[dict[str, str]] = []
        for query_index, query in enumerate(queries):
            if query_index:
                time.sleep(0.35)
            try:
                items = self.search_fn(query, 5)
            except Exception as exc:  # noqa: BLE001 - one failed query should not abort the candidate review
                search_errors.append({"query": query, "error": f"{type(exc).__name__}: {exc}"})
                continue
            for item in items:
                key = item.get("doi") or item.get("id") or item.get("title")
                if key and key not in seen:
                    evidence.append(item)
                    seen.add(key)
        result: dict[str, Any] = {
            "candidate": candidate,
            "queries": queries,
            "evidence": evidence,
            "search_errors": search_errors,
        }
        if not evidence:
            result.update(
                {
                    "economic_score": 0.0,
                    "mechanism_match": "No literature evidence retrieved.",
                    "supporting_papers": [],
                    "contradicting_papers": [],
                    "evidence_summary": "No evidence.",
                    "decision": "reject",
                }
            )
        else:
            result.update(self._score_evidence(candidate, evidence))
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            name = candidate.get("family", "factor").replace(" ", "_")
            (self.output_dir / f"literature_{name}.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            if not (search_errors and not evidence):
                cache_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result
