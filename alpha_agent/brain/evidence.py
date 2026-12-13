from __future__ import annotations

import json
import re
import time
import urllib.parse
from hashlib import sha1
from pathlib import Path
from typing import Any, Callable

from alpha_agent.brain.literature import search_academic, search_public_web

CLAIM_CACHE_PREFIX = "claims_v5"
RELEVANCE_TERMS = {
    "alpha", "asset", "earnings", "equity", "factor", "finance", "financial", "fund",
    "investment", "market", "momentum", "option", "portfolio", "profit", "quality",
    "return", "risk", "stock", "valuation", "volatility", "liquidity", "implied",
}
IRRELEVANT_TERMS = {
    "signal messaging", "lecture notes", "course syllabus", "definition of", "english meaning",
    "dictionary", "car hire", "enterprise rent", "free pick up", "encyclopedia",
}
TRUSTED_WEB_DOMAINS = {
    "aqr.com", "blackrock.com", "fidelity.com", "ftserussell.com", "goldmansachs.com",
    "jpmorgan.com", "msci.com", "morganstanley.com", "pimco.com", "researchaffiliates.com",
    "robeco.com", "spglobal.com", "ubs.com", "vanguard.com", "bis.org", "imf.org",
    "worldbank.org", "federalreserve.gov", "ecb.europa.eu", "nber.org", "ssrn.com",
}


def _json_or_fallback(content: str, fallback: dict[str, Any]) -> dict[str, Any]:
    try:
        payload = json.loads(content)
        return payload if isinstance(payload, dict) else fallback
    except (TypeError, json.JSONDecodeError):
        return fallback


def _is_relevant(item: dict[str, Any], claim: dict[str, Any]) -> bool:
    text = " ".join(
        str(item.get(key) or "") for key in ("title", "snippet", "abstract", "source", "url")
    ).lower()
    if any(term in text for term in IRRELEVANT_TERMS):
        return False
    source_type = str(item.get("source_type") or "web").lower()
    if source_type in {"web", "media"}:
        domain = urllib.parse.urlparse(str(item.get("url") or "")).netloc.lower()
        domain = domain[4:] if domain.startswith("www.") else domain
        if not any(domain == trusted or domain.endswith("." + trusted) for trusted in TRUSTED_WEB_DOMAINS):
            return False
    claim_text = str(claim.get("claim") or "").lower()
    terms = set(RELEVANCE_TERMS) | {
        token for token in re.findall(r"[a-z]{4,}", claim_text) if token not in {"that", "this", "with", "from"}
    }
    return any(term in text for term in terms)


class ClaimEvidenceGraph:
    def __init__(
        self,
        client: Any,
        academic_search_fn: Callable[[str, int], list[dict[str, Any]]] = search_academic,
        web_search_fn: Callable[[str, int], list[dict[str, Any]]] = search_public_web,
        output_dir: Path | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.client = client
        self.academic_search_fn = academic_search_fn
        self.web_search_fn = web_search_fn
        self.output_dir = output_dir
        self.cache_dir = cache_dir

    def decompose(self, candidate: dict[str, Any]) -> list[dict[str, Any]]:
        messages = [
            {
                "role": "system",
                "content": (
                    "You decompose a quantitative factor hypothesis into a small set of falsifiable claims. "
                    "Each claim must be testable, economically meaningful, and tied to the expression or its data. "
                    "Return JSON only."
                ),
            },
            {
                "role": "user",
                "content": f"""
Candidate:
- family: {candidate.get('family', '')}
- expression: {candidate.get('expression', '')}
- hypothesis: {candidate.get('hypothesis', '')}
- rationale: {candidate.get('rationale', '')}

Return 2 to 5 claims. Each claim must include two search queries: one academic and one public industry/broker query. Queries must contain finance/equity/factor terms and must not be generic definitions.
{{"claims": [{{"claim_id": "C1", "claim": "...", "prediction": "...", "required_fields": ["..."], "academic_query": "...", "industry_query": "..."}}]}}
""",
            },
        ]
        try:
            content, _ = self.client.chat(messages, temperature=0.0, max_tokens=1200, json_mode=True, thinking=False)
            payload = _json_or_fallback(content, {})
            claims = payload.get("claims", [])
        except Exception:  # noqa: BLE001 - deterministic fallback keeps the pipeline usable
            claims = []
        cleaned: list[dict[str, Any]] = []
        for index, item in enumerate(claims if isinstance(claims, list) else [], 1):
            if not isinstance(item, dict):
                continue
            claim = str(item.get("claim") or "").strip()
            if not claim:
                continue
            cleaned.append(
                {
                    "claim_id": str(item.get("claim_id") or f"C{index}"),
                    "claim": claim,
                    "prediction": str(item.get("prediction") or ""),
                    "required_fields": [str(field) for field in item.get("required_fields", []) if str(field).strip()],
                    "academic_query": str(item.get("academic_query") or ""),
                    "industry_query": str(item.get("industry_query") or ""),
                }
            )
        if not cleaned:
            cleaned.append(
                {
                    "claim_id": "C1",
                    "claim": str(candidate.get("hypothesis") or "The expression captures a predictive mechanism."),
                    "prediction": "The signal should have positive out-of-sample predictive power.",
                    "required_fields": [],
                    "academic_query": "",
                    "industry_query": "",
                }
            )
        return cleaned[:5]

    def _queries(self, claim: dict[str, Any]) -> dict[str, str]:
        text = str(claim.get("claim") or "")
        academic = str(claim.get("academic_query") or "").strip()
        industry = str(claim.get("industry_query") or "").strip()
        return {
            "academic": academic or f"equity factor stock returns {text} empirical evidence",
            "industry": industry or f"equity factor research report {text} broker asset manager",
        }

    def collect_evidence(self, claims: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        evidence: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        seen: set[str] = set()
        for claim in claims:
            queries = self._queries(claim)
            for source_type, query in (("academic", queries["academic"]), ("industry", queries["industry"])):
                try:
                    items = (
                        self.academic_search_fn(query, 4)
                        if source_type == "academic"
                        else self.web_search_fn(query, 4)
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append({"claim_id": claim["claim_id"], "query": query, "error": f"{type(exc).__name__}: {exc}"})
                    continue
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    item = {**item, "source_type": item.get("source_type") or source_type}
                    if not _is_relevant(item, claim):
                        continue
                    key = str(item.get("url") or item.get("doi") or item.get("id") or item.get("title"))
                    if not key or key in seen:
                        continue
                    seen.add(key)
                    evidence.append(
                        {
                            **item,
                            "claim_id": claim["claim_id"],
                            "query": query,
                            "source_type": item.get("source_type") or source_type,
                        }
                    )
                time.sleep(0.2)
        return evidence, errors

    def score(self, candidate: dict[str, Any], claims: list[dict[str, Any]], evidence: list[dict[str, Any]]) -> dict[str, Any]:
        evidence_text = "\n".join(
            f"[{index}] claim={item.get('claim_id')} ({item.get('source_type')}) {item.get('title', '')}\n"
            f"URL: {item.get('url', '')}\nSnippet: {str(item.get('snippet') or item.get('abstract') or '')[:700]}"
            for index, item in enumerate(evidence, 1)
        )
        claim_text = "\n".join(
            f"{claim['claim_id']}: {claim['claim']} | prediction={claim.get('prediction', '')}" for claim in claims
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a skeptical financial economist. Score each claim separately using only the supplied "
                    "evidence. Academic papers, public regulator/central-bank research and public broker/asset-manager "
                    "research are credible; media snippets are weak. Do not invent citations. Return JSON only."
                ),
            },
            {
                "role": "user",
                "content": f"""
Candidate expression: {candidate.get('expression', '')}
Claims:
{claim_text}

Evidence:
{evidence_text}

For every claim return:
- support_score from 0 to 1
- contradiction_score from 0 to 1
- confidence from 0 to 1
- status: supported, mixed, contradicted or unresolved
- supporting_sources and contradicting_sources as evidence indices
Return:
{{"claims": [{{"claim_id": "C1", "support_score": 0.0, "contradiction_score": 0.0, "confidence": 0.0, "status": "unresolved", "supporting_sources": [], "contradicting_sources": [], "reason": "..."}}]}}
""",
            },
        ]
        try:
            content, _ = self.client.chat(messages, temperature=0.0, max_tokens=1800, json_mode=True, thinking=False)
            payload = _json_or_fallback(content, {})
            scored = payload.get("claims", [])
        except Exception:  # noqa: BLE001
            scored = []
        by_id = {str(item.get("claim_id")): item for item in scored if isinstance(item, dict)}
        results: list[dict[str, Any]] = []
        for claim in claims:
            item = by_id.get(claim["claim_id"], {})
            support = max(0.0, min(1.0, float(item.get("support_score", 0.0) or 0.0)))
            contradiction = max(0.0, min(1.0, float(item.get("contradiction_score", 0.0) or 0.0)))
            confidence = max(0.0, min(1.0, float(item.get("confidence", 0.0) or 0.0)))
            status = str(item.get("status") or "unresolved").lower()
            results.append(
                {
                    **claim,
                    "support_score": support,
                    "contradiction_score": contradiction,
                    "confidence": confidence,
                    "status": status,
                    "supporting_sources": [int(index) for index in item.get("supporting_sources", []) if isinstance(index, int)],
                    "contradicting_sources": [int(index) for index in item.get("contradicting_sources", []) if isinstance(index, int)],
                    "reason": str(item.get("reason") or ""),
                }
            )
        return {"claims": results}

    def build(self, candidate: dict[str, Any]) -> dict[str, Any]:
        cache_key = sha1(
            f"{CLAIM_CACHE_PREFIX}|{candidate.get('expression', '')}|{candidate.get('hypothesis', '')}|{candidate.get('family', '')}".encode("utf-8")
        ).hexdigest()
        cache_path = self.cache_dir / f"{cache_key}.json" if self.cache_dir else None
        if cache_path and cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))
        claims = self.decompose(candidate)
        evidence, errors = self.collect_evidence(claims)
        scored = self.score(candidate, claims, evidence)
        claim_results = scored["claims"]
        support = [float(item["support_score"]) for item in claim_results]
        contradiction = [float(item["contradiction_score"]) for item in claim_results]
        unresolved = [item["claim_id"] for item in claim_results if item["status"] in {"unresolved", "mixed"}]
        result = {
            "candidate": candidate,
            "claims": claim_results,
            "evidence": evidence,
            "search_errors": errors,
            "claim_support_mean": float(sum(support) / len(support)) if support else 0.0,
            "claim_contradiction_mean": float(sum(contradiction) / len(contradiction)) if contradiction else 0.0,
            "unresolved_claims": unresolved,
            "claim_gate_pass": bool(support)
            and float(sum(support) / len(support)) >= 0.5
            and all(float(item["support_score"]) >= float(item["contradiction_score"]) for item in claim_results),
        }
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            name = str(candidate.get("family") or "factor").replace(" ", "_")
            (self.output_dir / f"claims_{name}.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            if not (errors and not evidence):
                cache_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result
