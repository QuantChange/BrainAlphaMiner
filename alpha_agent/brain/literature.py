from __future__ import annotations

import html as html_lib
import json
import re
import time
import urllib.parse
from hashlib import sha1
from pathlib import Path
from typing import Any, Callable
from xml.etree import ElementTree

import requests

from alpha_agent.agents.literature import LiteratureReviewAgent, search_openalex

PUBLIC_SEARCH_URL = "https://lite.duckduckgo.com/lite/"
BING_SEARCH_URL = "https://www.bing.com/search"
DEFAULT_MIN_SCORE = 0.50

ACADEMIC_DOMAINS = {
    "arxiv.org",
    "ideas.repec.org",
    "jstor.org",
    "nber.org",
    "papers.ssrn.com",
    "repec.org",
    "science direct.com",
    "sciencedirect.com",
    "springer.com",
    "ssrn.com",
    "tandfonline.com",
    "wiley.com",
}
PUBLIC_RESEARCH_DOMAINS = {
    "bis.org",
    "ecb.europa.eu",
    "federalreserve.gov",
    "imf.org",
    "worldbank.org",
    "oecd.org",
}
BROKER_RESEARCH_DOMAINS = {
    "aqr.com",
    "blackrock.com",
    "bnpparibas.com",
    "citigroup.com",
    "fidelity.com",
    "ftserussell.com",
    "goldmansachs.com",
    "hsbc.com",
    "jpmorgan.com",
    "jpmam.jpmorgan.com",
    "morganstanley.com",
    "msci.com",
    "nomura.com",
    "pimco.com",
    "researchaffiliates.com",
    "robeco.com",
    "schroders.com",
    "spglobal.com",
    "ubs.com",
    "vanguard.com",
}
MEDIA_DOMAINS = {
    "bloomberg.com",
    "ft.com",
    "medium.com",
    "reuters.com",
    "seekingalpha.com",
    "wsj.com",
}


def _domain(url: str) -> str:
    try:
        host = urllib.parse.urlparse(url).netloc.lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def classify_source(url: str, title: str = "") -> str:
    domain = _domain(url)
    if domain in ACADEMIC_DOMAINS or any(domain.endswith("." + item) for item in ACADEMIC_DOMAINS):
        return "academic"
    if domain in PUBLIC_RESEARCH_DOMAINS or any(domain.endswith("." + item) for item in PUBLIC_RESEARCH_DOMAINS):
        return "public_research"
    if domain in BROKER_RESEARCH_DOMAINS or any(domain.endswith("." + item) for item in BROKER_RESEARCH_DOMAINS):
        return "broker_research"
    if domain in MEDIA_DOMAINS or any(domain.endswith("." + item) for item in MEDIA_DOMAINS):
        return "media"
    title_lower = title.lower()
    if any(token in title_lower for token in ("research", "white paper", "whitepaper", "outlook", "strategy note")):
        return "industry_research"
    return "web"


def _clean_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html_lib.unescape(text)).strip()


def _decode_ddg_url(href: str) -> str:
    if href.startswith("//duckduckgo.com/l/"):
        query = urllib.parse.urlparse("https:" + href).query
        target = urllib.parse.parse_qs(query).get("uddg", [""])[0]
        if target:
            return urllib.parse.unquote(target)
    if href.startswith("//"):
        return "https:" + href
    return href


def parse_duckduckgo_results(page: str, query: str = "") -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    blocks = re.split(r"(?=<a[^>]+class=['\"]result-link['\"])", page)
    for block in blocks[1:]:
        link_match = re.search(r"<a[^>]+href=['\"]([^'\"]+)['\"][^>]*class=['\"]result-link['\"][^>]*>(.*?)</a>", block, flags=re.S)
        if not link_match:
            link_match = re.search(r"<a[^>]+class=['\"]result-link['\"][^>]+href=['\"]([^'\"]+)['\"][^>]*>(.*?)</a>", block, flags=re.S)
        if not link_match:
            continue
        url = _decode_ddg_url(html_lib.unescape(link_match.group(1)))
        title = _clean_html(link_match.group(2))
        snippet_match = re.search(r"class=['\"]result-snippet['\"][^>]*>(.*?)</td>", block, flags=re.S)
        snippet = _clean_html(snippet_match.group(1)) if snippet_match else ""
        if title and url.startswith("http"):
            results.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "source": _domain(url),
                    "source_type": classify_source(url, title),
                    "query": query,
                }
            )
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in results:
        key = item["url"]
        if key not in seen:
            deduped.append(item)
            seen.add(key)
    return deduped


def parse_bing_rss(page: str, query: str = "") -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    try:
        root = ElementTree.fromstring(page)
    except ElementTree.ParseError:
        return results
    for item in root.findall(".//item"):
        title = _clean_html(item.findtext("title") or "")
        url = (item.findtext("link") or "").strip()
        snippet = _clean_html(item.findtext("description") or "")
        if title and url.startswith("http"):
            results.append(
                {
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "source": _domain(url),
                    "source_type": classify_source(url, title),
                    "query": query,
                }
            )
    return results


def search_public_web(query: str, per_page: int = 5) -> list[dict[str, Any]]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
    }
    try:
        response = requests.get(PUBLIC_SEARCH_URL, params={"q": query}, headers=headers, timeout=25)
        if response.status_code == 200 and "result-link" in response.text:
            results = parse_duckduckgo_results(response.text, query)
            if results:
                return results[:per_page]
    except requests.RequestException:
        pass
    try:
        response = requests.get(
            BING_SEARCH_URL,
            params={"q": query, "format": "rss"},
            headers=headers,
            timeout=25,
        )
        response.raise_for_status()
        return parse_bing_rss(response.text, query)[:per_page]
    except requests.RequestException:
        return []


def search_crossref(query: str, per_page: int = 5) -> list[dict[str, Any]]:
    headers = {"User-Agent": "agent-alpha-research/1.0"}
    try:
        response = requests.get(
            "https://api.crossref.org/works",
            params={"query": query, "rows": per_page, "select": "DOI,title,abstract,published,container-title,author,URL"},
            headers=headers,
            timeout=30,
        )
        response.raise_for_status()
        items = response.json().get("message", {}).get("items", [])
    except (requests.RequestException, ValueError):
        return []
    results: list[dict[str, Any]] = []
    for item in items:
        title = " ".join(str(value) for value in item.get("title", []) if value)
        if not title:
            continue
        published = item.get("published", {}).get("date-parts", [[None]])[0]
        year = published[0] if published else None
        authors = [
            " ".join(str(part) for part in [author.get("given", ""), author.get("family", "")] if part)
            for author in item.get("author", [])[:5]
        ]
        results.append(
            {
                "id": item.get("DOI") or item.get("URL"),
                "doi": item.get("DOI"),
                "title": title,
                "year": year,
                "abstract": _clean_html(str(item.get("abstract") or "")),
                "cited_by_count": 0,
                "authors": authors,
                "source": " ".join(str(value) for value in item.get("container-title", []) if value),
                "url": item.get("URL") or (f"https://doi.org/{item.get('DOI')}" if item.get("DOI") else ""),
                "source_type": "academic",
            }
        )
    return results


def search_academic(query: str, per_page: int = 5) -> list[dict[str, Any]]:
    try:
        results = search_openalex(query, per_page=per_page)
    except Exception:  # noqa: BLE001 - OpenAlex can be rate-limited without a key
        results = []
    if results:
        return results
    return search_crossref(query, per_page=per_page)


class BrainLiteratureReviewAgent(LiteratureReviewAgent):
    def __init__(
        self,
        client: Any,
        output_dir: Path | None = None,
        cache_dir: Path | None = None,
        min_score: float = DEFAULT_MIN_SCORE,
        academic_search_fn: Callable[[str, int], list[dict[str, Any]]] = search_academic,
        web_search_fn: Callable[[str, int], list[dict[str, Any]]] = search_public_web,
    ) -> None:
        super().__init__(client, search_fn=academic_search_fn, output_dir=output_dir, cache_dir=cache_dir)
        self.academic_search_fn = academic_search_fn
        self.web_search_fn = web_search_fn
        self.min_score = float(min_score)

    def _propose_brain_queries(self, candidate: dict[str, str]) -> dict[str, list[str]]:
        messages = [
            {
                "role": "system",
                "content": (
                    "You design literature and industry-research search queries for a quantitative equity factor. "
                    "Academic queries target peer-reviewed finance/economics evidence; industry queries target public "
                    "broker, asset-manager, index-provider and public research reports. Return JSON only."
                ),
            },
            {
                "role": "user",
                "content": f"""
Candidate factor:
- hypothesis: {candidate.get('hypothesis', '')}
- expression: {candidate.get('expression', '')}
- family: {candidate.get('family', '')}
- rationale: {candidate.get('rationale', '')}

Generate 4 concise English queries:
- 2 academic queries (mechanism, anomaly, empirical evidence)
- 2 industry queries (broker/asset-manager/index-provider research, factor report, valuation/quality/options etc.)
Return: {{"academic": ["...", "..."], "industry": ["...", "..."]}}
""",
            },
        ]
        try:
            content, _ = self.client.chat(messages, temperature=0.0, max_tokens=600, json_mode=True, thinking=False)
            payload = json.loads(content)
            academic = [str(item) for item in payload.get("academic", []) if str(item).strip()][:2]
            industry = [str(item) for item in payload.get("industry", []) if str(item).strip()][:2]
        except Exception:  # noqa: BLE001 - fall back to deterministic queries
            family = candidate.get("family", "equity factor")
            academic = [f"{family} factor anomaly empirical evidence"]
            industry = [f"{family} factor research report equity strategy"]
        if not academic:
            academic = [f"{candidate.get('family', 'equity factor')} factor anomaly"]
        if not industry:
            industry = [f"{candidate.get('family', 'equity factor')} research report"]
        return {"academic": academic, "industry": industry}

    def _score_brain_evidence(self, candidate: dict[str, str], evidence: list[dict[str, Any]]) -> dict[str, Any]:
        evidence_text = "\n".join(
            f"[{index}] ({item.get('source_type', 'web')}) {item.get('title', '')} - {item.get('source', '')}\n"
            f"URL: {item.get('url', '')}\nSnippet: {str(item.get('snippet') or item.get('abstract') or '')[:900]}"
            for index, item in enumerate(evidence, 1)
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a skeptical financial economist. Evaluate whether the candidate factor's mechanism is "
                    "supported by the retrieved evidence. Academic papers, public central-bank/regulator research, and "
                    "public broker/asset-manager/index-provider research are credible; media snippets are weak. Do not "
                    "invent citations or claim to have read paywalled full reports. Return JSON only."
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

Evidence:
{evidence_text}

Score the economic intuition from 0 to 1:
- 0.0-0.2: contradicted, implausible, or no relevant mechanism
- 0.3-0.5: weak/indirect support, or only media snippets
- 0.5-0.8: credible component-level support (academic, public research, or broker/asset-manager research)
- 0.8-1.0: strong direct and replicated evidence

Rules:
- The exact formula need not appear in the literature; judge the mechanism and components.
- A single broker marketing note is not strong evidence; prefer academic/public research or a specific report with methodology.
- Penalize missing economic logic and contradictory evidence.
Return:
{{
  "economic_score": 0.0,
  "mechanism_match": "one paragraph",
  "supporting_sources": [1, 2],
  "contradicting_sources": [],
  "evidence_summary": "one paragraph",
  "decision": "accept or reject"
}}
""",
            },
        ]
        content, _ = self.client.chat(messages, temperature=0.0, max_tokens=1500, json_mode=True, thinking=False)
        payload = json.loads(content)
        raw_score = max(0.0, min(1.0, float(payload.get("economic_score", 0.0))))
        credible_types = {"academic", "public_research", "broker_research", "industry_research"}
        credible = [item for item in evidence if item.get("source_type") in credible_types]
        media_only = bool(evidence) and not credible
        score = raw_score
        rule = ""
        if media_only:
            score = min(score, 0.45)
            rule = "no credible academic/public/broker source -> cap 0.45"
        if len(credible) >= 2 and score < 0.50:
            score = 0.50
            rule = "two credible sources -> floor 0.50"
        payload["economic_score_raw"] = raw_score
        payload["economic_score"] = score
        payload["credible_source_count"] = len(credible)
        payload["credible_source_types"] = sorted({item.get("source_type") for item in credible})
        payload["evidence_rule_applied"] = rule
        payload["decision"] = "accept" if score >= self.min_score and credible else "reject"
        return payload

    def review(self, candidate: dict[str, str]) -> dict[str, Any]:
        candidate = dict(candidate)
        if not candidate.get("hypothesis") or str(candidate.get("hypothesis")).lower() == "nan":
            candidate.update(self._synthesize_hypothesis(candidate))
        cache_key = sha1(
            f"brain_v2|{candidate.get('expression', '')}|{candidate.get('hypothesis', '')}|"
            f"{candidate.get('family', '')}|{self.min_score}".encode("utf-8")
        ).hexdigest()
        cache_path = self.cache_dir / f"{cache_key}.json" if self.cache_dir else None
        if cache_path and cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))

        queries = self._propose_brain_queries(candidate)
        evidence: list[dict[str, Any]] = []
        seen: set[str] = set()
        search_errors: list[dict[str, str]] = []
        for query in queries["academic"]:
            try:
                items = self.academic_search_fn(query, 5)
            except Exception as exc:  # noqa: BLE001
                search_errors.append({"query": query, "error": f"{type(exc).__name__}: {exc}"})
                continue
            for item in items:
                key = item.get("doi") or item.get("id") or item.get("title")
                if key and key not in seen:
                    item = {**item, "source_type": "academic", "url": item.get("doi") or item.get("url") or ""}
                    evidence.append(item)
                    seen.add(key)
            time.sleep(0.2)
        for query in queries["industry"]:
            try:
                items = self.web_search_fn(query, 5)
            except Exception as exc:  # noqa: BLE001
                search_errors.append({"query": query, "error": f"{type(exc).__name__}: {exc}"})
                continue
            for item in items:
                key = item.get("url") or item.get("title")
                if key and key not in seen:
                    evidence.append(item)
                    seen.add(key)
            time.sleep(0.4)

        result: dict[str, Any] = {
            "candidate": candidate,
            "queries": queries,
            "evidence": evidence,
            "search_errors": search_errors,
            "min_score": self.min_score,
        }
        if not evidence:
            result.update(
                {
                    "economic_score": 0.0,
                    "mechanism_match": "No literature or public research evidence retrieved.",
                    "supporting_sources": [],
                    "contradicting_sources": [],
                    "evidence_summary": "No evidence.",
                    "decision": "reject",
                    "credible_source_count": 0,
                }
            )
        else:
            result.update(self._score_brain_evidence(candidate, evidence))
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
