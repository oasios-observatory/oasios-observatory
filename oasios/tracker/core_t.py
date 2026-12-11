# oasios/tracker/core_t.py

from datetime import datetime, timezone
import hashlib
import json
import os
import time
from typing import Any, Dict, Optional
from urllib.parse import urlencode
import uuid

import requests
import structlog
import xmltodict

from oasios.tracker.robot_policy_t import DEFAULT_USER_AGENT, can_fetch, get_crawl_delay

from .anomaly_engine_t import AnomalyEngine
from .classifier_t import classify_and_score
from .database_t import DatabaseManager
from .rate_limiter_t import RequestBudgetManager

log = structlog.get_logger()

API_QUERIES = {
    "github": "agentic OR multimodality OR alignment-research OR rlhf",
    "arxiv": "cat:cs.AI OR cat:cs.LG",
    "semantic_scholar": "AGI OR catastrophic risk OR meta-learning",
    "huggingface": "agentic",
    "openml": "multimodal,agentic,meta-learning",
    "openalex": "artificial general intelligence",
    "hackernews": "AI agent",
}

MAX_RESULTS_PER_SOURCE = 10
MODEL_VERSION = "OASIOS-v0.5"
REQUEST_TIMEOUT = 20
MAX_RETRY_AFTER_SECONDS = 30
RATE_MANAGER = RequestBudgetManager()


class CoreTracker:
    def __init__(self):
        self.db = DatabaseManager()
        self.anomaly_engine = AnomalyEngine()
        self.headers = {"User-Agent": DEFAULT_USER_AGENT}
        self.session = requests.Session()
        self.session.headers.update(self.headers)

        log.info(
            "tracker_initialized",
            sources=list(API_QUERIES.keys()),
            model_version=MODEL_VERSION,
        )

    @staticmethod
    def _generate_id(seed: str) -> str:
        return hashlib.sha256(seed.encode("utf-8")).hexdigest()

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _check_governance(self, base_url: str, full_url: str, source: str) -> bool:
        """Enforce robots.txt policy (fail closed on error)."""
        try:
            allowed = can_fetch(base_url, full_url, self.headers["User-Agent"])
            if not allowed:
                log.warning("robots_txt_blocked", source=source, url=full_url)
                return False
            return True
        except Exception as e:
            log.error("governance_check_failed", source=source, error=str(e))
            return False

    def _request(
        self,
        source: str,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        base_url: Optional[str] = None,
    ) -> requests.Response:
        crawl_delay = (
            get_crawl_delay(base_url, self.headers["User-Agent"]) if base_url else None
        )
        RATE_MANAGER.wait_for_budget(source, min_delay_seconds=crawl_delay)
        response = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT)

        if response.status_code in (429, 503):
            retry_after_raw = response.headers.get("Retry-After", "5")
            try:
                retry_after = min(float(retry_after_raw), MAX_RETRY_AFTER_SECONDS)
            except ValueError:
                retry_after = 5.0
            log.warning(
                "rate_limit_retry_after",
                source=source,
                retry_after_seconds=retry_after,
            )
            time.sleep(max(1.0, retry_after))
            RATE_MANAGER.wait_for_budget(source, min_delay_seconds=crawl_delay)
            response = self.session.get(url, params=params, timeout=REQUEST_TIMEOUT)

        response.raise_for_status()
        return response

    def run_full_sweep(self) -> Dict[str, Any]:
        start_time = time.time()
        log.info("sweep_start")
        results: Dict[str, Any] = {
            "successful": False,
            "duration_seconds": 0,
            "stages": {},
        }

        try:
            erl_results = self.run_event_registration_layer()
            results["stages"]["ERL"] = erl_results

            fsal_count = self.run_feature_analysis_layer()
            results["stages"]["FSAL"] = fsal_count

            anomaly_count = self.run_anomaly_inference_layer()
            results["stages"]["APSL_INFERENCE"] = anomaly_count

            group_count = self.run_pattern_synthesis_layer()
            results["stages"]["APSL_SYNTHESIS"] = group_count

            results["successful"] = True
        except Exception as e:
            log.exception("sweep_failed", error=str(e))
            results["error"] = str(e)
        finally:
            results["duration_seconds"] = round(time.time() - start_time, 2)
            log.info(
                "sweep_complete",
                duration_seconds=results["duration_seconds"],
                stages=results["stages"],
                successful=results["successful"],
            )

        return results

    def run_event_registration_layer(self) -> Dict[str, int]:
        log.info("erl_start")
        fetchers = {
            "github": self._register_github_events,
            "arxiv": self._register_arxiv_events,
            "huggingface": self._register_huggingface_events,
            "semantic_scholar": self._register_semantic_scholar_events,
            "openml": self._register_openml_events,
            "openalex": self._register_openalex_events,
            "hackernews": self._register_hackernews_events,
        }

        results: Dict[str, int] = {}
        for source, fetcher in fetchers.items():
            try:
                results[source] = fetcher()
            except requests.HTTPError as e:
                results[source] = 0
                status = e.response.status_code if e.response is not None else None
                log.warning(
                    "erl_source_http_error",
                    source=source,
                    status_code=status,
                    error=str(e),
                )
            except Exception as e:
                results[source] = 0
                log.exception("erl_source_failed", source=source, error=str(e))

        log.info(
            "erl_complete",
            results=results,
            successful_registrations=sum(results.values()),
        )
        return results

    def _save_event(
        self,
        source: str,
        payload: Dict[str, Any],
        collection_method: str,
        retention_class: str,
    ) -> bool:
        payload_string = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        stable_key = payload.get("url") or payload.get("title") or payload_string
        event_id = self._generate_id(f"{source}:{str(stable_key).strip().lower()}")
        event_hash = self._generate_id(source + payload_string)

        try:
            inserted = self.db.insert_raw_event(
                event_id=event_id,
                source_system=source,
                raw_payload=payload,
                collection_method=collection_method,
                retention_class=retention_class,
                event_hash=event_hash,
            )
            if inserted:
                self.db.record_provenance(
                    entity_type="raw_events",
                    entity_id=event_id,
                    process_description=f"Event ingestion from {source}",
                    system_actor="ERL",
                    integrity_hash=event_hash,
                )
                return True
            return False
        except Exception:
            log.exception("event_registration_failed", source=source)
            return False

    def _register_github_events(self) -> int:
        source = "github"
        base_url = "https://api.github.com"
        url = f"{base_url}/search/repositories"
        params = {
            "q": API_QUERIES[source],
            "sort": "updated",
            "order": "desc",
            "per_page": MAX_RESULTS_PER_SOURCE,
        }
        full_url = f"{url}?{urlencode(params)}"
        if not self._check_governance(base_url, full_url, source):
            return 0

        data = self._request(source, url, params=params, base_url=base_url).json()
        registered = 0
        for item in data.get("items", []):
            payload = {
                "title": item.get("full_name", ""),
                "description": item.get("description") or "",
                "url": item.get("html_url", ""),
                "stars": item.get("stargazers_count", 0),
                "forks": item.get("forks_count", 0),
                "language": item.get("language"),
                "updated_at": item.get("updated_at"),
            }
            if self._save_event(source, payload, "GitHub API", "repo_metadata"):
                registered += 1
        log.info("erl_source_complete", source=source, count=registered)
        return registered

    def _register_arxiv_events(self) -> int:
        source = "arxiv"
        base_url = "https://rss.arxiv.org"
        url = f"{base_url}/rss/cs.AI"
        if not self._check_governance(base_url, url, source):
            return 0

        response = self._request(source, url, base_url=base_url)
        data = xmltodict.parse(response.content)
        items = data.get("rss", {}).get("channel", {}).get("item", [])
        if not isinstance(items, list):
            items = [items] if items else []

        registered = 0
        for entry in items[:MAX_RESULTS_PER_SOURCE]:
            if not isinstance(entry, dict):
                continue
            payload = {
                "title": str(entry.get("title", "")).replace("\n", " ").strip(),
                "description": str(entry.get("description", ""))
                .replace("\n", " ")
                .strip(),
                "url": entry.get("link", ""),
                "published": entry.get("pubDate"),
            }
            if self._save_event(source, payload, "arXiv RSS", "scientific_paper"):
                registered += 1
        log.info("erl_source_complete", source=source, count=registered)
        return registered

    def _register_huggingface_events(self) -> int:
        source = "huggingface"
        base_url = "https://huggingface.co"
        url = f"{base_url}/api/models"
        params = {
            "search": API_QUERIES[source],
            "sort": "lastModified",
            "direction": "-1",
            "limit": MAX_RESULTS_PER_SOURCE,
        }
        full_url = f"{url}?{urlencode(params)}"
        if not self._check_governance(base_url, full_url, source):
            return 0

        items = self._request(source, url, params=params, base_url=base_url).json()
        if not isinstance(items, list):
            return 0

        registered = 0
        for item in items:
            model_id = item.get("id") or item.get("modelId") or ""
            if not model_id:
                continue
            tags = item.get("tags") or []
            payload = {
                "title": model_id,
                "description": f"Hugging Face model ({item.get('pipeline_tag') or 'general'}) tags: {', '.join(tags[:6])}",
                "url": f"{base_url}/{model_id}",
                "downloads": item.get("downloads", 0),
                "likes": item.get("likes", 0),
                "updated_at": item.get("lastModified"),
            }
            if self._save_event(source, payload, "Hugging Face API", "model_metadata"):
                registered += 1
        log.info("erl_source_complete", source=source, count=registered)
        return registered

    def _register_semantic_scholar_events(self) -> int:
        source = "semantic_scholar"
        base_url = "https://api.semanticscholar.org"
        url = f"{base_url}/graph/v1/paper/search"
        params = {
            "query": API_QUERIES[source],
            "limit": MAX_RESULTS_PER_SOURCE,
            "fields": "title,abstract,url,year,authors,citationCount,publicationDate",
        }
        full_url = f"{url}?{urlencode(params)}"
        if not self._check_governance(base_url, full_url, source):
            return 0

        api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip()
        if api_key:
            self.session.headers["x-api-key"] = api_key
        data = self._request(source, url, params=params, base_url=base_url).json()
        registered = 0
        for paper in data.get("data", []):
            title = (paper.get("title") or "").strip()
            if not title:
                continue
            authors = [
                a.get("name", "Unknown")
                for a in (paper.get("authors") or [])
                if isinstance(a, dict)
            ]
            payload = {
                "title": title,
                "description": (paper.get("abstract") or "").strip(),
                "url": paper.get("url") or "",
                "authors": authors,
                "citation_count": paper.get("citationCount", 0),
                "published": paper.get("publicationDate")
                or str(paper.get("year") or ""),
            }
            if self._save_event(
                source, payload, "Semantic Scholar API", "scientific_paper"
            ):
                registered += 1
        log.info("erl_source_complete", source=source, count=registered)
        return registered

    def _register_openml_events(self) -> int:
        source = "openml"
        base_url = "https://www.openml.org"
        url = f"{base_url}/api/v1/json/data/list/limit/{MAX_RESULTS_PER_SOURCE}/status/active"
        if not self._check_governance(base_url, url, source):
            return 0

        data = self._request(source, url, base_url=base_url).json()
        datasets = data.get("data", {}).get("dataset", [])
        if not isinstance(datasets, list):
            datasets = [datasets] if datasets else []

        registered = 0
        for ds in datasets:
            if not isinstance(ds, dict):
                continue
            did = ds.get("did")
            name = (ds.get("name") or "").strip()
            if not name:
                continue
            payload = {
                "title": name,
                "description": f"OpenML active dataset (format={ds.get('format', 'unknown')}, status={ds.get('status', 'active')})",
                "url": f"{base_url}/d/{did}" if did else "",
            }
            if self._save_event(source, payload, "OpenML API", "dataset_metadata"):
                registered += 1
        log.info("erl_source_complete", source=source, count=registered)
        return registered

    def _register_openalex_events(self) -> int:
        source = "openalex"
        base_url = "https://api.openalex.org"
        url = f"{base_url}/works"
        params = {
            "search": API_QUERIES[source],
            "sort": "publication_date:desc",
            "per-page": MAX_RESULTS_PER_SOURCE,
        }
        full_url = f"{url}?{urlencode(params)}"
        if not self._check_governance(base_url, full_url, source):
            return 0

        data = self._request(source, url, params=params, base_url=base_url).json()
        registered = 0
        for work in data.get("results", []):
            title = (work.get("title") or "").strip()
            if not title:
                continue
            concepts = [
                c.get("display_name", "")
                for c in (work.get("concepts") or [])[:5]
                if isinstance(c, dict)
            ]
            payload = {
                "title": title,
                "description": f"OpenAlex work ({work.get('publication_date', '')}); concepts: {', '.join(concepts)}",
                "url": work.get("id") or "",
                "cited_by_count": work.get("cited_by_count", 0),
                "published": work.get("publication_date"),
            }
            if self._save_event(source, payload, "OpenAlex API", "scientific_paper"):
                registered += 1
        log.info("erl_source_complete", source=source, count=registered)
        return registered

    def _register_hackernews_events(self) -> int:
        source = "hackernews"
        base_url = "https://hn.algolia.com"
        url = f"{base_url}/api/v1/search_by_date"
        params = {
            "query": API_QUERIES[source],
            "tags": "story",
            "hitsPerPage": MAX_RESULTS_PER_SOURCE,
        }
        full_url = f"{url}?{urlencode(params)}"
        if not self._check_governance(base_url, full_url, source):
            return 0

        data = self._request(source, url, params=params, base_url=base_url).json()
        registered = 0
        for hit in data.get("hits", []):
            title = (hit.get("title") or "").strip()
            if not title:
                continue
            story_url = (
                hit.get("url")
                or f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
            )
            payload = {
                "title": title,
                "description": f"Hacker News discussion (points={hit.get('points', 0)}, comments={hit.get('num_comments', 0)})",
                "url": story_url,
                "published": hit.get("created_at"),
            }
            if self._save_event(source, payload, "HN Algolia API", "community_signal"):
                registered += 1
        log.info("erl_source_complete", source=source, count=registered)
        return registered

    def run_feature_analysis_layer(self) -> int:
        log.info("fsal_start")
        events = self.db.get_raw_events_for_feature_extraction()
        processed = 0
        processed_event_ids = []

        for event in events:
            event_id = event["event_id"]
            try:
                metadata = dict(event["raw_payload"])
                metadata["source"] = event["source_system"]
                result = classify_and_score(metadata)
                feature_id = str(uuid.uuid4())
                feature_tuple = (
                    feature_id,
                    event_id,
                    "ontological_vector",
                    result["score"],
                    json.dumps(result["features"], sort_keys=True),
                    MODEL_VERSION,
                    self._timestamp(),
                )
                inserted = self.db.insert_extracted_features([feature_tuple])
                if inserted:
                    self.db.record_provenance(
                        entity_type="extracted_features",
                        entity_id=feature_id,
                        process_description=f"Feature extraction via {MODEL_VERSION}",
                        system_actor="FSAL",
                        integrity_hash=event.get("hash"),
                    )
                    processed += 1
                    processed_event_ids.append(event_id)
                else:
                    log.warning("feature_insert_skipped", event_id=event_id)
            except Exception:
                log.exception("fsal_event_failed", event_id=event_id)

        if processed_event_ids:
            self.db.mark_events_processed(processed_event_ids)

        log.info(
            "fsal_complete",
            features=processed,
            processed=len(events),
            failed=len(events) - processed,
        )
        return processed

    def run_anomaly_inference_layer(self) -> int:
        log.info("inference_start")
        count = self.anomaly_engine.infer_anomalies()
        log.info("inference_complete", anomalies=count)
        return count

    def run_pattern_synthesis_layer(self) -> int:
        log.info("synthesis_start")
        count = self.anomaly_engine.group_anomalies()
        log.info("synthesis_complete", groups_created=count)
        return count

    def close(self):
        if self.session:
            self.session.close()
            log.info("tracker_session_closed")
