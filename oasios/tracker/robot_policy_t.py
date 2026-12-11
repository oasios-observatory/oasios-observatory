# oasios/tracker/robot_policy_t.py

import time
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
import structlog

log = structlog.get_logger()

DEFAULT_USER_AGENT = "OASIOS-Research/0.5"
ROBOTS_CACHE_TTL_SECONDS = 3600

_ROBOT_PARSERS: Dict[str, Tuple[float, RobotFileParser]] = {}


def get_robot_parser(
    base_url: str, user_agent: str = DEFAULT_USER_AGENT
) -> RobotFileParser:
    parsed = urlparse(base_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    now = time.monotonic()

    cached = _ROBOT_PARSERS.get(origin)
    if cached and (now - cached[0]) < ROBOTS_CACHE_TTL_SECONDS:
        return cached[1]

    parser = RobotFileParser()
    robots_url = f"{origin}/robots.txt"
    parser.set_url(robots_url)

    try:
        response = requests.get(
            robots_url,
            headers={"User-Agent": user_agent},
            timeout=8,
        )

        if response.status_code == 404:
            log.warning("robots_txt_not_found", url=robots_url)
            parser.parse([])
        elif response.status_code == 200:
            parser.parse(response.text.splitlines())
            log.info("robots_txt_loaded", origin=origin)
        else:
            # Fail closed when permission cannot be established.
            parser.parse(["User-agent: *", "Disallow: /"])
            log.warning(
                "robots_txt_unavailable",
                status=response.status_code,
                origin=origin,
            )
    except requests.RequestException as exc:
        parser.parse(["User-agent: *", "Disallow: /"])
        log.error(
            "robots_txt_request_failed",
            origin=origin,
            error=str(exc),
        )

    _ROBOT_PARSERS[origin] = (now, parser)
    return parser


def get_crawl_delay(
    base_url: str,
    user_agent: str = DEFAULT_USER_AGENT,
) -> Optional[float]:
    """Return Crawl-delay (seconds) from robots.txt if specified."""
    parser = get_robot_parser(base_url, user_agent=user_agent)
    delay = parser.crawl_delay(user_agent)
    if delay is not None:
        return float(delay)
    return None


def can_fetch(
    base_url: str,
    url: str,
    user_agent: str = DEFAULT_USER_AGENT,
) -> bool:
    parser = get_robot_parser(base_url, user_agent=user_agent)
    permitted = parser.can_fetch(user_agent, url)
    if not permitted:
        log.warning("robots_txt_blocked", url=url, user_agent=user_agent)
    return permitted
