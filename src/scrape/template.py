"""
Template for fetching labeled pages and appending JSONL rows.

Each line: {"text": "...", "cefr": "B1", "source": "url", "title": "..."}

Uses a delay between requests; extend `extract` for real HTML structure.
Only scrape sites you are allowed to automate.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Callable

import requests

DEFAULT_DELAY_S = 1.5
USER_AGENT = (
    "CEFRAnalyzerBot/0.1 (+https://example.local; research; contact: you@example.com)"
)


def fetch_html(url: str, *, timeout: float = 30.0) -> str:
    headers = {"User-Agent": USER_AGENT}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text


def strip_tags(html: str) -> str:
    text = re.sub(r"(?is)<script.*?>.*?</script>", " ", html)
    text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def default_extract(html: str) -> tuple[str, str]:
    """Return (title, body_text) using crude tag stripping."""
    title_m = re.search(r"(?is)<title[^>]*>(.*?)</title>", html)
    title = title_m.group(1).strip() if title_m else ""
    return title, strip_tags(html)


def append_jsonl(
    path: Path,
    rows: list[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(
    urls: list[str],
    cefr: str,
    out: Path,
    *,
    delay_s: float,
    extract: Callable[[str], tuple[str, str]] = default_extract,
) -> None:
    cefr = cefr.strip().upper()
    for url in urls:
        time.sleep(delay_s)
        html = fetch_html(url)
        title, text = extract(html)
        if len(text) < 50:
            continue
        append_jsonl(
            out,
            [
                {
                    "text": text,
                    "cefr": cefr,
                    "source": url,
                    "title": title,
                }
            ],
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch URLs and append JSONL corpus rows (template; customize extract())."
    )
    parser.add_argument("urls", nargs="+", help="Pages to fetch")
    parser.add_argument(
        "--cefr",
        required=True,
        help="CEFR label to assign to all fetched pages (you must justify this)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw/scraped.jsonl"),
        help="Append-only JSONL output",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY_S,
        help="Seconds to sleep between requests",
    )
    args = parser.parse_args()
    run(args.urls, args.cefr, args.out, delay_s=args.delay)


if __name__ == "__main__":
    main()
