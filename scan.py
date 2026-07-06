#!/usr/bin/env python3
"""Scan HN new articles and rank by predicted popularity."""

import json
import math
import time
import sys
from pathlib import Path
from urllib.parse import urlparse

import requests as req
import trafilatura

from collect import is_article, fetch_ids, fetch_item
from predict import predict as model_predict

HN_API = "https://hacker-news.firebaseio.com/v0"
CACHE_FILE = Path("data") / "scan_cache.json"


def fetch_with_content(url):
    try:
        resp = req.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        if resp.ok:
            text = trafilatura.extract(resp.text, include_formatting=False) or ""
            return text
    except Exception:
        pass
    return ""


def scan(n=50, use_cache=True):
    results = []

    if use_cache and CACHE_FILE.exists():
        age = time.time() - CACHE_FILE.stat().st_mtime
        if age < 300:
            with open(CACHE_FILE) as f:
                return json.load(f)

    ids = fetch_ids("newstories", n * 3)

    for i, sid in enumerate(ids):
        try:
            story = fetch_item(sid)
            if not is_article(story):
                continue
            title = story.get("title", "")
            url = story.get("url", "")
            current_score = story.get("score", 0)

            text = fetch_with_content(url)
            pred, feats, suggestions, _ = model_predict(title, text)

            results.append({
                "title": title,
                "url": url,
                "current_score": current_score,
                "predicted": round(pred),
                "has_content": bool(text and len(text) > 200),
                "suggestions": suggestions[:3],
            })

            sys.stdout.write(f"\r  [{len(results)}/{n}] {title[:55]:55s} pred={pred:>5.0f}")
            sys.stdout.flush()
            time.sleep(0.3)

            if len(results) >= n:
                break
        except Exception:
            pass

    results.sort(key=lambda r: -r["predicted"])

    with open(CACHE_FILE, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print()
    return results


def print_dashboard(results):
    W = 60

    print()
    print("  ╔" + "═" * W + "╗")
    print("  ║" + "  ARTICLESCOUT — Viral Predictor".ljust(W) + "║")
    print("  ║" + f"  Scanned {len(results)} new articles from Hacker News".ljust(W) + "║")
    print("  ╚" + "═" * W + "╝")
    print()

    for i, r in enumerate(results):
        p = r["predicted"]
        if p > 150:
            badge, bar = "VERY HOT", "█" * min(p // 10, 20) + "░" * max(20 - min(p // 10, 20), 0)
        elif p > 50:
            badge, bar = "WARM    ", "▓" * min(p // 6, 20) + "░" * max(20 - min(p // 6, 20), 0)
        elif p > 20:
            badge, bar = "LUKEWARM", "▒" * min(p // 3, 20) + "░" * max(20 - min(p // 3, 20), 0)
        else:
            badge, bar = "COLD    ", "░" * 20

        title = r["title"][:65]
        url_short = r["url"][:70]
        content_mark = "+" if r["has_content"] else "~"
        actual = r["current_score"]

        print(f"  #{i+1:2d}  [{badge}]  {p:>4d}  {bar}")
        print(f"       {title}")
        print(f"       {url_short}")
        print(f"       HN:{actual:>3d}↑  {content_mark}content  ", end="")

        if r["suggestions"]:
            print(f"tip: {r['suggestions'][0]}")
        else:
            print()

        print()


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 30
    print(f"  Scanning top {n} new HN articles for viral candidates...")
    results = scan(n)
    print_dashboard(results)

    top_score = results[0]["predicted"] if results else 0
    if top_score < 50:
        print(f"  ⚡ Model confidence is low. More training data needed for sharper predictions.")
    print()


if __name__ == "__main__":
    main()
