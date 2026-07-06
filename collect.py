import json
import time
import random
from pathlib import Path
from urllib.parse import urlparse

import requests
import trafilatura

HN_API = "https://hacker-news.firebaseio.com/v0"

SKIP_DOMAINS = {
    "youtube.com", "twitter.com", "x.com",
}


def fetch_ids(endpoint, n=100):
    resp = requests.get(f"{HN_API}/{endpoint}.json", timeout=10)
    resp.raise_for_status()
    return resp.json()[:n]


def fetch_item(item_id):
    resp = requests.get(f"{HN_API}/item/{item_id}.json", timeout=10)
    resp.raise_for_status()
    return resp.json()


def is_article(story):
    if not story or not story.get("url"):
        return False
    title = story.get("title", "")
    skip_prefixes = ["Ask HN", "Show HN", "Tell HN", "Launch HN"]
    if any(title.startswith(p) for p in skip_prefixes):
        return False
    domain = urlparse(story["url"]).netloc
    if "news.ycombinator.com" in story["url"]:
        return False
    return all(sd not in domain for sd in SKIP_DOMAINS)


def fetch_article_text(url):
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            text = trafilatura.extract(downloaded, include_formatting=False)
            if text and len(text) > 200:
                return text
    except Exception:
        pass
    return None


def load_dataset(path):
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return []


def collect_incremental(output_dir="data", n_top=150, n_new=100):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    dataset_file = output_dir / "dataset.json"
    seen_file = output_dir / "seen_urls.json"

    existing = load_dataset(dataset_file)
    seen_urls = set()
    for s in existing:
        if s.get("url"):
            seen_urls.add(s["url"])

    # persist seen_urls for dedup across runs
    seen_file.write_text(json.dumps(list(seen_urls)))

    print(f"Existing dataset: {len(existing)} articles, {len(seen_urls)} known URLs")

    # always try to fetch older top stories to catch high-scorers we missed
    top_ids = fetch_ids("topstories", n_top)
    new_ids = fetch_ids("newstories", n_new)

    all_ids = list(set(top_ids + new_ids))
    random.shuffle(all_ids)

    new_stories = []
    for i, sid in enumerate(all_ids):
        try:
            story = fetch_item(sid)
            if not is_article(story):
                continue
            title = story.get("title", "?")
            url = story.get("url", "")

            if url in seen_urls:
                continue
            seen_urls.add(url)

            print(f"[{i+1}/{len(all_ids)}] score={story.get('score',0):>4}  {title[:70]}")
            text = fetch_article_text(url)
            if text:
                new_stories.append({
                    "title": title,
                    "url": url,
                    "score": story.get("score", 0),
                    "descendants": story.get("descendants", 0),
                    "article_text": text[:8000],
                })
            if len(new_stories) > 0 and len(new_stories) % 10 == 0:
                all_data = existing + new_stories
                with open(dataset_file, "w") as f:
                    json.dump(all_data, f, ensure_ascii=False)
            time.sleep(0.3)
        except Exception as e:
            print(f"  Error: {e}")

    all_data = existing + new_stories
    with open(dataset_file, "w") as f:
        json.dump(all_data, f, ensure_ascii=False)
    seen_file.write_text(json.dumps(list(seen_urls)))

    print(f"\nTotal: {len(existing)} + {len(new_stories)} new = {len(all_data)} articles")
    return all_data


if __name__ == "__main__":
    import sys
    n_top = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    n_new = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    collect_incremental(n_top=n_top, n_new=n_new)
