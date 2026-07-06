#!/usr/bin/env python3
"""Auto-pilot: periodic data collection + auto-retrain when enough new data."""

import json
import math
import sys
import time
from pathlib import Path

STATS_FILE = Path("data") / "stats.json"


def load_stats():
    if STATS_FILE.exists():
        with open(STATS_FILE) as f:
            return json.load(f)
    return {
        "total_articles": 0,
        "last_retrain_count": 0,
        "retrain_count": 0,
        "retrain_history": [],
    }


def save_stats(stats):
    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


def retrain_threshold(current_count):
    """Return the next threshold at which to auto-retrain."""
    for t in [0, 200, 300, 500, 800, 1200, 2000, 3000, 5000, 10000]:
        if current_count >= t:
            continue
        return t
    return current_count + 200


def collect_once():
    from collect import collect_incremental

    stats = load_stats()
    print(f"\n{'='*50}")
    print(f"  Collection run #{stats['retrain_count'] + 1}")
    print(f"{'='*50}")

    data = collect_incremental(n_top=150, n_new=100)
    stats["total_articles"] = len(data)

    next_threshold = retrain_threshold(stats["last_retrain_count"])
    if len(data) >= next_threshold:
        print(f"\n  Threshold {next_threshold} reached! Auto-retraining...")
        from predict import train

        model = train()
        if model is not None:
            stats["last_retrain_count"] = len(data)
            stats["retrain_count"] += 1
            stats["retrain_history"].append({
                "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "total_articles": len(data),
                "threshold": next_threshold,
            })
            print(f"  Retrain #{stats['retrain_count']} complete ({len(data)} articles)")
        else:
            print("  Retrain skipped (not enough data)")
    else:
        progress = len(data) - stats["last_retrain_count"]
        need = next_threshold - stats["last_retrain_count"]
        print(f"\n  Progress: +{progress} since last retrain, need {need} more to reach {next_threshold}")

    save_stats(stats)
    return data


def run_loop(interval_minutes=60):
    print(f"Autopilot running, collecting every {interval_minutes} minutes")
    print(f"Data: data/dataset.json | Stats: data/stats.json")
    print()

    while True:
        try:
            collect_once()
        except Exception as e:
            print(f"Collection error: {e}")

        next_run = time.strftime("%H:%M", time.localtime(time.time() + interval_minutes * 60))
        print(f"\n  Next run at {next_run}")
        print(f"  Press Ctrl+C to stop\n")

        try:
            time.sleep(interval_minutes * 60)
        except KeyboardInterrupt:
            print("\nAutopilot stopped.")
            break


def show_status():
    stats = load_stats()
    dataset = Path("data") / "dataset.json"
    model = Path("data") / "model.pkl"

    print(f"Dataset: {dataset.stat().st_size // 1024} KB" if dataset.exists() else "Dataset: none")
    print(f"Model:   {'exists' if model.exists() else 'none'}")
    print()
    print(f"Total articles:     {stats['total_articles']}")
    print(f"Last retrain at:    {stats['last_retrain_count']} articles")
    print(f"Retrain count:      {stats['retrain_count']}")
    next_t = retrain_threshold(stats["last_retrain_count"])
    print(f"Next retrain at:    {next_t} articles")
    print(f"Need {next_t - stats['last_retrain_count']} more")

    if stats["retrain_history"]:
        last = stats["retrain_history"][-1]
        print(f"Last retrain:       {last['at']} ({last['total_articles']} articles)")
    print()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "loop":
        interval = int(sys.argv[2]) if len(sys.argv) > 2 else 60
        run_loop(interval)
    elif len(sys.argv) > 1 and sys.argv[1] == "status":
        show_status()
    else:
        collect_once()
