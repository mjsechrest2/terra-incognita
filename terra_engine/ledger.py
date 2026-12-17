"""Persistent append-only discovery-run ledger with deduplicated tile accounting."""
import datetime as dt
import json
import os


def record_run(ledger_path, run_entry):
    """Append a structured run record to JSONL ledger."""
    os.makedirs(os.path.dirname(os.path.abspath(ledger_path)), exist_ok=True)
    entry = dict(run_entry)
    entry.setdefault("timestamp", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def load_runs(ledger_path):
    if not os.path.exists(ledger_path):
        return []
    runs = []
    with open(ledger_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    return runs


def summarize_ledger(ledger_path):
    """Compute cumulative totals with deduplication on (source, z, x, y, dataset_version)."""
    runs = load_runs(ledger_path)
    unique_tiles = set()
    unique_sectors = set()
    totals = {
        "run_count": len(runs),
        "unique_tiles_succeeded": 0,
        "failed_tile_attempts": 0,
        "invalid_tile_attempts": 0,
        "candidate_detections": 0,
        "rejected_candidates": 0,
        "accepted_candidates": 0,
        "unique_sectors": 0,
    }
    for r in runs:
        for sid in r.get("sector_ids", []):
            unique_sectors.add(sid)
        for tk in r.get("successful_tile_keys", []):
            unique_tiles.add(tuple(tk))
        totals["failed_tile_attempts"] += int(r.get("failed_tiles", 0))
        totals["invalid_tile_attempts"] += int(r.get("invalid_tiles", 0))
        totals["candidate_detections"] += int(r.get("candidate_detections", 0))
        totals["rejected_candidates"] += int(r.get("rejected_candidates", 0))
        totals["accepted_candidates"] += int(r.get("accepted_candidates", 0))

    totals["unique_tiles_succeeded"] = len(unique_tiles)
    totals["unique_sectors"] = len(unique_sectors)
    return totals
