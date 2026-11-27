"""Append-only test-access log + once-per-(task, system) guard (pre-registration rule R3)."""
from __future__ import annotations

import json
import time
from pathlib import Path

LOG = Path(__file__).resolve().parents[2] / "benchmarks" / "reports" / "multi" / "test_access_log.jsonl"


def already_scored(task: str, system: str, log: Path = LOG) -> bool:
    if not log.exists():
        return False
    for line in log.read_text().splitlines():
        r = json.loads(line)
        if r["task"] == task and r["system"] == system:
            return True
    return False


def log_access(task: str, system: str, n_rows: int, purpose: str, log: Path = LOG) -> None:
    """Refuses a second scoring of the same (task, system); never overwrites (append mode)."""
    if already_scored(task, system, log):
        raise RuntimeError(f"test split of {task} already scored for {system}; R3 allows exactly one access")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps({"ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "task": task,
                            "system": system, "n_rows": n_rows, "purpose": purpose}) + "\n")
