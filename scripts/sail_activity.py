"""Read SAIL's terminal activity evidence for an unsuccessful submission."""

from datetime import datetime
import json
import os
from pathlib import Path
from urllib import parse, request

from castle_harness.sail import MODEL, NoRedirect


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def match_failed_activity(rows, model, started, stopped):
    """Require a unique failed request at both boundaries with zero usage."""
    nearby = [
        row
        for row in rows
        if row.get("model") == model
        and row.get("sla") == "asap"
        and abs(timestamp(row["created_at"]) - started) < 3
        and row.get("updated_at")
        and abs(timestamp(row["updated_at"]) - stopped) < 5
    ]
    if len(nearby) != 1:
        return None
    row = nearby[0]
    counts = ("input_tokens", "cached_input_tokens", "output_tokens", "total_tokens")
    if (
        row.get("status") == "failed"
        and row.get("response_id")
        and 0 <= timestamp(row["created_at"]) - started < 2
        and abs(timestamp(row["updated_at"]) - stopped) < 5
        and all(row.get(name) == 0 for name in counts)
    ):
        return row
    return None


def confirmed_failure(started, stopped):
    params = parse.urlencode(dict(range="1h", limit=100, sort="created"))
    path = os.environ.get("SAIL_KEY_FILE")
    if not path:
        return None
    req = request.Request(
        "https://api.sailresearch.com/v2/usage/tasks?" + params,
        headers={"Authorization": "Bearer " + Path(path).read_text().strip()},
    )
    try:
        with request.build_opener(NoRedirect()).open(req, timeout=10) as response:
            result = json.load(response)
        rows = result.get("tasks", [])
        covers_start = not result.get("next_cursor") or (
            rows and min(timestamp(row["created_at"]) for row in rows) < started - 3
        )
        if result.get("available") is True and covers_start:
            return match_failed_activity(rows, MODEL, started, stopped)
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None
