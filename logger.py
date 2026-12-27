"""Request log: ids, categories and tool names only. No ticket text, emails or keys."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def log_request(ticket_id, category, tools, escalated, status=200):
    path = Path(os.getenv("LOG_FILE") or Path(__file__).parent / "logs" / "triage.jsonl")
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "ticket_id": ticket_id,
             "category": category, "tools_called": tools, "escalated": escalated, "status": status}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError as err:
        print(f"Warning: could not write log ({type(err).__name__}).")
