"""Run eval_tickets.json through POST /triage and score the results."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import httpx

ROOT = Path(__file__).parent


def check(expected, got):
    problems = []
    if got["category"] != expected["expected_category"]:
        problems.append(f"category {got['category']} != {expected['expected_category']}")
    topic = expected.get("expected_policy")
    if topic:
        if topic not in got["retrieved_topics"]:
            problems.append(f"policy '{topic}' not retrieved")
        if not any(c["citation"].startswith(topic + "#") for c in got["citations"]):
            problems.append(f"policy '{topic}' not cited")
    if got["escalated"] != expected["expected_escalation"]:
        problems.append(f"escalated={got['escalated']}, expected {expected['expected_escalation']}")
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["gemini", "offline"], help="ignored with --url")
    parser.add_argument("--url", help="evaluate a running server, e.g. http://127.0.0.1:8000")
    parser.add_argument("--file", default=str(ROOT / "eval_tickets.json"))
    args = parser.parse_args()

    if args.url:
        client = httpx.Client(base_url=args.url, timeout=120)
    else:
        if args.mode:
            os.environ["TRIAGE_MODE"] = args.mode
        os.environ.setdefault("LOG_FILE", str(Path(tempfile.gettempdir()) / "ticketpilot_eval.jsonl"))
        from fastapi.testclient import TestClient
        from api import app
        client = TestClient(app)

    tickets = json.loads(Path(args.file).read_text(encoding="utf-8"))
    passed = errors = categories = 0
    modes = set()
    for t in tickets:
        payload = {k: t[k] for k in ("ticket_id", "subject", "body")}
        try:
            res = client.post("/triage", json=payload)
            got = res.json()
            if res.status_code != 200:
                errors += 1
                problems = [f"ERROR {res.status_code}: {got.get('message')}"]
            else:
                modes.add(got["mode"])
                categories += got["category"] == t["expected_category"]
                problems = check(t, got)
        except (httpx.HTTPError, ValueError) as err:
            errors += 1
            problems = [f"ERROR: {type(err).__name__}"]
        passed += not problems
        print(f"{'PASS' if not problems else 'FAIL'}  {t['ticket_id']}  {t['subject']}"
              + (f"  -> {'; '.join(problems)}" if problems else ""))

    total = len(tickets)
    if not total:
        sys.exit("No tickets to evaluate.")
    print(f"\nMode: {', '.join(sorted(modes)) or 'no successful responses'}")
    print(f"Total Tickets: {total}\nPassed: {passed}\nFailed: {total - passed} (of which request errors: {errors})")
    print(f"Category accuracy: {categories / total:.0%}")
    print(f"Accuracy: {passed / total:.0%}")


if __name__ == "__main__":
    main()
