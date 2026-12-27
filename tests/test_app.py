"""Offline tests. The fake client only checks our tool loop and error handling, NOT real Gemini quality."""
import json
from types import SimpleNamespace as NS

import httpx
import pytest
from fastapi.testclient import TestClient

import agent
import main
from api import app
from rag import search_policies

client = TestClient(app)


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("TRIAGE_MODE", "offline")
    monkeypatch.setenv("LOG_FILE", str(tmp_path / "log.jsonl"))
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.6")


def post(body="Please cancel order B456.", **extra):
    return client.post("/triage", json={"ticket_id": "X1", "subject": "Help", "body": body, **extra})


def test_valid_ticket_and_private_log(tmp_path):
    res = post(customer_email="secret@example.com")
    assert res.status_code == 200 and res.json()["citations"] and not res.json()["escalated"]
    log = (tmp_path / "log.jsonl").read_text()
    assert "secret@example.com" not in log and "cancel order" not in log


@pytest.mark.parametrize("field", ["subject", "body"])
def test_empty_fields_rejected(field):
    ticket = {"ticket_id": "X1", "subject": "a", "body": "b", field: "   "}
    assert client.post("/triage", json=ticket).status_code == 422


def test_bad_json():
    res = client.post("/triage", content="{bad", headers={"content-type": "application/json"})
    assert res.status_code == 400


def test_low_confidence_escalates():
    res = post("Hmm, something odd.").json()
    assert res["escalated"] and "Low confidence" in res["escalation_reason"]
    assert "escalate_to_human" in res["tools_called"]


def test_unknown_order_escalates():
    assert post("Please cancel order Z999.").json()["escalated"]


def test_no_retrieval_escalates(monkeypatch):
    monkeypatch.setattr(agent, "search_policies", lambda q: [])
    assert "No policy was retrieved" in post().json()["escalation_reason"]


def test_tool_failure_escalates(monkeypatch):
    def boom(q):
        raise OSError("disk")
    monkeypatch.setattr(agent, "search_policies", boom)
    res = post()
    assert res.status_code == 200 and "A tool failed" in res.json()["escalation_reason"]


@pytest.mark.parametrize("error,status", [(httpx.ReadTimeout("slow"), 504), (RuntimeError("down"), 502)])
def test_llm_errors(monkeypatch, error, status):
    def fail(ticket):
        raise error
    monkeypatch.setattr(agent, "triage", fail)
    res = post()
    assert res.status_code == status and res.json()["escalated"]


def test_missing_key(monkeypatch):
    monkeypatch.setenv("TRIAGE_MODE", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    assert post().status_code == 503


def test_gemini_tool_loop_and_fake_citation_blocked(monkeypatch):
    monkeypatch.setenv("TRIAGE_MODE", "gemini")

    def step(name, args):
        return NS(type="function_call", name=name, arguments=args, id=name)
    turns = iter([
        NS(id="1", steps=[step("lookup_order_status", {"order_id": "B456"})]),
        NS(id="2", steps=[step("submit_triage", {"category": "cancellation_request", "reply": "Done!",
                                                 "confidence": 0.99, "citations": ["made#up"]})]),
    ])
    fake = NS(interactions=NS(create=lambda **kw: next(turns)))
    out = agent.triage({"ticket_id": "X1", "subject": "Cancel", "body": "Cancel B456"}, client=fake)
    assert out["escalated"] and out["citations"] == [] and out["reply"] == agent.HOLDING_REPLY


def test_earlier_weeks_still_work():
    assert main.lookup_order_status("a123")["status"] == "Shipped"
    assert not main.lookup_order_status("###")["found"]
    assert search_policies("refund timeline")[0]["topic"] == "refund"
    assert search_policies("zebra") == []
