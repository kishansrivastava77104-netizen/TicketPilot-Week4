"""Week 4: FastAPI wrapper around the triage agent."""
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

import agent
from logger import log_request
from main import format_error

app = FastAPI(title="TicketPilot", version="1.0")


class Ticket(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    ticket_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=5000)
    customer_email: Optional[str] = Field(default=None, max_length=254, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def error(status, kind, message, **extra):
    return JSONResponse(status_code=status, content={"error": kind, "message": message, **extra})


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    if any(e["type"] == "json_invalid" for e in exc.errors()):
        return error(400, "invalid_json", "Request body is not valid JSON.")
    details = [
        {"field": ".".join(str(p) for p in e["loc"][1:]) or "body", "problem": e["msg"]}
        for e in exc.errors()
    ]
    return error(422, "invalid_input", "Ticket validation failed.", details=details)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/triage")
def triage_ticket(ticket: Ticket):
    try:
        result = agent.triage(ticket.model_dump())
    except Exception as err:
        err_status = getattr(err, "status_code", None) or getattr(err, "code", None)
        if isinstance(err, agent.ConfigError):
            status, kind, message = 503, "not_configured", str(err)
        elif isinstance(err, TimeoutError) or "timeout" in type(err).__name__.lower():
            status, kind, message = 504, "timeout", "The model took too long to respond."
        elif err_status == 429:
            status, kind, message = 503, "quota_exhausted", "API rate limit or quota reached. Try later."
        else:
            status, kind, message = 502, "agent_failure", format_error(err)

        log_request(ticket.ticket_id, None, ["escalate_to_human"], True, status)
        return error(
            status,
            kind,
            message,
            ticket_id=ticket.ticket_id,
            escalated=True,
            escalation_reason="Automatic triage failed. Route this ticket to a human.",
        )

    log_request(ticket.ticket_id, result["category"], result["tools_called"], result["escalated"])
    return result
