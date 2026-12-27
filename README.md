# TicketPilot: Support Ticket Triage Agent

SkillMe AI Engineer Internship, Weeks 1 to 4. TicketPilot classifies a support ticket, looks up the order, retrieves policy, drafts a reply with citations, and escalates to a human when it cannot verify the answer. All orders and policies are dummy sample data.

## Features
- Week 1: order status tool calling (`main.py`, unchanged)
- Week 2: multi-tool agent: `lookup_order_status`, `search_policies`, `escalate_to_human`, `submit_triage`
- Week 3: policy retrieval with citations (local BM25 keyword search, not vector embeddings)
- Week 4: FastAPI, validation, evals, guardrails, request logging

## Tech stack
Python 3.10+, Gemini Interactions API (`google-genai`), FastAPI, Uvicorn, Pydantic, pytest.

## Structure
```
main.py          Week 1 CLI
agent.py         triage agent + guardrails
rag.py           policy retrieval
policies/        sample policy documents
api.py           POST /triage, GET /health
logger.py        logs/triage.jsonl
evaluate.py      evaluation runner
eval_tickets.json / eval_holdout.json
eval_results_*.txt
tests/test_app.py
orders.json
```

## Install (PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

## Environment variables (`.env`)
| Name | Meaning |
|---|---|
| `GEMINI_API_KEY` | Needed for gemini mode and `main.py` |
| `GEMINI_MODEL` | Optional model override |
| `TRIAGE_MODE` | `gemini` (default) or `offline` |
| `CONFIDENCE_THRESHOLD` | Default `0.6` |

Gemini mode never falls back to offline silently. Every response states its `mode`.

## Run
```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m uvicorn api:app --reload
```
Open http://127.0.0.1:8000/docs to try the API.

## API example
```powershell
Invoke-RestMethod http://127.0.0.1:8000/triage -Method Post -ContentType "application/json" -Body '{"ticket_id":"T1","subject":"Cancel","body":"Please cancel order B456"}'
```
The response has `category`, `reply`, `tools_called`, `citations`, `retrieved_topics`, `confidence`, `escalated`, `escalation_reason`, `mode`.

## Evaluate and test
```powershell
.\.venv\Scripts\python.exe evaluate.py --mode offline
.\.venv\Scripts\python.exe evaluate.py --mode gemini
.\.venv\Scripts\python.exe -m pytest -q
```
A ticket passes only if category, policy retrieval, citation and escalation all match.

## Evaluation results (offline mode)
| Run | Passed | Accuracy |
|---|---|---|
| 14 tickets, before fixes | 7/14 | 50% |
| 14 tickets, after fixes | 14/14 | 100% |
| 6 unseen tickets | 0/6 | 0% |

Fixes: added missing phrases and category priority, treated rule questions without an order ID as `policy_question`, and cited the policy matching the category instead of the top search hit.

The 100% is on the same tickets used to tune the rules. The unseen result shows the offline rules do not generalise. **Gemini mode has not been evaluated yet.**

## Guardrails and error handling
Escalates on: confidence below threshold, no policy retrieved, missing or unretrieved citation, no verified order, unknown order ID, tool failure, and refund, damage or missing delivery cases. An escalated reply is replaced with a safe holding message.

Errors: 400 bad JSON, 422 invalid input, 502 model failure, 503 missing key or quota, 504 timeout. Logs hold only ticket ID, category, tools, time, escalation and status.

## Known limitations
- `escalate_to_human` marks the response; it does not open a ticket in a real helpdesk.
- The API has no authentication, and `customer_email` is not checked against order ownership (the order data has no emails). Run it locally only.
- Confidence is model self-reported or a keyword heuristic; neither is calibrated.
- A citation check proves the policy was retrieved, not that every sentence of a Gemini reply follows from it.
- Gemini mode receives ticket text with emails and long numbers masked; names are not masked.

---

## Week 1: OrderPilot CLI

CLI order status assistant built in Python using the Gemini Interactions API and function calling. The model decides when it needs to look up an order from `orders.json` and when it can just reply directly.

Built for the SkillMe AI Engineer Internship (Week 1). All data in `orders.json` is dummy data.

### Files
- `main.py` - tool schema, lookup function, Gemini loop, and chat CLI
- `orders.json` - 6 sample orders
- `requirements.txt` - Python packages (`google-genai`, `python-dotenv`)
- `.env.example` - template for your API key
- `.gitignore` - keeps `.env`, `.venv/`, and `__pycache__/` out of git

### Setup

PowerShell:
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

CMD:
```bat
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

Get a free API key from https://aistudio.google.com/apikey and put it in `.env`:
```
GEMINI_API_KEY=your_key_here
```

Default model is `gemini-3.8-flash`. If it returns 503 (busy) or isn't available on your key, set another model in `.env`, for example:
```
GEMINI_MODEL=gemini-3.5-flash-lite
```

### Run
```
.venv\Scripts\python.exe main.py
.venv\Scripts\python.exe main.py --debug
```
`--debug` prints the raw model steps and tool results.

### Example
```
User: Where is order A123?
OrderPilot: Order A123 (Wireless Earbuds for Aarav Sharma) has been shipped and is estimated to be delivered on 2026-12-25.

User: Check order XYZ999
OrderPilot: I couldn't find an order with the ID XYZ999. Please check the order ID and try again.
```

### Quick checks
With `--debug`:
- [ ] `Where is order A123?` calls `lookup_order_status` and returns Shipped / 2026-12-25
- [ ] `Check order XYZ999` calls `lookup_order_status` and says not found
- [ ] `What is Python?` replies without a tool call
- [ ] `Check order ###` asks for a valid ID instead of crashing
- [ ] Pressing Enter on a blank line prints `Type a question first.`
- [ ] Running without `GEMINI_API_KEY` shows the missing key message

Test lookup alone:
```
.venv\Scripts\python.exe -c "from main import lookup_order_status as f; print(f('A123')); print(f('')); print(f(None))"
```
