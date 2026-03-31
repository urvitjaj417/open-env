---
title: CustomerSupportTriage-v1
emoji: 🎫
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
tags:
  - openenv
---

# CustomerSupportTriage-v1

An OpenEnv-compliant environment where an AI agent triages customer support tickets.

## Environment Description

Customer support teams receive hundreds of tickets daily. Every ticket needs to be:

1. **Prioritized** — Is this urgent? Will a customer churn if not handled in the hour?
2. **Routed** — Which team handles this? Billing, technical, returns?
3. **Acknowledged** — A good first response sets expectations and builds trust.

This environment trains agents to do all three. It's a real workflow that every SaaS company runs every day.

## Motivation

Most RL environments are games. But agents that can triage support queues, review pull requests, or clean datasets are immediately economically useful. This environment targets one of the highest-volume real-world NLP tasks with clear, deterministic success criteria — making it easy to measure agent improvement.

## Tasks

| Task ID | Name | Difficulty | Scoring |
|---------|------|------------|---------|
| `task_1` | Priority Classification | Easy | 100% priority accuracy |
| `task_2` | Priority + Department Routing | Medium | 40% priority + 60% department |
| `task_3` | Full Triage with Response | Hard | 25% priority + 25% department + 50% response quality |

**Grader scoring details:**
- Priority: exact match = 1.0, off by one level = 0.5, otherwise 0.0
- Department: exact match = 1.0, wrong = 0.0
- Response quality: rubric-based (greeting, issue acknowledgment, next steps, length, tone)

All scores are in the range **[0.0, 1.0]**.

## Observation Space

```json
{
  "ticket_id": "string",
  "subject": "string",
  "body": "string",
  "sender_email": "string",
  "timestamp": "ISO 8601 datetime string",
  "task_id": "string",
  "step_count": "integer",
  "history": "array of past actions",
  "context": "object (additional metadata)"
}
```

## Action Space

```json
{
  "priority": "one of: urgent, high, medium, low",
  "department": "one of: billing, technical, general, returns, escalation",
  "response_draft": "string (professional reply to customer)",
  "reasoning": "string (explanation of decision)"
}
```

`priority` and `department` are required. `response_draft` is required for `task_3`.

## Reward Function

Reward is provided after each step (episodes are 1 step long).

- Partial credit is awarded at every level — a wrong department with a correct priority still earns partial score.
- Response quality rewards incremental improvement: a response that addresses the issue but lacks a greeting still scores better than an empty response.
- No reward shaping beyond the grader — what you see is what matters.

## Baseline Scores

| Task | Baseline Agent | Score |
|------|---------------|-------|
| `task_1` | Deterministic default (priority=medium) | ~0.50 |
| `task_2` | Deterministic default (medium, general) | ~0.20 |
| `task_3` | Deterministic default + template response | ~0.38 |

A GPT-4o-mini agent scores roughly **0.72 average** across all 3 tasks at temperature=0.

## Setup

### Local Development

```bash
git clone <your-repo>
cd support_triage_env

pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 7860
```

### Docker

```bash
docker build -t support-triage-env .
docker run -p 7860:7860 support-triage-env
```

The server starts at `http://localhost:7860`.

## API Usage

### Start an episode

```bash
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "task_1"}'
```

Response:
```json
{
  "session_id": "uuid-here",
  "observation": { "ticket_id": "TKT-001", "subject": "...", ... }
}
```

### Take an action

```bash
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "uuid-here",
    "action": {
      "priority": "urgent",
      "department": "billing",
      "response_draft": "Hi, thank you for reaching out..."
    }
  }'
```

### List all tasks

```bash
curl http://localhost:7860/tasks
```

### Run deterministic baseline

```bash
curl -X POST http://localhost:7860/baseline
```

### Run LLM baseline

```bash
export OPENAI_API_KEY=sk-...
export ENV_BASE_URL=http://localhost:7860
python baseline.py
```

## Environment Validation

Before submitting, run the validator against the live server:

```bash
# Confirm health check
curl http://localhost:7860/

# Confirm reset works
curl -X POST http://localhost:7860/reset -H "Content-Type: application/json" -d '{"task_id":"task_1"}'

# Confirm tasks endpoint
curl http://localhost:7860/tasks

# Confirm baseline endpoint
curl -X POST http://localhost:7860/baseline
```

## File Structure

```
support_triage_env/
├── app.py            # FastAPI server
├── env.py            # OpenEnv core (reset/step/state)
├── models.py         # Pydantic models
├── tasks.py          # Task definitions and graders
├── baseline.py       # LLM baseline inference script
├── openenv.yaml      # Environment metadata
├── Dockerfile
├── requirements.txt
└── README.md
```
