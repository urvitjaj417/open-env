import sys
import os
import json

# All environment and grader logic is inlined here.
# No local module imports — eliminates all import-related crashes.

VALID_PRIORITIES = ["urgent", "high", "medium", "low"]
VALID_DEPARTMENTS = ["billing", "technical", "general", "returns", "escalation"]

TICKETS = {
    "task_1": {
        "ticket_id": "TKT-001",
        "subject": "Payment declined but money was charged",
        "body": "Hi, I tried to purchase a Pro plan today. The payment page said it failed but my bank shows a $49 charge. Please fix this ASAP.",
        "sender_email": "user@example.com",
        "timestamp": "2024-03-15T09:23:00Z",
        "_priority": "urgent",
        "_department": "billing",
    },
    "task_2": {
        "ticket_id": "TKT-002",
        "subject": "API returning 500 errors intermittently",
        "body": "Our integration has been getting random 500 errors from your API since yesterday. Happens about 1 in 20 requests. This is affecting our production customers.",
        "sender_email": "dev@partner.io",
        "timestamp": "2024-03-15T14:05:00Z",
        "_priority": "high",
        "_department": "technical",
    },
    "task_3": {
        "ticket_id": "TKT-003",
        "subject": "How do I export my data before cancelling?",
        "body": "I'm thinking of cancelling my subscription and want to export all my project data first. Also, will my data be deleted immediately upon cancellation?",
        "sender_email": "user2@example.com",
        "timestamp": "2024-03-15T11:47:00Z",
        "_priority": "medium",
        "_department": "general",
    },
}

PRIORITY_LEVELS = {p: i for i, p in enumerate(VALID_PRIORITIES)}

TASK_IDS = ["task_1", "task_2", "task_3"]

API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1").rstrip("/")
API_KEY = os.environ.get("API_KEY", os.environ.get("OPENAI_API_KEY", "no-key"))
MODEL = os.environ.get("MODEL_NAME", os.environ.get("MODEL", "gpt-3.5-turbo"))


def priority_score(pred, truth):
    diff = abs(PRIORITY_LEVELS.get(pred, 2) - PRIORITY_LEVELS.get(truth, 2))
    if diff == 0: return 1.0
    if diff == 1: return 0.5
    return 0.0


def grade(task_id, priority, department, response_draft):
    ticket = TICKETS[task_id]
    truth_p = ticket["_priority"]
    truth_d = ticket["_department"]
    p = priority_score(priority, truth_p)
    d = 1.0 if department == truth_d else 0.0

    if task_id == "task_1":
        return round(p, 4)
    elif task_id == "task_2":
        return round(0.4 * p + 0.6 * d, 4)
    else:
        text = response_draft.lower()
        r = 0.0
        if any(g in text for g in ["hi", "hello", "thank"]):
            r += 0.2
        if len(response_draft.split()) >= 30:
            r += 0.15
        if any(n in text for n in ["will", "please", "you can", "team"]):
            r += 0.25
        r += 0.1
        return round(0.25 * p + 0.25 * d + 0.50 * min(r, 1.0), 4)


def get_llm_action(client, ticket):
    try:
        from openai import OpenAI
    except ImportError:
        return "medium", "general", "Thank you for contacting support. We will follow up shortly."

    prompt = f"""You are a customer support triage agent. Respond with JSON only.

TICKET:
Subject: {ticket['subject']}
From: {ticket['sender_email']}
Body: {ticket['body']}

Return ONLY this JSON object:
{{
  "priority": "urgent|high|medium|low",
  "department": "billing|technical|general|returns|escalation",
  "response_draft": "your professional reply",
  "reasoning": "brief reason"
}}"""

    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=600,
            timeout=30,
        )
        raw = completion.choices[0].message.content.strip()
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw.strip())
        p = str(data.get("priority", "medium")).lower().strip()
        d = str(data.get("department", "general")).lower().strip()
        r = str(data.get("response_draft", ""))
        return (
            p if p in VALID_PRIORITIES else "medium",
            d if d in VALID_DEPARTMENTS else "general",
            r,
        )
    except Exception as e:
        print(f"[WARN] LLM call failed: {e}", flush=True)
        return "medium", "general", "Thank you for contacting support. We will follow up shortly."


def run():
    try:
        from openai import OpenAI
        client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)
    except Exception as e:
        print(f"[WARN] OpenAI client init failed: {e}", flush=True)
        client = None

    for task_id in TASK_IDS:
        print(f"[START] task={task_id}", flush=True)
        try:
            ticket = TICKETS[task_id]
            priority, department, response_draft = get_llm_action(client, ticket)
            reward = grade(task_id, priority, department, response_draft)
            print(f"[STEP] step=1 reward={reward}", flush=True)
            print(f"[END] task={task_id} score={reward} steps=1", flush=True)
        except Exception as e:
            print(f"[STEP] step=1 reward=0.0", flush=True)
            print(f"[END] task={task_id} score=0.0 steps=1", flush=True)
            print(f"[ERROR] {e}", flush=True)


if __name__ == "__main__":
    run()
    sys.exit(0)
