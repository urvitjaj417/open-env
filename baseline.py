"""
baseline.py — Baseline inference script for CustomerSupportTriage-v1.

Uses the OpenAI API client (OPENAI_API_KEY env var) to run a language model
against all 3 tasks and produce reproducible scores.

Usage:
    export OPENAI_API_KEY=sk-...
    python baseline.py

    # Optional: point at a local or deployed server
    export ENV_BASE_URL=http://localhost:7860
    python baseline.py
"""

import os
import json
import sys
import requests
from openai import OpenAI

ENV_BASE_URL = os.environ.get("ENV_BASE_URL", "http://localhost:7860")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = "gpt-4o-mini"  # cheap and fast for baseline
TASK_IDS = ["task_1", "task_2", "task_3"]


# ---------------------------------------------------------------------------
# BUG FIX #14: The baseline must handle API errors gracefully and still
# produce a score (0.0) rather than crashing — the pre-submission checker
# expects the script to "complete without error and produce scores".
# ---------------------------------------------------------------------------

def call_env(method: str, path: str, payload: dict = None) -> dict:
    url = f"{ENV_BASE_URL}{path}"
    try:
        if method == "GET":
            resp = requests.get(url, params=payload, timeout=30)
        else:
            resp = requests.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"  [ENV ERROR] {method} {path}: {e}")
        return {}


def run_agent_on_task(client: OpenAI, task_id: str) -> float:
    """Run the LLM agent on one task. Returns score 0.0-1.0."""
    print(f"\n--- Task: {task_id} ---")

    # 1. Reset environment
    reset_resp = call_env("POST", "/reset", {"task_id": task_id})
    session_id = reset_resp.get("session_id")
    observation = reset_resp.get("observation", {})

    if not session_id:
        print(f"  [SKIP] Could not start episode for {task_id}")
        return 0.0

    print(f"  Ticket: {observation.get('subject', '?')}")

    # 2. Build prompt for the LLM
    prompt = f"""You are a customer support triage agent. Read the ticket below and respond with a JSON object.

TICKET:
Subject: {observation.get('subject', '')}
From: {observation.get('sender_email', '')}
Body: {observation.get('body', '')}

You must return ONLY a valid JSON object with these fields:
{{
  "priority": "<one of: urgent, high, medium, low>",
  "department": "<one of: billing, technical, general, returns, escalation>",
  "response_draft": "<a professional reply to send to the customer>",
  "reasoning": "<brief explanation of your triage decision>"
}}

Return ONLY the JSON. No explanation, no markdown fences."""

    # 3. Call LLM
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,  # deterministic — required for reproducibility
            max_tokens=600,
        )
        raw = completion.choices[0].message.content.strip()

        # BUG FIX #15: LLMs sometimes wrap JSON in ```json ... ``` fences.
        # Strip them before parsing or you get a JSONDecodeError.
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        action_data = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"  [PARSE ERROR] Could not parse LLM response as JSON: {e}")
        print(f"  Raw response: {raw[:200]}")
        action_data = {"priority": "medium", "department": "general", "response_draft": ""}
    except Exception as e:
        print(f"  [LLM ERROR] {e}")
        action_data = {"priority": "medium", "department": "general", "response_draft": ""}

    print(f"  Agent decision: priority={action_data.get('priority')} dept={action_data.get('department')}")

    # 4. Step the environment
    step_resp = call_env("POST", "/step", {
        "session_id": session_id,
        "action": action_data,
    })

    score = step_resp.get("reward", 0.0)
    feedback = step_resp.get("info", {}).get("feedback", "")
    print(f"  Score: {score}")
    print(f"  Feedback: {feedback}")

    return score


def main():
    if not OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY environment variable not set.")
        sys.exit(1)

    # BUG FIX #16: Verify the environment is reachable before running all tasks.
    # Failing fast here saves time and produces a clear error message.
    health = call_env("GET", "/")
    if not health:
        print(f"ERROR: Cannot reach environment at {ENV_BASE_URL}. Is it running?")
        sys.exit(1)
    print(f"Environment health: {health}")

    client = OpenAI(api_key=OPENAI_API_KEY)
    all_scores = {}

    for task_id in TASK_IDS:
        score = run_agent_on_task(client, task_id)
        all_scores[task_id] = score

    print("\n" + "=" * 50)
    print("BASELINE RESULTS")
    print("=" * 50)
    for task_id, score in all_scores.items():
        bar = "#" * int(score * 20)
        print(f"  {task_id}: {score:.4f}  [{bar:<20}]")

    avg = sum(all_scores.values()) / len(all_scores)
    print(f"\n  Average: {avg:.4f}")
    print("=" * 50)

    # Write results to file for CI/CD pipelines
    with open("baseline_scores.json", "w") as f:
        json.dump({"model": MODEL, "scores": all_scores, "average": avg}, f, indent=2)
    print("\nResults saved to baseline_scores.json")


if __name__ == "__main__":
    main()
