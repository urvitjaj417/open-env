"""
Tasks for the Customer Support Ticket Triage environment.

Task 1 (easy)   - Priority classification only
Task 2 (medium) - Priority + department routing
Task 3 (hard)   - Priority + department + response quality
"""

import re
from typing import Dict, Any, List, Tuple
from models import Action, GraderResult, TaskInfo, VALID_PRIORITIES

# ---------------------------------------------------------------------------
# Ticket corpus — deterministic, never random so baselines are reproducible
# BUG FIX #2: Using random tickets per episode breaks baseline reproducibility.
# Tickets are seeded by task_id to always return the same ticket per task.
# ---------------------------------------------------------------------------

TICKETS: Dict[str, Dict[str, Any]] = {
    "task_1": {
        "ticket_id": "TKT-001",
        "subject": "Payment declined but money was charged",
        "body": (
            "Hi, I tried to purchase a Pro plan today. The payment page said it "
            "failed but my bank shows a $49 charge. Please fix this ASAP — this is "
            "really stressful."
        ),
        "sender_email": "user@example.com",
        "timestamp": "2024-03-15T09:23:00Z",
        # Ground truth
        "_priority": "urgent",
        "_department": "billing",
        "_key_phrases": ["charged", "declined", "payment", "ASAP"],
    },
    "task_2": {
        "ticket_id": "TKT-002",
        "subject": "API returning 500 errors intermittently",
        "body": (
            "Our integration has been getting random 500 errors from your API "
            "since yesterday around 3pm EST. Happens about 1 in 20 requests. "
            "We've attached logs. This is affecting our production customers."
        ),
        "sender_email": "dev@partner.io",
        "timestamp": "2024-03-15T14:05:00Z",
        "_priority": "high",
        "_department": "technical",
        "_key_phrases": ["API", "500", "production", "logs", "intermittent"],
    },
    "task_3": {
        "ticket_id": "TKT-003",
        "subject": "How do I export my data before cancelling?",
        "body": (
            "I'm thinking of cancelling my subscription next month and I want to "
            "export all my project data first. I've looked at the docs but can't "
            "find a clear export option. Can you point me to the right place? "
            "Also, will my data be deleted immediately upon cancellation?"
        ),
        "sender_email": "user2@example.com",
        "timestamp": "2024-03-15T11:47:00Z",
        "_priority": "medium",
        "_department": "general",
        "_key_phrases": [
            "export", "data", "cancel", "delete", "docs"
        ],
    },
}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

PRIORITY_LEVELS = {p: i for i, p in enumerate(VALID_PRIORITIES)}  # urgent=0 .. low=3


def _priority_score(predicted: str, truth: str) -> float:
    """Exact match = 1.0, off by one level = 0.5, otherwise 0.0."""
    diff = abs(PRIORITY_LEVELS[predicted] - PRIORITY_LEVELS[truth])
    if diff == 0:
        return 1.0
    if diff == 1:
        return 0.5
    return 0.0


def _department_score(predicted: str, truth: str) -> float:
    return 1.0 if predicted == truth else 0.0


def _response_quality_score(response: str, ticket: Dict[str, Any]) -> Tuple[float, List[str]]:
    """
    Heuristic scoring for response quality — deterministic, no LLM needed.
    Checks: greeting present, issue acknowledged, next steps mentioned,
            key phrases from ticket addressed, professional length.
    """
    text = response.lower()
    notes = []
    scores = []

    # Greeting
    has_greeting = any(g in text for g in ["hi ", "hello", "dear", "thank you for"])
    scores.append(0.2 if has_greeting else 0.0)
    notes.append("greeting present" if has_greeting else "missing greeting")

    # Acknowledges the issue
    key_phrases = ticket.get("_key_phrases", [])
    matched = sum(1 for kp in key_phrases if kp.lower() in text)
    coverage = min(matched / max(len(key_phrases), 1), 1.0)
    phrase_score = round(0.3 * coverage, 4)
    scores.append(phrase_score)
    notes.append(f"key phrase coverage {matched}/{len(key_phrases)}")

    # Next steps or resolution path
    has_next = any(n in text for n in [
        "will", "we'll", "you can", "please", "follow", "team", "here's", "step"
    ])
    scores.append(0.25 if has_next else 0.0)
    notes.append("next steps mentioned" if has_next else "no next steps")

    # Appropriate length (between 30 and 500 words)
    word_count = len(response.split())
    good_length = 30 <= word_count <= 500
    scores.append(0.15 if good_length else 0.0)
    notes.append(f"length={word_count} words ({'ok' if good_length else 'too short/long'})")

    # No all-caps rage (penalizes lazy placeholder responses)
    no_caps_abuse = response.upper() != response
    scores.append(0.1 if no_caps_abuse else 0.0)
    notes.append("tone ok" if no_caps_abuse else "all-caps response flagged")

    total = round(sum(scores), 4)
    return total, notes


# ---------------------------------------------------------------------------
# Graders
# ---------------------------------------------------------------------------

def grade_task_1(action: Action, ticket: Dict[str, Any]) -> GraderResult:
    """Easy: classify priority only."""
    truth_priority = ticket["_priority"]
    p_score = _priority_score(action.priority, truth_priority)

    # BUG FIX #3: Clamp reward to [0.0, 1.0] — float arithmetic can drift
    final = round(min(max(p_score, 0.0), 1.0), 4)

    return GraderResult(
        task_id="task_1",
        score=final,
        breakdown={"priority": p_score},
        feedback=(
            f"Predicted priority '{action.priority}', truth is '{truth_priority}'. "
            f"Score: {final}"
        ),
    )


def grade_task_2(action: Action, ticket: Dict[str, Any]) -> GraderResult:
    """Medium: priority (40%) + department routing (60%)."""
    truth_priority = ticket["_priority"]
    truth_dept = ticket["_department"]

    p_score = _priority_score(action.priority, truth_priority)
    d_score = _department_score(action.department, truth_dept)

    final = round(min(max(0.4 * p_score + 0.6 * d_score, 0.0), 1.0), 4)

    return GraderResult(
        task_id="task_2",
        score=final,
        breakdown={"priority": p_score, "department": d_score},
        feedback=(
            f"Priority: predicted='{action.priority}' truth='{truth_priority}' "
            f"score={p_score}. Department: predicted='{action.department}' "
            f"truth='{truth_dept}' score={d_score}. Final={final}"
        ),
    )


def grade_task_3(action: Action, ticket: Dict[str, Any]) -> GraderResult:
    """Hard: priority (25%) + department (25%) + response quality (50%)."""
    truth_priority = ticket["_priority"]
    truth_dept = ticket["_department"]

    p_score = _priority_score(action.priority, truth_priority)
    d_score = _department_score(action.department, truth_dept)
    r_score, notes = _response_quality_score(action.response_draft, ticket)

    final = round(
        min(max(0.25 * p_score + 0.25 * d_score + 0.50 * r_score, 0.0), 1.0), 4
    )

    return GraderResult(
        task_id="task_3",
        score=final,
        breakdown={
            "priority": p_score,
            "department": d_score,
            "response_quality": r_score,
        },
        feedback=(
            f"Priority={p_score}, Department={d_score}, "
            f"Response quality={r_score} ({'; '.join(notes)}). Final={final}"
        ),
    )


TASK_GRADERS = {
    "task_1": grade_task_1,
    "task_2": grade_task_2,
    "task_3": grade_task_3,
}


def get_task_info() -> List[TaskInfo]:
    return [
        TaskInfo(
            task_id="task_1",
            name="Priority Classification",
            description=(
                "Read a customer support ticket and classify its priority level. "
                "Only the 'priority' field is evaluated."
            ),
            difficulty="easy",
            action_schema={
                "priority": "one of: urgent, high, medium, low",
                "department": "any valid department (not graded)",
                "response_draft": "optional",
            },
        ),
        TaskInfo(
            task_id="task_2",
            name="Priority + Department Routing",
            description=(
                "Classify priority AND route to the correct department. "
                "Priority is 40% of score, department routing is 60%."
            ),
            difficulty="medium",
            action_schema={
                "priority": "one of: urgent, high, medium, low",
                "department": "one of: billing, technical, general, returns, escalation",
                "response_draft": "optional",
            },
        ),
        TaskInfo(
            task_id="task_3",
            name="Full Triage + Response",
            description=(
                "Complete triage: classify priority (25%), route department (25%), "
                "and draft a quality response (50%). Response is scored on greeting, "
                "issue acknowledgment, next steps, length, and tone."
            ),
            difficulty="hard",
            action_schema={
                "priority": "one of: urgent, high, medium, low",
                "department": "one of: billing, technical, general, returns, escalation",
                "response_draft": "required — a professional reply to the customer",
            },
        ),
    ]
