"""
CustomerSupportTriageEnv — OpenEnv-compliant environment.

Real-world task: An AI agent reads customer support tickets and must
triage them by classifying priority, routing to the right department,
and drafting an appropriate initial response.

BUG FIX #4: A single shared environment instance in a multi-threaded
FastAPI server will corrupt state across concurrent requests. This class
is stateless-per-session — the app layer passes a session dict in and
out rather than relying on instance variables shared across requests.
Each session gets its own isolated state dictionary.
"""

from typing import Dict, Any, Optional, Tuple
from models import Observation, Action, StepResult, VALID_PRIORITIES, VALID_DEPARTMENTS
from tasks import TICKETS, TASK_GRADERS, get_task_info

MAX_STEPS = 1  # Each ticket is a single-step episode (triage then done)


class CustomerSupportTriageEnv:

    # ------------------------------------------------------------------
    # OpenEnv interface
    # ------------------------------------------------------------------

    def reset(self, task_id: str = "task_1") -> Tuple[Observation, Dict[str, Any]]:
        """
        Start a new episode for the given task.
        Returns (observation, session_state).
        Caller must persist session_state between calls.
        """
        # BUG FIX #5: Validate task_id early — if invalid, fail loudly at
        # reset() time rather than silently at step() time with a KeyError.
        if task_id not in TICKETS:
            valid = list(TICKETS.keys())
            raise ValueError(f"Unknown task_id '{task_id}'. Valid: {valid}")

        ticket = TICKETS[task_id]
        session_state: Dict[str, Any] = {
            "task_id": task_id,
            "step_count": 0,
            "done": False,
            "last_action": None,
            "last_reward": None,
        }

        obs = self._build_observation(ticket, session_state)
        return obs, session_state

    def step(
        self, action: Action, session_state: Dict[str, Any]
    ) -> StepResult:
        """
        Execute one action within an episode.
        Returns StepResult with observation, reward, done, info.
        """
        # BUG FIX #6: Calling step() after done=True should not silently
        # continue — it should raise so the caller knows the episode ended.
        if session_state.get("done", False):
            raise RuntimeError(
                "step() called on a completed episode. Call reset() first."
            )

        task_id = session_state["task_id"]
        ticket = TICKETS[task_id]
        grader = TASK_GRADERS[task_id]

        # Grade the action
        result = grader(action, ticket)

        session_state["step_count"] += 1
        session_state["last_action"] = action.dict()
        session_state["last_reward"] = result.score

        # BUG FIX #7: done must be set BEFORE building the next observation
        # so the observation's step_count is accurate and done is consistent.
        session_state["done"] = session_state["step_count"] >= MAX_STEPS

        obs = self._build_observation(ticket, session_state)

        return StepResult(
            observation=obs,
            reward=result.score,
            done=session_state["done"],
            info={
                "grader_breakdown": result.breakdown,
                "feedback": result.feedback,
                "task_id": task_id,
            },
        )

    def state(self, session_state: Dict[str, Any]) -> Dict[str, Any]:
        """Return the current session state (snapshot for the caller)."""
        # Return a copy — never expose mutable internals directly
        return dict(session_state)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_observation(
        self, ticket: Dict[str, Any], session_state: Dict[str, Any]
    ) -> Observation:
        # Strip internal ground-truth keys (prefixed with _) from observation.
        # BUG FIX #8: Leaking _priority / _department into the observation
        # would let a trivial agent cheat by reading ground truth directly.
        return Observation(
            ticket_id=ticket["ticket_id"],
            subject=ticket["subject"],
            body=ticket["body"],
            sender_email=ticket["sender_email"],
            timestamp=ticket["timestamp"],
            task_id=session_state["task_id"],
            step_count=session_state["step_count"],
            context={},
        )

    def action_space(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "priority": {"type": "string", "enum": VALID_PRIORITIES},
                "department": {"type": "string", "enum": VALID_DEPARTMENTS},
                "response_draft": {"type": "string"},
                "reasoning": {"type": "string"},
            },
            "required": ["priority", "department"],
        }

    def observation_space(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
                "sender_email": {"type": "string"},
                "timestamp": {"type": "string"},
                "task_id": {"type": "string"},
                "step_count": {"type": "integer"},
                "history": {"type": "array"},
                "context": {"type": "object"},
            },
        }
