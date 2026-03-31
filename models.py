from pydantic import BaseModel, validator, Field
from typing import Optional, Dict, Any, List


VALID_PRIORITIES = ["urgent", "high", "medium", "low"]
VALID_DEPARTMENTS = ["billing", "technical", "general", "returns", "escalation"]


class Observation(BaseModel):
    ticket_id: str
    subject: str
    body: str
    sender_email: str
    timestamp: str
    task_id: str
    step_count: int = 0
    history: List[Dict[str, Any]] = Field(default_factory=list)
    context: Dict[str, Any] = Field(default_factory=dict)


class Action(BaseModel):
    priority: str
    department: str
    response_draft: str = ""
    reasoning: str = ""

    # BUG FIX #1: Without validators, invalid priority/department strings
    # silently pass through and break graders downstream with KeyError
    @validator("priority")
    def validate_priority(cls, v):
        v = v.lower().strip()
        if v not in VALID_PRIORITIES:
            raise ValueError(
                f"priority '{v}' is invalid. Must be one of: {VALID_PRIORITIES}"
            )
        return v

    @validator("department")
    def validate_department(cls, v):
        v = v.lower().strip()
        if v not in VALID_DEPARTMENTS:
            raise ValueError(
                f"department '{v}' is invalid. Must be one of: {VALID_DEPARTMENTS}"
            )
        return v


class StepResult(BaseModel):
    observation: Observation
    reward: float
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)


class GraderResult(BaseModel):
    task_id: str
    score: float  # 0.0 - 1.0
    breakdown: Dict[str, float]
    feedback: str


class TaskInfo(BaseModel):
    task_id: str
    name: str
    description: str
    difficulty: str
    action_schema: Dict[str, Any]
