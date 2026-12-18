"""HTTP adapter for the customer support triage environment."""
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from env import CustomerSupportTriageEnv
from models import Action
from tasks import TICKETS, get_task_info

app = FastAPI(title="Customer Support Triage")
environment = CustomerSupportTriageEnv()
sessions: dict[str, dict] = {}
sessions_lock = Lock()
MAX_SESSIONS = 1000


class ResetRequest(BaseModel):
    task_id: str = "task_1"


class StepRequest(BaseModel):
    session_id: str
    action: Action


@app.get("/")
def health():
    return {"status": "ok"}


@app.get("/tasks")
def tasks():
    return get_task_info()


@app.post("/reset")
def reset(request: ResetRequest):
    try:
        observation, state = environment.reset(request.task_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    session_id = str(uuid4())
    with sessions_lock:
        if len(sessions) >= MAX_SESSIONS:
            sessions.pop(next(iter(sessions)))
        sessions[session_id] = state
    return {"session_id": session_id, "observation": observation}


def _session(session_id: str) -> dict:
    state = sessions.get(session_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Unknown or expired session")
    return state


@app.post("/step")
def step(request: StepRequest):
    with sessions_lock:
        state = _session(request.session_id)
        if state["done"]:
            raise HTTPException(status_code=409, detail="Episode complete; reset first")
        return environment.step(request.action, state)


@app.get("/state")
def state(session_id: str):
    with sessions_lock:
        return environment.state(_session(session_id))


@app.post("/baseline")
def baseline():
    results = {}
    for task_id in TICKETS:
        _, state = environment.reset(task_id)
        results[task_id] = environment.step(
            Action(priority="medium", department="general"), state
        ).reward
    return {"scores": results, "average": sum(results.values()) / len(results)}
