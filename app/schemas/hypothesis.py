from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.profile import CardProposal
from app.schemas.task_catalog import TaskId


HypothesisStatus = Literal["pending", "accepted", "revised", "rejected"]
HypothesisDecision = Literal["accept", "revise", "uncertain", "reject"]


class AbilityHypothesis(BaseModel):
    """An ability the student has not confirmed yet, kept apart from profile cards."""

    id: str
    proposal: CardProposal
    origin: Literal["experience", "task"] = "experience"
    status: HypothesisStatus = "pending"
    last_decision: HypothesisDecision | None = None
    # The task currently testing this ability. Cleared once the student decides.
    task_id: TaskId | None = None
    session_id: str | None = None
    awaiting_decision: bool = False
    tested_task_ids: list[TaskId] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class HypothesisEvent(BaseModel):
    id: int
    hypothesis_id: str
    event: str
    before: dict[str, Any] | None = None
    after: dict[str, Any]
    task_id: str | None = None
    session_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class SaveHypothesesRequest(BaseModel):
    cards: list[CardProposal] = Field(min_length=1, max_length=20)
    origin: Literal["experience", "task"] = "experience"
    session_id: str | None = Field(default=None, max_length=120)


class HypothesisTaskResponse(BaseModel):
    hypothesis: AbilityHypothesis
    task_id: TaskId
    task_title: str
    reason: str


class HypothesisDecisionRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=120)
    decision: HypothesisDecision
    title: str | None = Field(default=None, min_length=1, max_length=80)
    description: str | None = Field(default=None, min_length=1, max_length=240)
