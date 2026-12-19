"""Abilities the student is unsure about: keep, test with one task, then decide."""

import logging

from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.schemas.hypothesis import (
    AbilityHypothesis,
    HypothesisDecisionRequest,
    HypothesisEvent,
    HypothesisTaskResponse,
    SaveHypothesesRequest,
)
from app.schemas.profile import AbilityEvidenceEntry
from app.schemas.task_catalog import DynamicTrialSession
from app.services.audit_log import record_business_event
from app.services.dynamic_trial_store import DynamicTrialStore
from app.services.hypothesis_store import HypothesisStore
from app.services.profile_store import ProfileStore
from app.services.task_selector import select_task_for_hypothesis
from app.services.user_data import user_data_path
from app.tasks.catalog import get_task_definition

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/profile/hypotheses", tags=["profile"])
NOT_FOUND = "没有找到这个还不确定的能力。"


def _db_path():
    return user_data_path(get_settings().profile_db_path)


def _store() -> HypothesisStore:
    return HypothesisStore(_db_path())


def _audit(action: str, metadata: dict[str, object]) -> None:
    try:
        record_business_event(
            get_settings().profile_db_path,
            event_type="ability_hypothesis",
            action=action,
            metadata=metadata,
        )
    except Exception:  # noqa: BLE001 - audit must not block the student
        logger.exception("failed to record hypothesis event action=%s", action)


def _pending(hypothesis_id: str) -> AbilityHypothesis:
    try:
        hypothesis = _store().get(hypothesis_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=NOT_FOUND) from exc
    if hypothesis.status != "pending":
        raise HTTPException(status_code=409, detail="这个能力已经有结果了。")
    return hypothesis


@router.get("", response_model=list[AbilityHypothesis])
def list_hypotheses() -> list[AbilityHypothesis]:
    return _store().list_all()


@router.get("/log", response_model=list[HypothesisEvent])
def export_hypothesis_log() -> list[HypothesisEvent]:
    return _store().events()


@router.post("", response_model=list[AbilityHypothesis])
def save_hypotheses(request: SaveHypothesesRequest) -> list[AbilityHypothesis]:
    _store().save_unsure(request.cards, origin=request.origin, session_id=request.session_id)
    _audit("hypothesis.save", {"count": len(request.cards), "origin": request.origin})
    return _store().list_all()


@router.post("/{hypothesis_id}/task", response_model=HypothesisTaskResponse)
def choose_task(hypothesis_id: str) -> HypothesisTaskResponse:
    hypothesis = _pending(hypothesis_id)
    completed = ProfileStore(_db_path()).get_completed_task_ids()
    task_id, reason = select_task_for_hypothesis(hypothesis.proposal, completed)
    if hypothesis.session_id and hypothesis.task_id:
        # A test is already open, so carry on with it.
        task_id, reason = hypothesis.task_id, "这个任务你已经开始了，接着做就行。"
    else:
        hypothesis = _store().update(
            hypothesis_id,
            "task_chosen",
            {"task_id": task_id},
            task_id=task_id,
            details={"reason": reason, "completed_task_ids": completed},
        )
        _audit("hypothesis.task", {"hypothesis_id": hypothesis_id, "task_id": task_id})
    return HypothesisTaskResponse(
        hypothesis=hypothesis,
        task_id=task_id,  # type: ignore[arg-type]
        task_title=get_task_definition(task_id).title,
        reason=reason,
    )


def _submitted_session(session_id: str, hypothesis: AbilityHypothesis) -> DynamicTrialSession:
    try:
        session = DynamicTrialStore(_db_path()).get_session(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="没有找到这次任务。") from exc
    if session.answer.hypothesis_id != hypothesis.id or hypothesis.session_id != session_id:
        raise HTTPException(status_code=409, detail="这次任务的决定已经保存过，或任务已经更换。")
    if session.status != "submitted":
        raise HTTPException(status_code=409, detail="请先做完这个任务，再做决定。")
    return session


@router.post("/{hypothesis_id}/decision", response_model=AbilityHypothesis)
def decide(hypothesis_id: str, request: HypothesisDecisionRequest) -> AbilityHypothesis:
    hypothesis = _pending(hypothesis_id)
    session = _submitted_session(request.session_id, hypothesis)
    proposal = hypothesis.proposal
    if request.decision == "revise":
        changed = {
            key: value.strip()
            for key, value in {"title": request.title, "description": request.description}.items()
            if value and value.strip() and value.strip() != getattr(proposal, key)
        }
        if not changed:
            raise HTTPException(status_code=422, detail="请先改一下名称或说明。")
        proposal = proposal.model_copy(update=changed)

    if request.decision in {"accept", "revise"}:
        task = get_task_definition(session.task_id)
        # Quote the student's own work, never the model's assessment of it.
        own_words = next(
            session.answer.step_answers[step.id].strip()[:500]
            for step in task.steps
            if session.answer.step_answers.get(step.id, "").strip()
        )
        proposal = proposal.model_copy(
            update={
                "resolution": "new",
                "merge_target_card_id": None,
                "evidence_history": [
                    *proposal.evidence_history,
                    AbilityEvidenceEntry(
                        experience_id=f"trial:{session.id}",
                        evidence_quote=own_words,
                        source_refs=[f"task:{session.task_id}", f"session:{session.id}"],
                    ),
                ][-30:],
            }
        )
        # Upserts by card id, so a retry after a failure below is safe.
        ProfileStore(_db_path()).confirm_cards([proposal], trace_id=session.id[:100])

    status = {
        "accept": "accepted", "revise": "revised", "uncertain": "pending", "reject": "rejected",
    }[request.decision]
    try:
        updated = _store().update(
            hypothesis_id,
            f"decided_{request.decision}",
            {
                "proposal": proposal,
                "status": status,
                "last_decision": request.decision,
                "task_id": None,
                "session_id": None,
                "awaiting_decision": False,
            },
            task_id=session.task_id,
            session_id=session.id,
            expected_session_id=session.id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    _audit(
        "hypothesis.decide",
        {
            "hypothesis_id": hypothesis_id,
            "decision": request.decision,
            "task_id": session.task_id,
            "session_id": session.id,
        },
    )
    return updated
