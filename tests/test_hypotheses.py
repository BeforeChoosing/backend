"""Keep an unsure ability, test it with one task, let the student decide."""

import pytest

from app.api import career as career_api
from app.api import trial as trial_api
from app.schemas.profile import CardProposal
from app.services.hypothesis_store import HypothesisStore
from app.services.task_selector import select_task_for_hypothesis
from app.tasks.catalog import TASK_CATALOG, get_task_definition
from tests.test_trial_api import FakeReflectionAgent, FakeTrialAgent

API = "/api/v1"


def card(card_id="c1", title="需求排序能力", category="产品策略"):
    return CardProposal(
        id=card_id, title=title, category=category, description="把需求按影响排序。",
        detail="来自一次课程项目。", evidence_quote="我先做了最影响交易的三个需求。",
        next_verification="再看一次排序依据。", match_reason="来自经历。", workplace_application="排期。",
    ).model_dump(mode="json")


@pytest.fixture
def client(authenticated_client, monkeypatch):
    monkeypatch.setattr(trial_api, "_trial_agent", FakeTrialAgent)
    monkeypatch.setattr(trial_api, "_reflection_agent", FakeReflectionAgent)
    return authenticated_client


def ok(response):
    assert response.status_code == 200, response.text
    return response.json()


def save(client, *cards):
    return ok(client.post(f"{API}/profile/hypotheses", json={"cards": list(cards) or [card()]}))


def start(client, hyp_id):
    chosen = ok(client.post(f"{API}/profile/hypotheses/{hyp_id}/task"))
    session = ok(client.post(f"{API}/trial/workbench/sessions",
                             json={"task_id": chosen["task_id"], "hypothesis_id": hyp_id}))
    return chosen, session


def finish(client, session):
    task, answer, sid = get_task_definition(session["task_id"]), session["answer"], session["id"]
    pending = answer["pending_abilities"][0]["id"]
    answer["card_play_rounds"] = [
        {"challenge_id": c.id, "selected_card_ids": [pending]} for c in task.ability_challenges
    ]
    answer["card_play_completed"] = True
    answer["step_answers"] = {step.id: f"我的作答 {step.id}" for step in task.steps}
    ok(client.put(f"{API}/trial/workbench/sessions/{sid}/answer", json={"answer": answer}))
    ok(client.post(f"{API}/trial/workbench/sessions/{sid}/event"))
    return ok(client.post(f"{API}/trial/workbench/sessions/{sid}/submit"))


def decide(client, hyp_id, session, **body):
    return client.post(f"{API}/profile/hypotheses/{hyp_id}/decision",
                       json={"session_id": session["id"], **body})


def cards(client):
    return ok(client.get(f"{API}/profile/cards"))["cards"]


def test_unsure_ability_is_kept_but_is_not_a_confirmed_card(client):
    saved = save(client)
    assert saved[0]["status"] == "pending"
    assert cards(client) == []
    assert len(save(client)) == 1  # saving again does not duplicate
    assert [e["event"] for e in ok(client.get(f"{API}/profile/hypotheses/log"))] == ["saved_as_unsure"]


@pytest.mark.parametrize("decision,status,title,count", [
    ("accept", "accepted", "需求排序能力", 1),
    ("revise", "revised", "按影响排需求", 1),
    ("uncertain", "pending", None, 0),
    ("reject", "rejected", None, 0),
])
def test_decision_after_task(client, decision, status, title, count):
    hyp = save(client)[0]
    _, session = start(client, hyp["id"])
    assert [a["title"] for a in session["answer"]["pending_abilities"]] == ["需求排序能力"]
    assert decide(client, hyp["id"], session, decision="accept").status_code == 409  # not submitted
    finish(client, session)
    waiting = ok(client.get(f"{API}/profile/hypotheses"))[0]
    assert waiting["awaiting_decision"] and cards(client) == []

    body = {"decision": decision, **({"title": title} if decision == "revise" else {})}
    result = ok(decide(client, hyp["id"], session, **body))
    assert (result["status"], result["last_decision"], result["awaiting_decision"]) == (status, decision, False)
    saved = cards(client)
    assert len(saved) == count
    if saved:
        assert saved[0]["title"] == title
        assert saved[0]["evidence_history"][-1]["evidence_quote"].startswith("我的作答")
    assert decide(client, hyp["id"], session, decision=decision).status_code == 409  # only once

    log = ok(client.get(f"{API}/profile/hypotheses/log"))
    assert [e["event"] for e in log] == [
        "saved_as_unsure", "task_chosen", "task_started", "task_submitted", f"decided_{decision}"]
    assert log[-1]["before"]["status"] == "pending" and log[-1]["after"]["status"] == status
    assert log[-1]["session_id"] == session["id"]


def test_revision_requires_a_change(client):
    hyp = save(client)[0]
    _, session = start(client, hyp["id"])
    finish(client, session)
    assert decide(client, hyp["id"], session, decision="revise", title="需求排序能力").status_code == 422


def test_open_test_is_resumed_and_still_unsure_gets_another_task(client):
    hyp = save(client)[0]
    first, session = start(client, hyp["id"])
    again, same = start(client, hyp["id"])
    assert (again["task_id"], same["id"]) == (first["task_id"], session["id"])
    finish(client, session)
    ok(decide(client, hyp["id"], session, decision="uncertain"))
    second, other = start(client, hyp["id"])
    assert second["task_id"] != first["task_id"] and other["id"] != session["id"]


def test_client_cannot_relabel_session_hypothesis(client):
    first, second = save(client, card(), card("c2", "访谈能力", "洞察分析"))
    _, session = start(client, first["id"])
    session["answer"]["hypothesis_id"] = second["id"]
    stored = ok(client.put(f"{API}/trial/workbench/sessions/{session['id']}/answer",
                           json={"answer": session["answer"]}))
    assert stored["answer"]["hypothesis_id"] == first["id"]


def test_confirming_the_card_later_closes_the_open_question(client):
    save(client)
    ok(client.post(f"{API}/profile/cards/confirm", json={"cards": [card()]}))
    assert ok(client.get(f"{API}/profile/hypotheses"))[0]["status"] == "accepted"


def test_other_accounts_cannot_see_or_decide(client):
    hyp = save(client)[0]
    other = client.post(f"{API}/auth/register", json={"email": "b@example.com", "password": "test-password-123"})
    client.headers["Authorization"] = "Bearer " + other.json()["access_token"]
    assert ok(client.get(f"{API}/profile/hypotheses")) == []
    assert client.post(f"{API}/profile/hypotheses/{hyp['id']}/task").status_code == 404


def test_memory_reset_clears_unsure_abilities_and_log(client):
    save(client)
    ok(client.request("DELETE", f"{API}/profile/memory", json={"confirmation": "CLEAR_ALL_MEMORY"}))
    assert ok(client.get(f"{API}/profile/hypotheses")) == []
    assert ok(client.get(f"{API}/profile/hypotheses/log")) == []


def test_selection_prefers_matching_and_new_tasks():
    proposal = CardProposal.model_validate(card("c3", "用户访谈能力", "洞察分析"))
    first, reason = select_task_for_hypothesis(proposal, [])
    assert TASK_CATALOG[first].primary_skill == "用户洞察" and "用户访谈能力" in reason
    assert select_task_for_hypothesis(proposal, [first])[0] != first
    assert select_task_for_hypothesis(proposal, list(TASK_CATALOG))[0] == first


def test_career_context_separates_unsure_from_decided(tmp_path):
    store = HypothesisStore(tmp_path / "p.db")
    store.save_unsure([CardProposal.model_validate(card()), CardProposal.model_validate(card("c2", "访谈能力"))])
    hyp = store.list_all()[0]
    store.update(hyp.id, "decided_reject", {"status": "rejected", "last_decision": "reject"})
    states = career_api._ability_states(store.list_all())
    assert [i["title"] for i in states["decided"]] == [hyp.proposal.title]
    assert len(states["unsure"]) == 1 and career_api._ability_states([]) == {}


def test_completed_task_is_not_recommended_again_first():
    from tests.test_task_selector import _card
    from app.services.task_selector import recommend_trial_task

    insight = _card("i", title="用户访谈", category="洞察分析", description="洞察创作流程", next_verification="介入")
    first = recommend_trial_task([insight], []).selected_task.id
    assert recommend_trial_task([insight], [first]).selected_task.id != first
    assert recommend_trial_task([insight], list(TASK_CATALOG)).selected_task.id == first
