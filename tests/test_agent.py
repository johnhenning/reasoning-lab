import json

import pytest

from reasoning_lab.agent import DecisionAgent, Record
from reasoning_lab.methods import methods


def step(agent: DecisionAgent, tick: int, **kwargs: object) -> Record:
    options: Record = dict(
        tick=tick,
        goal=(8.0, 0.0),
        position=(1.0, 0.0),
        localized=True,
        route="detour",
        hazard=3,
        scan_count=220,
        previous_limit=None,
    )
    options.update(kwargs)
    event = agent.step(**options)
    assert json.loads(json.dumps(event, allow_nan=False)) == event
    assert event["action"] in event["options"]
    return event


def test_lookahead_feedback_and_commitment() -> None:
    agent = DecisionAgent()
    first = step(agent, 0)
    assert first["evidence"]["costs"] == pytest.approx({"replan": 5, "hold": 4.8})
    assert first["policy"] == "lookahead"
    assert first["action"] == step(agent, 1)["action"] == "hold"
    assert step(agent, 2)["action"] == "replan"
    moving = step(agent, 3, position=(1.2, 0.0))
    assert moving["feedback"]["progress_m"] == pytest.approx(0.2)
    assert moving["options"] == ["replan"]
    limited = step(agent, 4, previous_limit="brake")
    assert limited["action"] == "hold"
    assert limited["feedback"]["previous_action"] == "replan"
    assert limited["feedback"]["previous_limit"] == "brake"
    assert step(agent, 5, hazard=4)["evidence"]["waited_ticks"] == 0
    new = step(agent, 6, goal=(10.0, 0))
    assert new["feedback"]["progress_m"] is None
    assert new["evidence"]["waited_ticks"] == 0


def test_local_decisions_precede_policy() -> None:
    agent = DecisionAgent(policy=lambda *_: pytest.fail("policy called"))
    assert step(agent, 0, route="yield")["action"] == "hold"
    assert step(agent, 1, route="arrived", localized=False)["action"] == "relocalize"
    assert step(agent, 2, scan_count=0)["action"] == "hold"
    assert step(agent, 3, route="continue")["action"] == "follow"
    assert step(agent, 4, route="clear_lane")["action"] == "follow"
    assert step(agent, 5, route="arrived")["action"] == "complete"


def test_constrained_provider_and_immutable_evidence() -> None:
    def choose(evidence: Record, options: tuple[str, ...]) -> str:
        evidence["goal"][0] = -100
        evidence["costs"]["follow"] = 0
        evidence["tools"] = []
        return "follow" if evidence["tick"] == 0 else options[1]

    agent = DecisionAgent(policy=choose, policy_name="test")
    first = step(agent, 0)
    assert first["policy"] == "test"
    assert first["action"] == "hold"
    assert first["reason"] == "Invalid policy choice"
    assert first["evidence"]["goal"] == [8, 0]
    assert "follow" not in first["tools"][-1]["costs"]
    assert step(agent, 1)["action"] == "replan"


def test_bound_and_failure() -> None:
    def unavailable(evidence: Record, options: tuple[str, ...]) -> str:
        raise TimeoutError("irrelevant private diagnostics")

    agent = DecisionAgent(policy=unavailable, budget=2)
    before = step(agent, 0)
    assert before["reason"] == "Policy failed" and before["action"] == "hold"
    assert "diagnostics" not in json.dumps(before)
    assert step(agent, 1)["options"] == ["replan"]
    with pytest.raises(ValueError):
        step(agent, 1)
    for opts in (
        {"goal": (float("inf"), 0)},
        {"route": "unknown"},
        {"scan_count": -1},
        {"localized": 1},
    ):
        with pytest.raises(ValueError):
            step(agent, 2, **opts)


def test_response_to_tick_cost_and_budget() -> None:
    agent = next(m for m in methods() if m.name == "agent")
    cheap = agent.run(41, {"detour_ticks": 1})
    costly = agent.run(41, {"detour_ticks": 20, "budget": 13})
    short = agent.run(41, {"budget": 1})
    assert cheap["blockage_ticks"] == costly["blockage_ticks"] == short["blockage_ticks"]
    assert cheap["metrics"]["wait_ticks"] == short["metrics"]["wait_ticks"] == 0
    assert costly["metrics"]["detours"] == 0
    assert costly["metrics"]["wait_ticks"] == sum(costly["blockage_ticks"])
    for trial in (cheap, costly, short):
        assert trial["metrics"]["success"] == 1
        assert len(trial["trace"]) == len(trial["actions"])


def test_exhausted_policy_falls_back_to_local_search() -> None:
    from reasoning_lab.agent import PolicyBudgetExhausted

    def spent(evidence: Record, options: tuple[str, ...]) -> str:
        raise PolicyBudgetExhausted()

    agent = DecisionAgent(policy=spent)
    assert [step(agent, i)["action"] for i in range(3)] == ["hold", "hold", "replan"]
    assert "lookahead" in step(DecisionAgent(policy=spent), 0)["reason"]
