from itertools import product

import pytest

from reasoning_lab import _native, decide
from reasoning_lab.agent import DecisionAgent, Record, _costs


def test_baseline_equivalence() -> None:
    for localized, blocked in product((True, False), (True, False, None)):
        expected = decide(localized=localized, blocked=blocked, backend="python")
        assert decide(localized=localized, blocked=blocked) == expected
        assert decide(localized=localized, blocked=blocked, backend="cpp") == expected


def test_every_lookahead_state_including_ties_and_exhaustion() -> None:
    for horizon in range(13):
        for waited in range(horizon + 1):
            for detour in range(1, 61):
                expected = _costs(waited, horizon, detour)
                actual = _native.costs(waited, horizon, detour)
                assert list(actual.items()) == list(expected.items())


def test_trace_equivalence_with_and_without_policy() -> None:
    def policy(obs: Record, options: tuple[str, ...]) -> str:
        return options[0]

    for injected in (policy, None):
        for budget in (1, 4, 13, 60):
            agents = [
                DecisionAgent(policy=injected, budget=budget, backend=backend)
                for backend in ("cpp", "python")
            ]
            for tick in range(32):
                cpp, python = [
                    agent.step(
                        tick=tick,
                        goal=(2, 0),
                        position=(0, 0),
                        localized=tick != 16,
                        route="detour",
                        hazard=tick // 16,
                        scan_count=0 if tick == 17 else 32,
                        previous_limit="brake" if tick == 14 else None,
                    )
                    for agent in agents
                ]
                assert cpp == python


def test_invalid_backend_and_cost_inputs() -> None:
    with pytest.raises(ValueError):
        decide(localized=False, blocked=None, backend="unknown")
    with pytest.raises(ValueError):
        DecisionAgent(backend="unknown")
    for args in ((-1, 2, 3), (0, -1, 1), (0, 13, 1), (0, 12, 0), (0, 12, 61)):
        with pytest.raises(ValueError):
            _native.costs(*args)
