"""Blinded, paired one-decision recovery episodes for simulated navigation.

Run with uv run --locked examples/challenge.py. Each episode starts after a
known number of prior holds. Costs and deadlines are relative to this instant.
Hold commits until clearance or wait exhaustion, then detours if still blocked.
A shift halfway through broadens both duration support and measurement noise.
The posterior knows the data-generating law. Hindsight sees the outcome only
when scoring. These static decisions cannot establish closed-loop performance.
"""

import json
from copy import deepcopy
from math import exp
from random import Random
from statistics import mean
from typing import Any

from reasoning_lab.agent import DecisionAgent, Policy, Record

OPTIONS = ("hold", "replan")


def _sample(rng: Random, shift: bool, exhausted: bool) -> tuple[Record, int]:
    prior = [1, 2, 4, 8, 12] if not shift else [1, 3, 6, 10, 16]
    sigma = 3.0 if shift else 1.5
    remaining = rng.choice(prior)
    return dict(
        waited_ticks=rng.randint(0, 3),
        wait_remaining=0 if exhausted else rng.randint(2, 9),
        detour_ticks=rng.randint(2, 11),
        deadline_remaining=rng.randint(2, 12),
        missed_penalty=rng.randint(2, 20),
        prior_remaining=prior,
        observed_remaining=rng.gauss(remaining, sigma),
        sensor_sigma=sigma,
    ), remaining


def _score(e: Record, action: str, remaining: int) -> tuple[int, bool]:
    elapsed = e["detour_ticks"]
    if action == "hold":
        wait = e["wait_remaining"]
        elapsed = remaining if remaining <= wait else wait + elapsed
    missed = elapsed > e["deadline_remaining"]
    return elapsed + (e["missed_penalty"] if missed else 0), missed


def posterior(e: Record, options: tuple[str, ...]) -> str:
    """Minimize expected penalized delay under the uniform discrete prior."""
    prior = e["prior_remaining"]
    weights = [exp(-0.5 * ((r - e["observed_remaining"]) / e["sensor_sigma"]) ** 2) for r in prior]

    def risk(action: str) -> float:
        return sum(w * _score(e, action, r)[0] for w, r in zip(weights, prior, strict=True))

    # Normalization cancels. Break exact ties in favor of a detour.
    return min(reversed(options), key=risk)


def _lookahead(e: Record) -> str:
    """Replay the prefix, then use DecisionAgent's original tick-cost preference."""
    waited = e["waited_ticks"]

    def replay(obs: Record, options: tuple[str, ...]) -> str:
        if obs["tick"] < waited:
            return "hold"
        costs = obs["costs"]
        return min(costs, key=costs.__getitem__)

    agent = DecisionAgent(
        policy=replay,
        detour_ticks=e["detour_ticks"],
        budget=waited + e["wait_remaining"] + 1,
    )
    for tick in range(waited + 1):
        event = agent.step(
            tick=tick,
            goal=(1, 0),
            position=(0, 0),
            localized=True,
            route="detour",
            hazard=1,
            scan_count=12,
            previous_limit=None,
        )
        if event["reason"] != "Policy selection":
            raise RuntimeError("Unexpected lookahead fallback")
        if tick == waited:
            return event["action"]
    raise ValueError("Negative wait age")


def evaluate(policy: Policy | None = None, *, seed: int = 41, count: int = 64) -> Record:
    """Call policy(evidence, ('hold', 'replan')) only where both choices are legal."""
    if type(count) is not int or not 1 <= count <= 4096 or type(seed) is not int:
        raise ValueError("Expected integer seed and count in [1, 4096]")
    rng = Random(seed)
    rows: list[dict[str, Any]] = []
    for index in range(count):
        shift = index * 2 >= count
        e, remaining = _sample(rng, shift, index % 8 == 7)
        active = bool(e["wait_remaining"])
        actions = dict(
            hold="hold" if active else "replan",
            replan="replan",
            lookahead=_lookahead(e) if active else "replan",
            posterior=posterior(e, OPTIONS) if active else "replan",
        )
        if policy is not None:
            choice = policy(deepcopy(e), OPTIONS) if active else "replan"
            if type(choice) is not str or choice not in OPTIONS:
                raise ValueError("Expected hold or replan")
            actions["policy"] = choice
        scores = {name: _score(e, action, remaining) for name, action in actions.items()}
        costs = {name: score[0] for name, score in scores.items()}
        rows.append(
            dict(
                evidence=e,
                shift=shift,
                realized_remaining=remaining,
                best_cost=min(costs["hold"], costs["replan"]),
                actions=actions,
                costs=costs,
                misses={name: score[1] for name, score in scores.items()},
            )
        )

    summaries = {}
    for name in rows[0]["actions"]:
        summaries[name] = dict(
            mean_cost=mean(row["costs"][name] for row in rows),
            mean_regret=mean(row["costs"][name] - row["best_cost"] for row in rows),
            deadline_misses=sum(row["misses"][name] for row in rows),
            holds=sum(row["actions"][name] == "hold" for row in rows),
        )
    return dict(seed=seed, count=count, summaries=summaries, rows=rows)


if __name__ == "__main__":
    print(json.dumps(evaluate(), allow_nan=False))
