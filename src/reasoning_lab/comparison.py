"""Replay identical, independently scored detour choices without running a simulator."""

import math
import random
from collections.abc import Callable
from contextlib import AbstractContextManager
from copy import deepcopy
from itertools import batched
from statistics import fmean
from time import perf_counter_ns
from typing import Protocol
from uuid import uuid4

from .agent import DecisionAgent, Record

BUDGETS = (2, 3, 4, 5, 6, 8, 10, 12)
DETOURS = tuple(range(1, 9))


class Selector(Protocol):
    """A single bounded episode of the model adapter."""

    def __call__(self, evidence: Record, options: tuple[str, ...]) -> str: ...
    def snapshot(self) -> Record: ...


def cases(seed: int) -> list[Record]:
    """Roll out the unmodified lookahead agent. Keep only genuine two-way decisions."""
    rng = random.Random(seed)
    samples: list[Record] = []
    for budget in BUDGETS:
        for detour in DETOURS:
            agent = DecisionAgent(budget=budget, detour_ticks=detour)
            goal = (round(rng.uniform(1, 8), 3), 0.0)
            for tick in range(budget):
                start = perf_counter_ns()
                event = agent.step(
                    tick=tick,
                    goal=goal,
                    position=(0.0, 0.0),
                    localized=True,
                    route="detour",
                    hazard=1,
                    scan_count=361,
                    previous_limit=None,
                )
                elapsed = perf_counter_ns() - start
                if len(event["options"]) != 2:
                    break
                samples.append(
                    dict(
                        budget=budget,
                        detour_ticks=detour,
                        evidence=event["evidence"],
                        lookahead=event["action"],
                        lookahead_ns=elapsed,
                    )
                )
                if event["action"] == "replan":
                    break
    rng.shuffle(samples)
    return samples


def _timing(values: list[int]) -> Record:
    ordered = sorted(values)
    return dict(
        **{f"p{p}_ms": ordered[math.ceil(len(values) * p / 100) - 1] / 1e6 for p in (50, 95, 99)},
        over_30hz=sum(ns * 30 > 10**9 for ns in values),
        serial_hz=1e9 / fmean(values),
    )


def metrics(rows: list[Record]) -> Record:
    """Use lookahead as a reference policy, never as a physical outcome label."""
    valid = [r for r in rows if r["choice"] in ("hold", "replan")]
    scored = [r for r in valid if r.get("probabilities") is not None]

    def matches(row: Record) -> bool:
        return row["choice"] == row["lookahead"]

    by_action = {}
    for action in ("hold", "replan"):
        group = [r for r in rows if r["lookahead"] == action]
        by_action[action] = dict(total=len(group), matches=sum(map(matches, group)))
    return dict(
        decisions=len(rows),
        failures=len(rows) - len(valid),
        matches=sum(map(matches, rows)),
        by_action=by_action,
        model=_timing([r["model_ns"] for r in rows]),
        lookahead=_timing([r["lookahead_ns"] for r in rows]),
        probability_count=len(scored),
        brier_vs_lookahead=fmean(
            (r["probabilities"]["hold"] - int(r["lookahead"] == "hold")) ** 2 for r in scored
        )
        if scored
        else None,
        mean_excess_expected_ticks=fmean(
            r["evidence"]["costs"][r["choice"]] - r["evidence"]["costs"][r["lookahead"]]
            for r in valid
        )
        if valid
        else None,
    )


def _measure(policy: Selector, row: Record) -> Record:
    evidence = deepcopy(row["evidence"])
    start = perf_counter_ns()
    try:
        choice = policy(evidence, ("hold", "replan"))
    except RuntimeError:
        choice = None
    elapsed = perf_counter_ns() - start
    if type(choice) is not str or choice not in ("hold", "replan"):
        choice = None
    result = policy.snapshot() if choice else {}
    return dict(
        **row,
        choice=choice,
        model_ns=elapsed,
        probabilities=result.get("probabilities"),
        confidence=result.get("confidence"),
    )


def compare(factory: Callable[[], AbstractContextManager[Selector]], *, seed: int = 41) -> Record:
    """Time the entire reference step and the additional model call separately."""
    samples = cases(seed)
    with factory() as warmup:
        warm = _measure(warmup, samples[0])
        if warm["choice"] is None:
            raise RuntimeError("Decision warmup failed. Check the selected model and server.")
        model = warmup.snapshot()
    rows = []
    for batch in batched(samples, 4):
        with factory() as policy:
            for sample in batch:
                row = _measure(policy, sample)
                rows.append(row)
                if row["choice"] is None:
                    # A failed session is disabled. Never score its local fallback as inference.
                    break
        if rows[-1]["choice"] is None:
            break
    return dict(
        schema="robolab.decision-comparison.v1",
        experiment_id=uuid4().hex,
        seed=seed,
        provider=model["provider"],
        name=model["name"],
        warmup_ns=warm["model_ns"],
        planned=len(samples),
        complete=len(rows) == len(samples) and rows[-1]["choice"] is not None,
        metrics=metrics(rows),
        rows=rows,
    )
