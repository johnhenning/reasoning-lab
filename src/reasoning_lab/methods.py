"""Compare task recovery policies on a seeded sequence of simulated blockages."""

from functools import partial
from random import Random
from typing import Any

from robolab_methods import Method, serve

from .behavior import NAVIGATION, Facts, NavigationTask, Result


def _trial(policy: str, seed: int, config: dict[str, Any]) -> dict[str, Any]:
    if config.keys() - {"patience", "detour_ticks", "budget"}:
        raise ValueError("Expected patience, detour_ticks and budget only")
    patience = config.get("patience", 2)
    detour = config.get("detour_ticks", 5)
    budget = config.get("budget", 12)
    if any(type(n) is not int or not 1 <= n <= 60 for n in (patience, detour, budget)):
        raise ValueError("Expected integer tick counts in [1, 60]")

    rng = Random(seed)
    durations = [rng.choice((0, 0, 1, 2, 4, 8, 12)) for _ in range(24)]
    waited = 0

    def decide(facts: Facts) -> Result:
        result = NAVIGATION(facts)
        if result.action == "replan" and (
            policy == "wait" or (policy == "patient" and waited < patience)
        ):
            return Result("running", "wait")
        return result

    task = NavigationTask(
        [str(i) for i in range(len(durations))], tree=decide, max_recovery_ticks=budget
    )
    tick = completed = 0
    actions: list[str] = []
    for duration in durations:
        waited = 0
        arrived = False
        while True:
            transition = task.tick(
                tick * 100_000_000,
                localized=True,
                blocked=waited < duration,
                reached=task.target if arrived else None,
            )
            action = transition.action
            actions.append(action)
            tick += 1
            if action == "abort":
                break
            if action in {"advance", "complete"}:
                completed += 1
                break
            if action == "wait":
                waited += 1
            else:
                # Travel takes one tick. A successful alternate route adds a fixed delay.
                if action == "replan":
                    tick += detour
                arrived = True
        if task.target is None:
            break

    return {
        "metrics": {
            "completed_goals": completed,
            "success": int(completed == len(durations)),
            "elapsed_ticks": tick,
            "wait_ticks": actions.count("wait"),
            "detours": actions.count("replan"),
        },
        "blockage_ticks": durations,
        "actions": actions,
    }


def methods() -> list[Method]:
    return [
        Method("reactive", "Take an alternate route immediately", partial(_trial, "reactive")),
        Method(
            "wait", "Wait for clearance until the recovery budget expires", partial(_trial, "wait")
        ),
        Method("patient", "Wait briefly before taking a detour", partial(_trial, "patient")),
    ]


def main() -> None:
    serve("reasoning-lab", methods())
