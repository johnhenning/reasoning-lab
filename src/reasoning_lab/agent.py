"""Bounded task-level decisions over estimates, with one JSON trace per observation."""

from collections.abc import Callable
from copy import deepcopy
from math import dist, isfinite
from typing import Any

type Record = dict[str, Any]
type Policy = Callable[[Record, tuple[str, ...]], str]

# Conditional prior for a blockage observed now. Never the sampled episode duration.
_DURATIONS = (1, 2, 4, 8, 12)
_ROUTES = ("continue", "arrived", "yield", "clear_lane", "detour")


def _costs(waited: int, horizon: int, detour: int) -> dict[str, float]:
    """Back up the wait/clear and wait/still-blocked branches in expected ticks."""
    best = float(detour)
    costs = {"replan": best}
    for age in reversed(range(waited, horizon)):
        possible = sum(d > age for d in _DURATIONS)
        persists = sum(d > age + 1 for d in _DURATIONS)
        costs["hold"] = 1 + best * persists / possible
        best = min(costs.values())
    return costs


def _point(xy: tuple[float, float]) -> tuple[float, float]:
    if len(xy) != 2 or not all(
        isinstance(x, (int, float)) and type(x) is not bool and isfinite(x) for x in xy
    ):
        raise ValueError("Expected two finite coordinates")
    return float(xy[0]), float(xy[1])


def _sensor_health(localized: bool, scan_count: int) -> tuple[str, str] | None:
    if not localized:
        return "relocalize", "Pose unavailable"
    if not scan_count:
        return "hold", "No scan returns"
    return None


def _inspect_route(route: str, committed: bool) -> tuple[str, str] | None:
    if route == "yield":
        return "hold", "Local planner yield"
    if route == "arrived":
        return "complete", "Local planner confirmed arrival"
    if route == "detour":
        return ("replan", "Continue accepted detour") if committed else None
    return "follow", "Follow local waypoint"


class PolicyBudgetExhausted(RuntimeError):
    """A bounded policy ran out of calls. Resume local lookahead."""


class DecisionAgent:
    """Use one instance per episode. The caller stores each step result with its frame."""

    def __init__(
        self,
        *,
        policy: Policy | None = None,
        backend: str = "cpp",
        policy_name: str = "local-model",
        detour_ticks: int = 5,
        budget: int = 12,
    ) -> None:
        if any(type(n) is not int or not 1 <= n <= 60 for n in (detour_ticks, budget)):
            raise ValueError("Expected tick counts in [1, 60]")
        if policy is not None and (
            not callable(policy) or not isinstance(policy_name, str) or not policy_name.strip()
        ):
            raise ValueError("Expected a named policy")
        if backend == "cpp":
            from ._native import costs

            self._costs = costs
        elif backend == "python":
            self._costs = _costs
        else:
            raise ValueError("Expected cpp or python backend")
        self._policy = policy
        self._name = policy_name if policy is not None else "lookahead"
        self._detour = detour_ticks
        # Reserve one recovery request for the detour.
        self._horizon = min(budget - 1, max(_DURATIONS))
        self._tick = -1
        self._goal: tuple[float, float] | None = None
        self._distance = 0.0
        self._action: str | None = None
        self._waited = 0
        self._hazard: int | None = None

    def step(
        self,
        *,
        tick: int,
        goal: tuple[float, float],
        position: tuple[float, float],
        localized: bool,
        route: str,
        hazard: int | None,
        scan_count: int,
        previous_limit: str | None,
    ) -> Record:
        if type(tick) is not int or tick <= self._tick:
            raise ValueError("Expected increasing nonnegative ticks")
        if type(scan_count) is not int or scan_count < 0 or type(localized) is not bool:
            raise ValueError("Invalid sensor state")
        if route not in _ROUTES or (hazard is not None and type(hazard) is not int):
            raise ValueError("Unknown route or hazard")
        if previous_limit is not None and not isinstance(previous_limit, str):
            raise ValueError("Invalid limit feedback")
        goal, position = _point(goal), _point(position)
        distance = dist(position, goal)
        if not isfinite(distance):
            raise ValueError("Invalid distance")
        same_goal = self._goal == goal
        same_leg = same_goal and self._hazard == hazard
        waited = self._waited if same_leg else 0
        feedback = dict(
            previous_action=self._action,
            previous_limit=previous_limit,
            progress_m=self._distance - distance if same_goal else None,
        )
        health = _sensor_health(localized, scan_count)
        committed = same_leg and self._action == "replan" and previous_limit is None
        plan = _inspect_route(route, committed)
        tools: list[Record] = [
            dict(name="measure_progress", distance_m=distance, **feedback),
            dict(
                name="sensor_health",
                localized=localized,
                scan_count=scan_count,
                veto=health[0] if health else None,
            ),
            dict(
                name="inspect_route",
                route=route,
                hazard=hazard,
                request=plan[0] if plan else "evaluate",
            ),
        ]
        evidence: Record = dict(
            tick=tick,
            goal=list(goal),
            position=list(position),
            localized=localized,
            route=route,
            hazard=hazard,
            scan_count=scan_count,
            distance_m=distance,
            waited_ticks=waited,
            **feedback,
        )
        if directive := health or plan:
            action, reason = directive
        else:
            costs = self._costs(waited, self._horizon, self._detour)
            evidence["costs"] = costs
            tools.append(dict(name="blockage_lookahead", costs=costs, horizon=self._horizon))
            action, reason = self._choose(evidence, costs)

        options = ["hold", "replan"] if "hold" in evidence.get("costs", {}) else [action]
        self._waited = waited + 1 if route == "detour" and scan_count and action == "hold" else 0
        self._tick, self._goal, self._distance = tick, goal, distance
        self._action, self._hazard = action, hazard
        return dict(
            tick=tick,
            action=action,
            reason=reason,
            policy=self._name,
            options=options,
            tools=tools,
            feedback=feedback,
            evidence=evidence,
        )

    def _choose(self, evidence: Record, costs: dict[str, float]) -> tuple[str, str]:
        if "hold" not in costs:
            return "replan", "Wait budget exhausted"
        if self._policy is None:
            return min(costs, key=costs.__getitem__), "Minimum expected delay"
        try:
            choice = self._policy(deepcopy(evidence), ("hold", "replan"))
        except PolicyBudgetExhausted:
            return min(costs, key=costs.__getitem__), "Policy budget exhausted, using lookahead"
        except Exception:
            return "hold", "Policy failed"
        if type(choice) is not str or choice not in costs:
            return "hold", "Invalid policy choice"
        return choice, "Policy selection"
