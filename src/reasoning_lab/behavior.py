"""Reactive navigation trees over observations from a single simulated episode."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

Status = Literal["success", "failure", "running"]


@dataclass(frozen=True, slots=True)
class Facts:
    localized: bool
    blocked: bool | None
    arrived: bool


@dataclass(frozen=True, slots=True)
class Result:
    status: Status
    action: str = ""


Node = Callable[[Facts], Result]


def _branch(children: tuple[Node, ...], proceed: Status) -> Node:
    if not children:
        raise ValueError("Expected at least one child")

    *prefix, last = children

    def visit(facts: Facts) -> Result:
        for child in prefix:
            result = child(facts)
            if result.status != proceed:
                return result
        return last(facts)

    return visit


def sequence(*children: Node) -> Node:
    """Visit children until failure or running. Recheck from the first child each tick."""
    return _branch(children, "success")


def selector(*children: Node) -> Node:
    """Visit alternatives until success or running."""
    return _branch(children, "failure")


def condition(test: Callable[[Facts], bool]) -> Node:
    return lambda facts: Result("success" if test(facts) else "failure")


def request(action: str) -> Node:
    return lambda _: Result("running", action)


NAVIGATION = sequence(
    selector(condition(lambda f: f.localized), request("relocalize")),
    selector(
        condition(lambda f: f.arrived),
        sequence(
            selector(condition(lambda f: f.blocked is not None), request("observe")),
            selector(condition(lambda f: not f.blocked), request("replan")),
            request("continue"),
        ),
    ),
)


def decide(*, localized: bool, blocked: bool | None, backend: str = "cpp") -> str:
    """Evaluate the default navigation tree for one unfinished goal."""
    if backend == "cpp":
        from ._native import decide as native_decide

        return native_decide(localized, blocked)
    if backend != "python":
        raise ValueError("Expected cpp or python backend")
    return NAVIGATION(Facts(localized=localized, blocked=blocked, arrived=False)).action


@dataclass(frozen=True, slots=True)
class Transition:
    stamp_ns: int
    previous_action: str | None
    action: str
    target: str
    next_target: str | None
    status: Status
    recovery_ticks: int


class NavigationTask:
    """Sequence named goals. A recovery budget counts consecutive non-progress ticks."""

    def __init__(
        self, goals: Sequence[str], *, max_recovery_ticks: int = 60, tree: Node = NAVIGATION
    ) -> None:
        if (
            isinstance(goals, str)
            or not goals
            or any(not isinstance(g, str) or not g.strip() for g in goals)
            or len(set(goals)) != len(goals)
        ):
            raise ValueError("Expected unique nonempty goal IDs")
        if type(max_recovery_ticks) is not int or max_recovery_ticks < 0:
            raise ValueError("Expected nonnegative integer recovery budget")
        self._goals = tuple(goals)
        self._budget = max_recovery_ticks
        self._tree = tree
        self.reset()

    def reset(self) -> None:
        self._index = 0
        self._last: Transition | None = None

    @property
    def target(self) -> str | None:
        return self._last.next_target if self._last else self._goals[0]

    def tick(
        self,
        stamp_ns: int,
        *,
        localized: bool,
        blocked: bool | None,
        reached: str | None = None,
        cancel: bool = False,
    ) -> Transition:
        target, last = self.target, self._last
        if target is None:
            raise RuntimeError("Task ended, reset before ticking again")
        if (
            type(stamp_ns) is not int
            or not 0 <= stamp_ns < 2**63
            or (last and stamp_ns <= last.stamp_ns)
        ):
            raise ValueError("Need strictly increasing nanosecond timestamps")
        if (
            type(localized) is not bool
            or type(cancel) is not bool
            or (blocked is not None and type(blocked) is not bool)
        ):
            raise ValueError("Invalid observation flags")
        if reached is not None and reached != target:
            raise ValueError("Arrival refers to a different target")

        result = (
            Result("failure")
            if cancel
            else self._tree(Facts(localized, blocked, reached == target))
        )
        action, status = result.action, result.status
        recovery = last.recovery_ticks if last else 0
        if status == "success":
            self._index += 1
            recovery = 0
            if self._index == len(self._goals):
                action = "complete"
            else:
                action, status = "advance", "running"
        elif status == "failure":
            action = "cancel" if cancel else "abort"
        elif status != "running" or not action:
            raise ValueError("Invalid tree result")
        elif action == "continue":
            recovery = 0
        elif recovery >= self._budget:
            action, status = "abort", "failure"
        else:
            recovery += 1

        self._last = Transition(
            stamp_ns,
            last.action if last else None,
            action,
            target,
            self._goals[self._index] if status == "running" else None,
            status,
            recovery,
        )
        return self._last
