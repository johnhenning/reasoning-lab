"""Inject a constrained local policy and print one event per simulated sensor tick."""

import json

from reasoning_lab.agent import DecisionAgent, Record


def select(evidence: Record, options: tuple[str, ...]) -> str:
    """Permit one observation tick before taking a costly detour."""
    if "hold" in options and evidence["waited_ticks"] == 0 and evidence["costs"]["replan"] > 1:
        return "hold"
    return "replan"


def main() -> None:
    agent = DecisionAgent(policy=select, policy_name="one-observation")
    observations = [
        (0, "continue"),
        (0.5, "yield"),
        (0.5, "detour"),
        (0.5, "detour"),
        (1, "arrived"),
    ]
    for tick, (x, route) in enumerate(observations):
        event = agent.step(
            tick=tick,
            goal=(1, 0),
            position=(x, 0),
            localized=True,
            route=route,
            hazard=None,
            scan_count=12,
            previous_limit=None,
        )
        print(json.dumps(event, allow_nan=False))


if __name__ == "__main__":
    main()
