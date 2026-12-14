# reasoning-lab

Task decisions and recovery under uncertainty.

## Initial scope

Select a task-level response using localization health and route status. Unknown clearance requests an observation. A blocked route requests replanning. No actuator commands are issued.

## Development

```sh
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pyrefly check
uv run --no-sync pytest -q
uv build --wheel
```

Import `reasoning_lab` from Python 3.14. See [the executable examples](tests/test_baseline.py).
The [integration project](https://github.com/johnhenning/robotics-lab) coordinates
the stack. Keep the package usable without sibling checkouts. Research use only.

## Reactive simulated tasks

```python
from reasoning_lab import NavigationTask

task = NavigationTask(["pickup", "dock"], max_recovery_ticks=30)
print(task.tick(0, localized=True, blocked=None))  # observe
print(task.tick(33_333_333, localized=True, blocked=False))  # continue
print(task.tick(66_666_667, localized=True, blocked=False, reached="pickup"))
print(task.target)  # dock
```

Supply increasing nanosecond timestamps from one simulation clock. Use a
unique ID for each waypoint visit and derive arrival from estimated state.
The tree checks localization before accepting the current target's arrival.
Otherwise it checks for unknown clearance, a blocked route and normal travel
in that order. The independent one-shot `decide` baseline stays available.

Each tick returns the previous and current action, active and next goal ID,
status and recovery count. The budget allows that many consecutive recovery
requests across relocalization, observation and replanning. A further request
aborts. Normal travel or advancement clears the count. The count measures
ticks, so convert a desired duration using the simulation rate. Pass
`cancel=True` to end a valid tick with failure. After completion, cancellation
or abort, call `reset()` for a new episode.

For alternative policies, compose `sequence`, `selector`, `condition` and
`request` from `reasoning_lab.behavior` and pass the root as `tree=`.
Use stateless nodes. Each tick starts at the root. Success means arrival,
failure means abort, and running must name an action. Every running request
except `continue` consumes recovery budget. The caller interprets actions and
records transitions. No commands are dispatched.
