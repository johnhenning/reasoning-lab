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

[View the example](examples/guide/tasks.py)

```sh
uv run --locked examples/guide/tasks.py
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

## Compare simulated recovery policies

```sh
uv run --locked reasoning-lab methods
uv run --locked reasoning-lab compare --methods reactive wait patient agent --seed 17
```

The seed sets blockage durations at 24 successive goals, measured from the
first attempt at each leg. Policies see only the current blocked flag. Travel
and arrival confirmation take one tick each. The reactive tree immediately
takes a detour when blocked. The waiting tree holds for clearance. The patient
tree waits up to two ticks before requesting a detour. Each detour succeeds
and costs five additional ticks. Localization is perfect. One tick is 100 ms.

Change these defaults via `--config options.json` containing e.g.
`{"patience": 2, "detour_ticks": 5, "budget": 12}` (integers from 1 to 60).
Every wait or replan consumes a recovery request. Detour travel itself uses
no recovery requests. Compare success and completed goals first since an
early abort can reduce elapsed time. Outputs include the generated durations
and action sequence. These simulated choices never dispatch commands.

## Bounded decision agent

```sh
uv run --locked reasoning-lab run --method agent --seed 41 --output reports/agent-41.json
uv run --locked examples/guide/agent.py
```

Inspect `runs[0].details.trace` in the fresh output file. Each decision
includes the goal, current observation, allowed actions, tool outputs,
policy name, selected action and feedback from the preceding tick.
The task translates hold to wait, follow to continue and complete to
advance or final completion. Simulated travel during a detour has no
observations, so successive decision ticks can be more than one apart.
The fixture represents each leg as one metre with a single binary sensor.

The local policy uses finite-horizon dynamic programming. Given an observed
blockage, its prior assigns equal mass to durations of 1, 2, 4, 8 and 12
ticks. It never receives the sampled duration. At each possible wait age
it discards durations already ruled out. Waiting costs one tick plus the
probability of remaining blocked times the best future delay. Replanning
costs `detour_ticks`. The search considers up to 12 waits, reserving one
recovery request for a detour. Ties favour replanning. With the defaults
it makes the same choices as the two-tick patient policy. Decrease the
detour cost to one tick to see it switch to immediate replanning.
These assumptions model the seeded fixture. Their suitability for other
simulations needs separate evaluation.

Create one `reasoning_lab.agent.DecisionAgent` per episode and save the
return value of `step` with each frame. Supply strictly increasing ticks,
world-frame estimated position and goal in metres, localization health,
the current planner route and hazard ID, scan count and previous limiter
reason. The fixed tools measure progress, check sensor health and inspect
the current route. Lost localization requests relocalization. Empty scans
and local yields force a hold. An arrival completes the target. Continue
and clear-lane routes follow the planner. Replan means take the existing
detour. A previous limiter veto reopens the detour decision. The caller
retains the final local stop and velocity checks.

[The standalone example](examples/guide/agent.py) injects a trusted local
callable with `policy=` and `policy_name=`. It receives a private copy of
the evidence and the tuple of allowed choices, once per undecided detour.
It returns hold or replan. Other responses and exceptions produce a hold.
Use a bounded provider since calls are synchronous. The agent has no
network or actuator interface.
