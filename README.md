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

## Swap Python model providers

Use a separate `ModelPolicy` per unpaced simulation episode. The optional
`models` dependency installs [Pydantic AI](https://pydantic.dev/docs/ai/models/overview/)
with the OpenAI and Anthropic Python SDKs. The [RoboLab example](https://github.com/johnhenning/robotics-lab/blob/main/examples/model_mission.py)
installs the model dependencies from its script lock. Its default test model
always chooses the alternate waypoint. It makes no inference requests.

The model receives only the two estimated costs, distance remaining and
elapsed wait ticks. Its structured response can select `hold` or `replan`.
The local agent checks those actions against the current detour. The simulator
still owns the goal, planner, delay and final command gate. Model calls are
synchronous and restricted to offline simulation. Each policy has a four-call
ceiling and 20 second timeout per decision by default. After exhaustion local
lookahead takes over. On an invalid reply or timeout the agent requests a hold
and the policy disables further inference for the episode. The local recovery
budget still applies. Use the context manager to close its event loop.
The caller owns the client of a custom injected model.

| Entry point | Access and usage |
|---|---|
| `ModelPolicy(model, name=...)` | Inject any initialized Pydantic AI model supporting tool output. Use a public model identifier because recordings include it. |
| `ModelPolicy.chatgpt()` | Local POSIX host with a browser. Uses [Sign in with ChatGPT](https://developers.openai.com/siwc/token-sharing-open-source) for eligible plan usage. The browser must reach this machine's loopback address. Selects an available Sol model when possible, otherwise the first visible model. Pass a catalog name to request a specific model. |
| `ModelPolicy.api("openai", name)` | Explicit API usage charged to the account for `OPENAI_API_KEY`. |
| `ModelPolicy.api("anthropic", name)` | Explicit API usage charged to the account for `ANTHROPIC_API_KEY`. Eligible [Claude plan credits](https://support.claude.com/en/articles/17154008) must first be linked to the correct Console organization. |

The ChatGPT flow opens your system browser and waits up to three minutes.
Only registration metadata and a hash of the account identifier persist in
`~/.config/robolab/chatgpt.json`. Credentials remain in memory for this
process. The app checks the account binding, signature and plan scope,
then uses streaming Responses with storage off. It never falls back to an
API key. Closing the process does not revoke the client registration.
Use ChatGPT's account settings to manage the authorization.

Keep credentials outside the workspace. API requests can incur charges after
available credits run out. Only the selected provider receives the compact
numeric observations. The model snapshot contains the public identifier,
call counts, limit, status and cumulative token counters for replay.

## Typed decision endpoints

Install the optional `models` extra with `uv sync --locked --extra models`.
Use `ModelPolicy.decision(provider, name=None, *, base_url=None, max_calls=4)`
as a context manager and pass the resulting policy to the agent. Each model
request contains one choice between `hold` and `replan`. The adapter sends the
same numeric observations as the other model policies. Each decision has one
request attempt and a 20 second timeout.

| Provider | Default model | Configuration |
| --- | --- | --- |
| `system-one` | `clm-latest` | Supply an explicit HTTP loopback URL and select a model already served there. |
| `typesafe` | `jev-latest` | `TYPESAFE_API_KEY` |
| `openai-decisions` | `gpt-6-luna` | `OPENAI_API_KEY` |
| `google-decisions` | `gemini-decision-1` | `GOOGLE_API_KEY` |

For local simulation, use `base_url="http://127.0.0.1:11434"` if your service
listens there. The accepted hosts are `127.0.0.1` and `[::1]` with a port and
optional `/v1` suffix. Requests go to `POST /v1/systemone`. The adapter ignores
proxy settings and System One credentials and does not follow redirects. Use
a trusted local server with its own model weights if local execution matters.
The adapter cannot control how a server processes or forwards requests.

Each hosted provider requires its own API key and can incur charges. Hosted
destinations are fixed. OpenAI Decisions uses a separate API from ChatGPT
plan usage. The provider and model remain explicit even if a request fails.

After a successful decision, `snapshot()` adds a one-based `call_index` and
the provider's `probabilities` and `confidence` when supplied. The two action
probabilities must each be in [0, 1] and sum to one within 0.000001.
Only associate these fields with the frame in which the call occurred.
Subsequent failures and budget exhaustion clear the fields. A provider's
confidence can differ from the chosen action's probability. Neither measures
collision risk. Calibration needs a separate evaluation against outcomes.

Run `uv run --locked pytest -q tests/test_decisions.py` for offline SDK checks.
These use simulated HTTP responses and cannot establish hosted availability,
model accuracy, inference speed or account access.

## Compare a decision endpoint with classical lookahead

For a local System One server with Tev1 already installed and listening on
port 11434, run from the reasoning-lab checkout

```sh
uv run examples/compare_decisions.py --model tev1:0.8b --output reports/tev1-41.json
```

Choose another installed model with `--model` or another loopback server
with `--base-url`. The default seed is 41. Each report uses a fresh path.
Hosted APIs require both the corresponding environment key and an explicit
`--provider` plus `--allow-billed`. A complete sweep uses 135 requests
including one warmup. A failure stops the sweep. Local fallback actions
never count as successful decisions.

The benchmark runs the unchanged lookahead agent on 64 blocked legs with
eight recovery budgets and detour durations from one to eight ticks. It
replays the 134 observations where holding and replanning are both allowed
in a seeded shuffle. The model receives the two costs computed by the
classical agent, distance and wait age. A match measures whether it chose
the lower cost and broke ties in favor of replanning. Several decisions
can come from one leg. Avoid treating them as independent missions.

Read the per-action counts alongside the total. Always holding matches
79 decisions and misses all 55 replans. The Brier score compares the
reported hold probability to the reference action. Excess expected ticks
use the reference cost estimates. Neither measure evaluates actual collision
risk. The latency distribution uses a monotonic clock and nearest ranks.
It compares the entire reference step with the extra Python model call,
including serialization and transport. Warmup, construction, client teardown
and report writing are separate from timed calls. The 30 Hz count tests a
33.33 ms budget for that operation alone. Run supervised MuJoCo episodes
to assess closed-loop effects.

## Classical decision backends

Source builds require a C++20 compiler. `DecisionAgent(backend="cpp")` and
`decide(localized=True, blocked=None, backend="cpp")` use the default
[compiled lookahead and one-shot rules](src/reasoning_lab/include/reasoning_lab/lookahead.hpp).
Set `backend="python"` on either API to select its original implementation.
The lookahead uses the same discrete duration prior, reserves the final
request for detouring and places replanning first to resolve equal costs.
The native header is also included in the wheel.

Python still owns episode state, route and sensor checks, the decision trace,
custom behavior trees, and injected policies. Hosted model requests remain in
Python. Choosing a classical backend alone never sends a model request.

Run the differential checks against the original Python implementations and
compile the standalone header test from the checkout.

```sh
uv run --locked pytest -q tests/test_native.py
mkdir -p reports
c++ -std=c++20 -ffp-contract=off -Isrc/reasoning_lab/include tests/lookahead.cpp -o reports/lookahead
reports/lookahead
```
