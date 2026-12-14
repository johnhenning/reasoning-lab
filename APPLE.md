# Offline on-device detour decisions

Use a Mac with Swift, the Foundation Models SDK and the system language model enabled.
The Python package also installs on Linux. Constructing `reasoning_lab.apple.ApplePolicy`
checks availability and fails explicitly there.

Pass a fresh policy to `DecisionAgent(policy=ApplePolicy(), policy_name="apple")`
per simulated episode. The agent calls it when the planner has identified an
alternate waypoint. The local Swift process receives numeric estimates for
remaining distance, ticks already waited and expected costs. The output schema
admits only `hold` and `replan`. The agent validates the choice again and
retains control of localization, waiting limits, yields and completion.

At most four model requests are permitted per episode, each with a 20 second
timeout. Once the four calls are spent, lookahead takes over and records the switch in the decision reason. Invalid output and process errors disable subsequent requests. The
agent records a policy failure and holds on failed requests. Its deterministic
recovery rules still apply when waiting expires. Inspect recorded actions
instead of assuming model generation will repeat across OS versions.
Inference can take seconds. Use this in offline simulation only.
