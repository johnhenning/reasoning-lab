"""Measure local System One decisions on noisy blocked-route observations."""

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
from statistics import fmean, median
from time import perf_counter_ns
from typing import Any, Literal, Self

os.environ["PYDANTIC_AI_NO_VERSION_CHECK"] = "1"
os.environ["PYDANTIC_AI_NO_BANNER"] = "1"

import httpx2
from pydantic_ai import Agent, ToolOutput
from pydantic_ai.usage import UsageLimits

from reasoning_lab import decisions
from reasoning_lab.models import Choice

_MODELS = ("tev1:0.8b", "tev1:4b-q4_K_M", "kev:0.8b-mxfp8", "laya:421m-typed-decisions-bf16")
_OPTIONS = ("hold", "replan")
_RULES = (
    "Choose one simulated warehouse route. All durations are in ticks. "
    "Given a uniform prior over prior_remaining, observed_remaining is a noisy reading "
    "of the remaining blockage duration with Gaussian error of standard deviation sensor_sigma. "
    "Hold waits until clear, at most wait_remaining ticks, then adds detour_ticks if still blocked. "
    "Replan takes detour_ticks immediately. Minimize expected additional elapsed ticks plus "
    "missed_penalty if additional elapsed ticks exceed deadline_remaining. Break ties with replan."
)


class ReverseChoice(Choice):
    __doc__ = Choice.__doc__
    action: Literal["replan", "hold"]


def _payload(evidence: dict[str, Any]) -> str:
    # Allow only trusted field names and bounded numbers, never raw context or labels.
    limits = {
        "waited_ticks": (0, 3),
        "wait_remaining": (1, 9),
        "detour_ticks": (2, 11),
        "deadline_remaining": (2, 12),
        "missed_penalty": (2, 20),
    }
    data = {k: evidence.get(k) for k in limits}
    prior = evidence.get("prior_remaining")
    observed = evidence.get("observed_remaining")
    sigma = evidence.get("sensor_sigma")
    if (
        any(type(data[k]) is not int or not lo <= data[k] <= hi for k, (lo, hi) in limits.items())
        or type(prior) is not list
        or not 1 <= len(prior) <= 128
        or any(type(x) is not int or not 1 <= x <= 16 for x in prior)
        or type(observed) not in (float, int)
        or not math.isfinite(observed)
        or type(sigma) not in (float, int)
        or not 0 < sigma <= 10000
    ):
        raise ValueError("Invalid sensor evidence or forced detour")
    data.update(observed_remaining=observed, sensor_sigma=sigma, prior_remaining=prior)
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


class LocalPolicy:
    """One local experiment, no retries or fallback labels. Reuse the client between calls."""

    def __init__(
        self, model: str, *, reverse: bool, limit: int, base_url: str = "http://127.0.0.1:11462"
    ) -> None:
        if model not in _MODELS or type(limit) is not int or not 1 <= limit <= 4096:
            raise ValueError("Expected an installed decision model and bounded request count")
        self.limit = limit
        self.rows: list[dict[str, Any]] = []
        self._runner = asyncio.Runner()
        self._http = httpx2.AsyncClient(trust_env=False, follow_redirects=False, timeout=20)
        self._disabled = False
        try:
            endpoint = decisions.build("system-one", model, base_url, self._http)
            self._agent = Agent(
                endpoint,
                output_type=ToolOutput(ReverseChoice if reverse else Choice, name="choose_route"),
                instructions=_RULES,
                retries=0,
            )
        except Exception:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._disabled = True
        try:
            self._runner.run(self._http.aclose())
        finally:
            self._runner.close()

    def __call__(self, evidence: dict[str, Any], options: tuple[str, ...]) -> str:
        if self._disabled or len(self.rows) >= self.limit:
            raise RuntimeError("Closed policy or exhausted request budget")
        if options != _OPTIONS:
            raise ValueError("Expected an open hold/replan decision")
        payload = _payload(evidence)
        self._disabled = True
        start = perf_counter_ns()
        try:
            result = self._runner.run(
                self._agent.run(
                    payload,
                    usage_limits=UsageLimits(request_limit=1),
                    timeout=20,
                    infer_name=False,
                )
            )
            elapsed = perf_counter_ns() - start
            action = result.output.action
            scores = decisions.metadata(result.response.provider_details, len(self.rows) + 1)
            if action not in _OPTIONS or "probabilities" not in scores:
                raise ValueError("Expected scored choice")
        except Exception:
            raise RuntimeError("Local model failed to return a valid scored choice") from None
        self.rows.append(
            dict(evidence=json.loads(payload), action=action, latency_ns=elapsed, **scores)
        )
        self._disabled = False
        return action


def sensitivity(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> dict[str, Any]:
    """Pair only genuine calls, excluding samples with no wait budget."""
    gaps = []
    changes = 0
    for a, b in zip(first, second, strict=True):
        if a["evidence"] != b["evidence"]:
            raise ValueError("Order comparison requires identical evidence")
        changes += a["action"] != b["action"]
        gaps.append(abs(a["probabilities"]["hold"] - b["probabilities"]["hold"]))
    return dict(
        pairs=len(gaps), flips=changes, mean_absolute_hold_shift=fmean(gaps) if gaps else None
    )


def main() -> None:
    from challenge import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=_MODELS, required=True)
    parser.add_argument("--order", choices=("forward", "reverse", "both"), default="both")
    parser.add_argument("--base-url", default="http://127.0.0.1:11462")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    reports = {}
    for order in ("forward", "reverse") if args.order == "both" else (args.order,):
        with LocalPolicy(
            args.model, reverse=order == "reverse", limit=args.count, base_url=args.base_url
        ) as policy:
            report = evaluate(policy, seed=args.seed, count=args.count)
        times = sorted(row["latency_ns"] / 1e6 for row in policy.rows)
        timing = dict(
            calls=len(times),
            median_ms=median(times) if times else None,
            p95_ms=times[math.ceil(0.95 * len(times)) - 1] if times else None,
        )
        reports[order] = dict(evaluation=report, decisions=policy.rows, timing=timing)
        print(json.dumps(dict(order=order, summaries=report["summaries"], timing=timing)))
    result = dict(model=args.model, runs=reports)
    if args.order == "both":
        result["sensitivity"] = sensitivity(
            reports["forward"]["decisions"], reports["reverse"]["decisions"]
        )
        print(json.dumps(result["sensitivity"]))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
