"""Run paired decisions on a local model or an explicitly selected hosted decision API."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from reasoning_lab.comparison import cases, compare
from reasoning_lab.decisions import DEFAULTS
from reasoning_lab.models import ModelPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=DEFAULTS, default="system-one")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-billed", action="store_true", help="Enable the selected hosted API."
    )
    args = parser.parse_args()
    if args.provider == "system-one":
        if not args.model:
            parser.error("Name a locally installed decision model with --model.")
        args.base_url = args.base_url or "http://127.0.0.1:11434"
    elif not args.allow_billed:
        parser.error(
            f"Hosted benchmark requires --allow-billed for up to {len(cases(args.seed)) + 1} requests."
        )
    if args.output.exists():
        parser.error("Use a fresh output path.")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def create() -> ModelPolicy:
        return ModelPolicy.decision(args.provider, args.model, base_url=args.base_url)

    report = compare(create, seed=args.seed)
    with args.output.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    report.pop("rows")
    print(json.dumps(report, indent=2))
    if not report["complete"]:
        raise SystemExit("Provider failed. Saved partial results.")


if __name__ == "__main__":
    main()
