"""Validate seven-axis actions, causal observations and substep events without PPO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from unilab.tasks.manipulation.table_tennis.pace_validation import validate_pace_interfaces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--balls", type=int, default=16)
    args = parser.parse_args()
    summary = validate_pace_interfaces(
        args.checkpoint,
        args.output_dir,
        seed=args.seed,
        num_envs=args.num_envs,
        minimum_balls=args.balls,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
