"""Train and independently evaluate a position-only ball-apex MLP.

Run from UniLab: uv run --no-sync python scripts/tools/train_panthera_ball_predictor.py
    --output-dir ../runs/ball_predictor_new
Use --pilot to validate the pipeline on separate, small trajectory splits first.
"""

import argparse
from pathlib import Path

from unilab.tasks.manipulation.table_tennis.apex_training import (
    load_apex_training_cfg,
    run_apex_training,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true", help="Small run using separate serve seeds")
    parser.add_argument("--dataset-dir", type=Path, help="Reuse saved complete trajectory splits")
    args = parser.parse_args()
    if args.pilot and args.dataset_dir is not None:
        parser.error("--pilot cannot reuse the full-size dataset")
    run_apex_training(
        args.output_dir, load_apex_training_cfg(pilot=args.pilot), dataset_dir=args.dataset_dir
    )


if __name__ == "__main__":
    main()
