"""Command-line entry points."""

from __future__ import annotations

import argparse
import json

from jepa_wm.config import load_config
from jepa_wm.data import build_datasets, load_lerobot_dataset
from jepa_wm.evaluate import evaluate
from jepa_wm.train import train


def _parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Path to a YAML experiment config")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dotted override, e.g. train.steps=10. Repeatable.",
    )
    return parser


def train_main(argv: list[str] | None = None) -> None:
    args = _parser("Train a JEPA world model").parse_args(argv)
    cfg = load_config(args.config, args.override)
    train(cfg)


def eval_main(argv: list[str] | None = None) -> None:
    args = _parser("Evaluate a JEPA world model").parse_args(argv)
    cfg = load_config(args.config, args.override)
    evaluate(cfg)


def explore_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print LeRobot dataset metadata")
    parser.add_argument("--repo-id", default="lerobot/pusht")
    parser.add_argument("--episodes", type=int, default=1)
    args = parser.parse_args(argv)
    from jepa_wm.config import DataConfig

    cfg = DataConfig(repo_id=args.repo_id, max_episodes=args.episodes)
    dataset = load_lerobot_dataset(cfg)
    sample = dataset[0]
    summary = {
        "repo_id": args.repo_id,
        "fps": dataset.fps,
        "num_episodes": dataset.num_episodes,
        "num_frames": dataset.num_frames,
        "features": {k: dataset.features[k] for k in dataset.features},
        "sample_shapes": {
            k: list(v.shape) if hasattr(v, "shape") else str(type(v)) for k, v in sample.items()
        },
    }
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    train_main()
