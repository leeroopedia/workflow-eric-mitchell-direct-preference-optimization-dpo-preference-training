#!/usr/bin/env python3
"""
DPO Preference Training - Main Entry Point

Train a language model using Direct Preference Optimization (DPO) from human
preference data. Supports DPO, conservative DPO, IPO, and SFT training.

Usage:
    # SFT training (first stage)
    python scripts/train.py --config config/default.yaml --loss.name sft

    # DPO training (second stage, requires SFT checkpoint)
    python scripts/train.py --config config/default.yaml \\
        --loss.name dpo --loss.beta 0.1 \\
        --model.archive path/to/sft/policy.pt

    # Using experiment configs
    python scripts/train.py --config config/experiments/dpo_pythia28_hh.yaml

    # Override any parameter via CLI
    python scripts/train.py --config config/default.yaml \\
        --model.name_or_path gpt2-large --batch_size 8 --lr 1e-6
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.loader import load_policy_and_reference
from src.training.trainer import DPOTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def deep_update(base: dict, override: dict) -> dict:
    """Recursively update a nested dictionary."""
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def parse_override(key: str, value: str, config: dict) -> None:
    """Parse a dotted key override and apply it to the config dict.

    Handles type inference based on existing config values.
    """
    parts = key.split(".")
    d = config
    for part in parts[:-1]:
        if part not in d:
            d[part] = {}
        d = d[part]

    # Infer type from existing value
    existing = d.get(parts[-1])
    if value.lower() == "null" or value.lower() == "none":
        d[parts[-1]] = None
    elif value.lower() == "true":
        d[parts[-1]] = True
    elif value.lower() == "false":
        d[parts[-1]] = False
    elif isinstance(existing, int):
        d[parts[-1]] = int(value)
    elif isinstance(existing, float):
        d[parts[-1]] = float(value)
    else:
        try:
            d[parts[-1]] = int(value)
        except ValueError:
            try:
                d[parts[-1]] = float(value)
            except ValueError:
                d[parts[-1]] = value


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    # Allow arbitrary overrides via --key value or --key.subkey value
    args, remaining = parser.parse_known_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        # Try relative to project root
        config_path = PROJECT_ROOT / args.config
    if not config_path.exists():
        logger.error("Config file not found: %s", args.config)
        sys.exit(1)

    logger.info("Loading config from: %s", config_path)
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Apply CLI overrides (--key.subkey value format)
    i = 0
    while i < len(remaining):
        if remaining[i].startswith("--"):
            key = remaining[i][2:]
            if i + 1 < len(remaining) and not remaining[i + 1].startswith("--"):
                parse_override(key, remaining[i + 1], config)
                i += 2
            else:
                parse_override(key, "true", config)
                i += 1
        else:
            i += 1

    # Validate required fields
    loss_name = config["loss"]["name"]
    if loss_name in {"dpo", "ipo"} and config["model"].get("archive") is None:
        logger.warning(
            "DPO/IPO training typically requires an SFT checkpoint via --model.archive. "
            "Training will proceed from base pretrained weights."
        )

    if loss_name in {"dpo", "ipo"} and "beta" not in config["loss"]:
        logger.error("DPO/IPO loss requires loss.beta parameter")
        sys.exit(1)

    # Ensure eval_every is divisible by batch_size
    if config["eval_every"] % config["batch_size"] != 0:
        new_eval_every = config["eval_every"] - config["eval_every"] % config["batch_size"]
        logger.warning(
            "eval_every (%d) must be divisible by batch_size (%d). Setting to %d.",
            config["eval_every"],
            config["batch_size"],
            new_eval_every,
        )
        config["eval_every"] = new_eval_every

    # Create output directory
    output_dir = os.path.join(config["output_dir"], config["exp_name"])
    os.makedirs(output_dir, exist_ok=True)

    # Save resolved config
    config_save_path = os.path.join(output_dir, "config.yaml")
    with open(config_save_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    logger.info("Saved resolved config to: %s", config_save_path)

    # Print config
    logger.info("=" * 60)
    logger.info("Configuration:")
    for key, value in config.items():
        logger.info("  %s: %s", key, value)
    logger.info("=" * 60)

    # Load models
    logger.info("Loading models...")
    policy, reference_model, tokenizer = load_policy_and_reference(
        model_name_or_path=config["model"]["name_or_path"],
        loss_name=config["loss"]["name"],
        policy_dtype=config["model"]["policy_dtype"],
        reference_dtype=config["model"]["reference_dtype"],
        archive_path=config["model"].get("archive"),
        cache_dir=config.get("cache_dir"),
    )

    # Create trainer
    logger.info("Creating trainer...")
    trainer = DPOTrainer(
        policy=policy,
        config=config,
        tokenizer=tokenizer,
        reference_model=reference_model,
        seed=config["seed"],
        output_dir=output_dir,
    )

    # Train
    logger.info("Starting %s training: %s", loss_name.upper(), config["exp_name"])
    trainer.train()
    logger.info("Training completed successfully!")
    logger.info("Checkpoints saved to: %s", output_dir)


if __name__ == "__main__":
    main()
