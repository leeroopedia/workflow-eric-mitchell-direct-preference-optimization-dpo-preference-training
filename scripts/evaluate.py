#!/usr/bin/env python3
"""
DPO Preference Training - Evaluation Script

Evaluate a trained DPO model on preference data, computing reward accuracy,
reward margins, and optionally generating text samples.

Usage:
    # Evaluate a DPO checkpoint
    python scripts/evaluate.py --config config/default.yaml \\
        --model.archive path/to/dpo/policy.pt

    # Evaluate with sample generation
    python scripts/evaluate.py --config config/default.yaml \\
        --model.archive path/to/dpo/policy.pt --sample
"""

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.loader import load_policy_and_reference
from src.data.iterator import get_batch_iterator
from src.training.loss import _get_batch_logps, preference_loss
from src.training.trainer import DPOTrainer
from src.utils.helpers import formatted_dict, slice_and_move_batch_for_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to policy checkpoint (policy.pt). Overrides model.archive in config.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Generate text samples from policy and reference models",
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=256,
        help="Number of evaluation examples (default: 256)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save evaluation results as JSON",
    )
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        config_path = PROJECT_ROOT / args.config
    if not config_path.exists():
        logger.error("Config file not found: %s", args.config)
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Override checkpoint path if provided
    if args.checkpoint:
        config["model"]["archive"] = args.checkpoint

    archive_path = config["model"].get("archive")
    if archive_path is None:
        logger.error("No checkpoint specified. Use --checkpoint or set model.archive in config.")
        sys.exit(1)

    config["n_eval_examples"] = args.n_examples

    # Load models
    logger.info("Loading models...")
    policy, reference_model, tokenizer = load_policy_and_reference(
        model_name_or_path=config["model"]["name_or_path"],
        loss_name=config["loss"]["name"],
        policy_dtype=config["model"]["policy_dtype"],
        reference_dtype=config["model"]["reference_dtype"],
        archive_path=archive_path,
        cache_dir=config.get("cache_dir"),
    )

    # Load evaluation data
    logger.info("Loading evaluation data...")
    eval_iterator = get_batch_iterator(
        names=config["datasets"],
        tokenizer=tokenizer,
        split="test",
        batch_size=config["eval_batch_size"],
        shuffle=False,
        max_length=config["max_length"],
        max_prompt_length=config["max_prompt_length"],
        sft_mode=config["loss"]["name"] == "sft",
        n_examples=args.n_examples,
        seed=config["seed"],
        cache_dir=config.get("cache_dir"),
    )
    eval_batches = list(eval_iterator)
    logger.info("Loaded %d eval batches", len(eval_batches))

    # Evaluate
    policy.eval()
    if reference_model is not None:
        reference_model.eval()

    all_metrics = defaultdict(list)
    all_samples = []

    logger.info("Running evaluation...")
    for batch in tqdm.tqdm(eval_batches, desc="Evaluating"):
        local_batch = slice_and_move_batch_for_device(batch, 0, 1, 0)

        with torch.no_grad():
            if config["loss"]["name"] in {"dpo", "ipo"}:
                # Create a temporary trainer-like context for metric computation
                # Compute policy log probs
                from src.training.trainer import concatenated_inputs
                concatenated_batch = concatenated_inputs(local_batch)
                policy_logits = policy(
                    concatenated_batch["concatenated_input_ids"],
                    attention_mask=concatenated_batch["concatenated_attention_mask"],
                ).logits.to(torch.float32)
                policy_logps = _get_batch_logps(
                    policy_logits, concatenated_batch["concatenated_labels"]
                )
                policy_chosen_logps = policy_logps[: local_batch["chosen_input_ids"].shape[0]]
                policy_rejected_logps = policy_logps[local_batch["chosen_input_ids"].shape[0] :]

                # Compute reference log probs
                ref_logits = reference_model(
                    concatenated_batch["concatenated_input_ids"],
                    attention_mask=concatenated_batch["concatenated_attention_mask"],
                ).logits.to(torch.float32)
                ref_logps = _get_batch_logps(
                    ref_logits, concatenated_batch["concatenated_labels"]
                )
                ref_chosen_logps = ref_logps[: local_batch["chosen_input_ids"].shape[0]]
                ref_rejected_logps = ref_logps[local_batch["chosen_input_ids"].shape[0] :]

                loss_kwargs = {"beta": config["loss"]["beta"], "ipo": config["loss"]["name"] == "ipo"}
                if config["loss"]["name"] == "dpo":
                    loss_kwargs["label_smoothing"] = config["loss"].get("label_smoothing", 0.0)
                    loss_kwargs["reference_free"] = config["loss"].get("reference_free", False)

                losses, chosen_rewards, rejected_rewards = preference_loss(
                    policy_chosen_logps, policy_rejected_logps,
                    ref_chosen_logps, ref_rejected_logps,
                    **loss_kwargs,
                )

                reward_accuracies = (chosen_rewards > rejected_rewards).float()

                all_metrics["loss"].extend(losses.cpu().numpy().tolist())
                all_metrics["reward_accuracy"].extend(reward_accuracies.cpu().numpy().tolist())
                all_metrics["reward_margin"].extend(
                    (chosen_rewards - rejected_rewards).cpu().numpy().tolist()
                )
                all_metrics["chosen_reward"].extend(chosen_rewards.cpu().numpy().tolist())
                all_metrics["rejected_reward"].extend(rejected_rewards.cpu().numpy().tolist())

    # Compute summary statistics
    summary = {}
    for k, v in all_metrics.items():
        summary[k] = {
            "mean": sum(v) / len(v),
            "min": min(v),
            "max": max(v),
            "n": len(v),
        }

    logger.info("=" * 60)
    logger.info("Evaluation Results:")
    for k, stats in summary.items():
        logger.info("  %s: mean=%.5g (n=%d)", k, stats["mean"], stats["n"])
    logger.info("=" * 60)

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("Results saved to: %s", output_path)


if __name__ == "__main__":
    main()
