"""
DPO Trainer implementation.

Handles the full training loop including:
  - DPO/IPO/SFT loss computation
  - Gradient accumulation and clipping
  - Periodic evaluation and checkpointing
  - Sample generation for qualitative evaluation
  - Weights & Biases logging
"""

import json
import logging
import os
import random
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import tqdm

from src.data.iterator import get_batch_iterator
from src.training.loss import _get_batch_logps, preference_loss
from src.utils.helpers import formatted_dict, pad_to_length, slice_and_move_batch_for_device

logger = logging.getLogger(__name__)


def concatenated_inputs(
    batch: Dict[str, Union[List, torch.LongTensor]],
) -> Dict[str, torch.LongTensor]:
    """Concatenate chosen and rejected inputs for efficient single-pass forward.

    Pads chosen and rejected sequences to the same length, then concatenates
    them along the batch dimension. This allows computing log probs for both
    in a single forward pass (important for FSDP efficiency).

    Args:
        batch: Batch containing 'chosen_input_ids', 'rejected_input_ids', etc.

    Returns:
        Dictionary with 'concatenated_input_ids', 'concatenated_attention_mask',
        'concatenated_labels'.
    """
    max_length = max(
        batch["chosen_input_ids"].shape[1], batch["rejected_input_ids"].shape[1]
    )
    concatenated_batch = {}
    for k in batch:
        if k.startswith("chosen") and isinstance(batch[k], torch.Tensor):
            pad_value = -100 if "labels" in k else 0
            concatenated_key = k.replace("chosen", "concatenated")
            concatenated_batch[concatenated_key] = pad_to_length(
                batch[k], max_length, pad_value=pad_value
            )
    for k in batch:
        if k.startswith("rejected") and isinstance(batch[k], torch.Tensor):
            pad_value = -100 if "labels" in k else 0
            concatenated_key = k.replace("rejected", "concatenated")
            concatenated_batch[concatenated_key] = torch.cat(
                (
                    concatenated_batch[concatenated_key],
                    pad_to_length(batch[k], max_length, pad_value=pad_value),
                ),
                dim=0,
            )
    return concatenated_batch


class DPOTrainer:
    """Trainer for DPO preference-based optimization of language models.

    Supports DPO, conservative DPO, IPO, and SFT training modes.
    Uses a single GPU with naive model parallelism via device_map='balanced'.

    Args:
        policy: The trainable policy model.
        config: Training configuration dictionary.
        tokenizer: HuggingFace tokenizer instance.
        reference_model: Frozen reference model (required for DPO/IPO, None for SFT).
        seed: Random seed for reproducibility.
        output_dir: Directory for saving checkpoints and logs.
    """

    def __init__(
        self,
        policy: nn.Module,
        config: Dict,
        tokenizer,
        reference_model: Optional[nn.Module] = None,
        seed: int = 0,
        output_dir: str = "./outputs",
    ):
        self.seed = seed
        self.config = config
        self.output_dir = output_dir
        self.tokenizer = tokenizer
        self.policy = policy
        self.reference_model = reference_model

        cache_dir = config.get("cache_dir")

        data_iterator_kwargs = dict(
            names=config["datasets"],
            tokenizer=self.tokenizer,
            shuffle=True,
            max_length=config["max_length"],
            max_prompt_length=config["max_prompt_length"],
            sft_mode=config["loss"]["name"] == "sft",
        )

        logger.info("Loading training data...")
        self.train_iterator = get_batch_iterator(
            **data_iterator_kwargs,
            split="train",
            n_epochs=config["n_epochs"],
            n_examples=config["n_examples"],
            batch_size=config["batch_size"],
            seed=seed,
            cache_dir=cache_dir,
        )

        logger.info("Loading evaluation data...")
        self.eval_iterator = get_batch_iterator(
            **data_iterator_kwargs,
            split="test",
            n_examples=config["n_eval_examples"],
            batch_size=config["eval_batch_size"],
            seed=seed,
            silent=True,
            cache_dir=cache_dir,
        )
        self.eval_batches = list(self.eval_iterator)
        logger.info("Loaded %d eval batches of size %d", len(self.eval_batches), config["eval_batch_size"])

    def concatenated_forward(
        self, model: nn.Module, batch: Dict[str, Union[List, torch.LongTensor]]
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor]:
        """Run a model on concatenated chosen+rejected inputs.

        Args:
            model: The model to run (policy or reference).
            batch: Batch with 'chosen_input_ids', 'rejected_input_ids', etc.

        Returns:
            Tuple of (chosen_logps, rejected_logps), each shape (batch_size,).
        """
        concatenated_batch = concatenated_inputs(batch)
        all_logits = model(
            concatenated_batch["concatenated_input_ids"],
            attention_mask=concatenated_batch["concatenated_attention_mask"],
        ).logits.to(torch.float32)
        all_logps = _get_batch_logps(
            all_logits, concatenated_batch["concatenated_labels"], average_log_prob=False
        )
        chosen_logps = all_logps[: batch["chosen_input_ids"].shape[0]]
        rejected_logps = all_logps[batch["chosen_input_ids"].shape[0] :]
        return chosen_logps, rejected_logps

    def get_batch_metrics(
        self,
        batch: Dict[str, Union[List, torch.LongTensor]],
        train: bool = True,
    ) -> Tuple[torch.FloatTensor, Dict]:
        """Compute loss and metrics for a single batch.

        Args:
            batch: Input batch with tokenized chosen/rejected sequences.
            train: If True, prefix metrics with 'train', else 'eval'.

        Returns:
            Tuple of (mean_loss, metrics_dict).
        """
        loss_config = self.config["loss"]
        metrics = {}
        train_test = "train" if train else "eval"

        if loss_config["name"] in {"dpo", "ipo"}:
            policy_chosen_logps, policy_rejected_logps = self.concatenated_forward(
                self.policy, batch
            )
            with torch.no_grad():
                reference_chosen_logps, reference_rejected_logps = self.concatenated_forward(
                    self.reference_model, batch
                )

            if loss_config["name"] == "dpo":
                loss_kwargs = {
                    "beta": loss_config["beta"],
                    "reference_free": loss_config["reference_free"],
                    "label_smoothing": loss_config["label_smoothing"],
                    "ipo": False,
                }
            elif loss_config["name"] == "ipo":
                loss_kwargs = {"beta": loss_config["beta"], "ipo": True}
            else:
                raise ValueError(f"Unknown loss: {loss_config['name']}")

            losses, chosen_rewards, rejected_rewards = preference_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                reference_chosen_logps,
                reference_rejected_logps,
                **loss_kwargs,
            )

            reward_accuracies = (chosen_rewards > rejected_rewards).float()

            metrics[f"rewards_{train_test}/chosen"] = chosen_rewards.cpu().numpy().tolist()
            metrics[f"rewards_{train_test}/rejected"] = rejected_rewards.cpu().numpy().tolist()
            metrics[f"rewards_{train_test}/accuracies"] = reward_accuracies.cpu().numpy().tolist()
            metrics[f"rewards_{train_test}/margins"] = (
                (chosen_rewards - rejected_rewards).cpu().numpy().tolist()
            )
            metrics[f"logps_{train_test}/rejected"] = (
                policy_rejected_logps.detach().cpu().numpy().tolist()
            )

        elif loss_config["name"] == "sft":
            policy_chosen_logits = self.policy(
                batch["chosen_input_ids"],
                attention_mask=batch["chosen_attention_mask"],
            ).logits.to(torch.float32)
            policy_chosen_logps = _get_batch_logps(
                policy_chosen_logits, batch["chosen_labels"], average_log_prob=False
            )
            losses = -policy_chosen_logps

        metrics[f"logps_{train_test}/chosen"] = policy_chosen_logps.detach().cpu().numpy().tolist()
        metrics[f"loss/{train_test}"] = losses.detach().cpu().numpy().tolist()

        return losses.mean(), metrics

    def get_batch_samples(
        self, batch: Dict[str, torch.LongTensor]
    ) -> Tuple[List[str], List[str]]:
        """Generate text samples from the policy and reference models.

        Args:
            batch: Batch containing 'prompt_input_ids' and 'prompt_attention_mask'.

        Returns:
            Tuple of (policy_samples, reference_samples) as decoded strings.
        """
        policy_output = self.policy.generate(
            batch["prompt_input_ids"],
            attention_mask=batch["prompt_attention_mask"],
            max_length=self.config["max_length"],
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        policy_output = pad_to_length(
            policy_output, self.config["max_length"], self.tokenizer.pad_token_id
        )
        policy_output_decoded = self.tokenizer.batch_decode(
            policy_output, skip_special_tokens=True
        )

        reference_output_decoded = []
        if self.config["loss"]["name"] in {"dpo", "ipo"} and self.reference_model is not None:
            reference_output = self.reference_model.generate(
                batch["prompt_input_ids"],
                attention_mask=batch["prompt_attention_mask"],
                max_length=self.config["max_length"],
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            reference_output = pad_to_length(
                reference_output, self.config["max_length"], self.tokenizer.pad_token_id
            )
            reference_output_decoded = self.tokenizer.batch_decode(
                reference_output, skip_special_tokens=True
            )

        return policy_output_decoded, reference_output_decoded

    def clip_gradient(self) -> float:
        """Clip gradient norms for the policy model.

        Returns:
            The total gradient norm before clipping.
        """
        return torch.nn.utils.clip_grad_norm_(
            self.policy.parameters(), self.config["max_grad_norm"]
        ).item()

    def save(
        self, output_dir: Optional[str] = None, metrics: Optional[Dict] = None
    ) -> None:
        """Save policy, optimizer, and scheduler state to disk.

        Args:
            output_dir: Directory to save checkpoints. Defaults to {self.output_dir}/LATEST.
            metrics: Optional metrics to store alongside the checkpoint.
        """
        if output_dir is None:
            output_dir = os.path.join(self.output_dir, "LATEST")
        os.makedirs(output_dir, exist_ok=True)

        for name, state_dict in [
            ("policy.pt", self.policy.state_dict()),
            ("optimizer.pt", self.optimizer.state_dict()),
            ("scheduler.pt", self.scheduler.state_dict()),
        ]:
            output_path = os.path.join(output_dir, name)
            logger.info("Writing checkpoint to %s...", output_path)
            torch.save(
                {
                    "step_idx": self.example_counter,
                    "state": state_dict,
                    "metrics": metrics if metrics is not None else {},
                },
                output_path,
            )

    def train(self) -> None:
        """Execute the full training loop with periodic evaluation and checkpointing."""
        try:
            import wandb

            wandb_available = True
        except ImportError:
            wandb_available = False

        config = self.config
        use_wandb = config["wandb"]["enabled"] and wandb_available

        if use_wandb:
            wandb.init(
                entity=config["wandb"].get("entity"),
                project=config["wandb"].get("project", "dpo-preference-training"),
                config=config,
                dir=self.output_dir,
                name=config["exp_name"],
            )

        logger.info("Using %s optimizer", config["optimizer"])
        self.optimizer = getattr(torch.optim, config["optimizer"])(
            self.policy.parameters(), lr=config["lr"]
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: min(1.0, (step + 1) / (config["warmup_steps"] + 1)),
        )

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)

        if config["loss"]["name"] in {"dpo", "ipo"} and self.reference_model is not None:
            self.reference_model.eval()

        self.example_counter = 0
        self.batch_counter = 0
        last_log = None

        for batch in self.train_iterator:
            # ---- Evaluation ----
            if self.example_counter % config["eval_every"] == 0 and (
                self.example_counter > 0 or config["do_first_eval"]
            ):
                logger.info(
                    "Running evaluation after %d train examples", self.example_counter
                )
                self.policy.eval()

                all_eval_metrics = defaultdict(list)

                for eval_batch in tqdm.tqdm(
                    self.eval_batches, desc="Computing eval metrics"
                ):
                    local_eval_batch = slice_and_move_batch_for_device(
                        eval_batch, 0, 1, 0
                    )
                    with torch.no_grad():
                        _, eval_metrics = self.get_batch_metrics(
                            local_eval_batch, train=False
                        )
                    for k, v in eval_metrics.items():
                        all_eval_metrics[k].extend(v)

                mean_eval_metrics = {
                    k: sum(v) / len(v) for k, v in all_eval_metrics.items()
                }
                logger.info(
                    "Eval after %d examples: %s",
                    self.example_counter,
                    formatted_dict(mean_eval_metrics),
                )

                if use_wandb:
                    wandb.log(mean_eval_metrics, step=self.example_counter)

                # Save checkpoint at evaluation points (except the very first)
                if self.example_counter > 0 and not config.get("debug", False):
                    step_output_dir = os.path.join(
                        self.output_dir, f"step-{self.example_counter}"
                    )
                    logger.info("Saving checkpoint to %s...", step_output_dir)
                    self.save(step_output_dir, mean_eval_metrics)

            # ---- Training step ----
            self.policy.train()
            start_time = time.time()
            batch_metrics = defaultdict(list)

            for microbatch_idx in range(config["gradient_accumulation_steps"]):
                global_microbatch = slice_and_move_batch_for_device(
                    batch, microbatch_idx, config["gradient_accumulation_steps"], 0
                )
                local_microbatch = slice_and_move_batch_for_device(
                    global_microbatch, 0, 1, 0
                )
                loss, metrics = self.get_batch_metrics(local_microbatch, train=True)
                (loss / config["gradient_accumulation_steps"]).backward()

                for k, v in metrics.items():
                    batch_metrics[k].extend(v)

            grad_norm = self.clip_gradient()
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

            step_time = time.time() - start_time
            examples_per_second = config["batch_size"] / step_time
            batch_metrics["examples_per_second"].append(examples_per_second)
            batch_metrics["grad_norm"].append(grad_norm)

            self.batch_counter += 1
            self.example_counter += config["batch_size"]

            if (
                last_log is None
                or time.time() - last_log > config["minimum_log_interval_secs"]
            ):
                mean_train_metrics = {
                    k: sum(v) / len(v) for k, v in batch_metrics.items()
                }
                mean_train_metrics["counters/examples"] = self.example_counter
                mean_train_metrics["counters/updates"] = self.batch_counter
                logger.info(
                    "Train stats after %d examples: %s",
                    self.example_counter,
                    formatted_dict(mean_train_metrics),
                )

                if use_wandb:
                    wandb.log(mean_train_metrics, step=self.example_counter)

                last_log = time.time()

        # Final save
        logger.info("Training complete. Saving final checkpoint...")
        self.save()
        logger.info("Done! Total examples: %d", self.example_counter)
