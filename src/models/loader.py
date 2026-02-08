"""
Model loading utilities for DPO training.

Handles loading policy and reference models from HuggingFace, applying
SFT checkpoints, and disabling dropout for stable training.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import transformers

logger = logging.getLogger(__name__)


def disable_dropout(model: nn.Module) -> None:
    """Disable all dropout layers in a model.

    DPO training requires deterministic forward passes for consistent
    log-probability computation. Disabling dropout ensures that the
    policy and reference models produce identical outputs for the same input.

    Args:
        model: PyTorch model in which to disable dropout.
    """
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0


def load_policy_and_reference(
    model_name_or_path: str,
    loss_name: str,
    policy_dtype: str = "float32",
    reference_dtype: str = "float16",
    archive_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
    device_map: str = "balanced",
) -> Tuple[nn.Module, Optional[nn.Module], Optional[transformers.PreTrainedTokenizer]]:
    """Load the policy model and optionally the reference model for DPO.

    For DPO/IPO training, loads two copies of the model: a trainable policy
    and a frozen reference. Both are initialized from the same pretrained
    weights and optionally from an SFT checkpoint.

    Args:
        model_name_or_path: HuggingFace model identifier or local path.
        loss_name: Loss type ('dpo', 'ipo', or 'sft'). Reference model is only
            loaded for DPO/IPO.
        policy_dtype: Torch dtype string for the policy model (e.g., 'float32').
        reference_dtype: Torch dtype string for the reference model (e.g., 'float16').
        archive_path: Path to an SFT checkpoint (policy.pt) to initialize both models.
        cache_dir: Directory to cache downloaded model weights.
        device_map: Device mapping strategy for model loading.

    Returns:
        Tuple of (policy_model, reference_model, tokenizer).
        reference_model is None if loss_name is 'sft'.
    """
    model_kwargs = {"device_map": device_map}
    p_dtype = getattr(torch, policy_dtype)

    logger.info("Loading policy model: %s (dtype=%s)", model_name_or_path, policy_dtype)
    policy = transformers.AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        cache_dir=cache_dir,
        low_cpu_mem_usage=True,
        torch_dtype=p_dtype,
        **model_kwargs,
    )
    disable_dropout(policy)

    reference_model = None
    if loss_name in {"dpo", "ipo"}:
        r_dtype = getattr(torch, reference_dtype)
        logger.info("Loading reference model: %s (dtype=%s)", model_name_or_path, reference_dtype)
        reference_model = transformers.AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            cache_dir=cache_dir,
            low_cpu_mem_usage=True,
            torch_dtype=r_dtype,
            **model_kwargs,
        )
        disable_dropout(reference_model)

    # Load SFT checkpoint if provided
    if archive_path is not None:
        logger.info("Loading SFT checkpoint from: %s", archive_path)
        state_dict = torch.load(archive_path, map_location="cpu")
        step = state_dict["step_idx"]
        metrics = state_dict["metrics"]
        logger.info(
            "Loaded weights at step %d with metrics: %s",
            step,
            json.dumps(metrics, indent=2),
        )
        policy.load_state_dict(state_dict["state"])
        if reference_model is not None:
            reference_model.load_state_dict(state_dict["state"])
        logger.info("Successfully loaded pre-trained weights")

    # Load tokenizer
    logger.info("Loading tokenizer: %s", model_name_or_path)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_name_or_path, cache_dir=cache_dir
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return policy, reference_model, tokenizer
