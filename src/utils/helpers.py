"""
General utility functions for DPO training.

Includes tensor manipulation, random seed management, and formatting helpers.
"""

import random
from typing import Dict, Union

import numpy as np
import torch


class TemporarilySeededRandom:
    """Context manager that temporarily sets the random seed and restores state on exit.

    Useful for reproducible data shuffling without affecting the global random state.

    Args:
        seed: The random seed to use within the context.

    Example:
        >>> with TemporarilySeededRandom(42):
        ...     values = [random.random() for _ in range(5)]
    """

    def __init__(self, seed: int):
        self.seed = seed
        self.stored_state = None
        self.stored_np_state = None

    def __enter__(self):
        self.stored_state = random.getstate()
        self.stored_np_state = np.random.get_state()
        random.seed(self.seed)
        np.random.seed(self.seed)

    def __exit__(self, exc_type, exc_value, traceback):
        random.setstate(self.stored_state)
        np.random.set_state(self.stored_np_state)


def pad_to_length(
    tensor: torch.Tensor,
    length: int,
    pad_value: Union[int, float],
    dim: int = -1,
) -> torch.Tensor:
    """Pad a tensor to a target length along a given dimension.

    Args:
        tensor: Input tensor to pad.
        length: Target length.
        pad_value: Value to use for padding.
        dim: Dimension along which to pad (default: -1).

    Returns:
        Padded tensor, or the original tensor if already at or beyond target length.
    """
    if tensor.size(dim) >= length:
        return tensor
    pad_size = list(tensor.shape)
    pad_size[dim] = length - tensor.size(dim)
    return torch.cat(
        [tensor, pad_value * torch.ones(*pad_size, dtype=tensor.dtype, device=tensor.device)],
        dim=dim,
    )


def slice_and_move_batch_for_device(
    batch: Dict,
    rank: int,
    world_size: int,
    device: Union[int, str],
) -> Dict:
    """Slice a batch for a specific device in a multi-GPU setup.

    Divides the batch evenly across world_size processes and moves tensors
    to the specified device.

    Args:
        batch: Dictionary of tensors and lists.
        rank: Current process rank (0-indexed).
        world_size: Total number of processes.
        device: Target device (e.g., 0 for 'cuda:0').

    Returns:
        Sliced batch with tensors moved to the target device.
    """
    chunk_size = len(list(batch.values())[0]) // world_size
    start = chunk_size * rank
    end = chunk_size * (rank + 1)
    sliced = {k: v[start:end] for k, v in batch.items()}
    on_device = {
        k: (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in sliced.items()
    }
    return on_device


def formatted_dict(d: Dict) -> Dict:
    """Format a dictionary for readable logging output.

    Floats are formatted to 5 significant figures.

    Args:
        d: Dictionary to format.

    Returns:
        Dictionary with formatted float values.
    """
    return {k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in d.items()}
