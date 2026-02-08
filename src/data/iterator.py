"""
Batch iterator for preference datasets.

Produces batches of tokenized preference pairs for DPO or SFT training,
handling epoch management, shuffling, and example counting.
"""

import logging
import random
from typing import Dict, Iterator, List, Optional

import datasets
import numpy as np

from src.data.datasets import get_dataset
from src.data.tokenization import get_collate_fn, tokenize_batch_element
from src.utils.helpers import TemporarilySeededRandom

logger = logging.getLogger(__name__)


def get_batch_iterator(
    names: List[str],
    tokenizer,
    split: str = "train",
    batch_size: int = 1,
    shuffle: bool = True,
    max_length: int = 512,
    max_prompt_length: int = 128,
    sft_mode: bool = False,
    n_epochs: Optional[int] = None,
    n_examples: Optional[int] = None,
    seed: int = 0,
    silent: bool = False,
    cache_dir: Optional[str] = None,
) -> Iterator[Dict]:
    """Create an iterator over batches of tokenized preference data.

    Yields batches of preference pairs (or SFT targets) until the specified
    number of epochs or examples is reached.

    Args:
        names: Dataset names to load and combine (e.g., ['hh', 'shp']).
        tokenizer: HuggingFace tokenizer instance.
        split: Dataset split ('train' or 'test').
        batch_size: Number of examples per batch.
        shuffle: Whether to shuffle data after each epoch.
        max_length: Maximum combined sequence length (prompt + response).
        max_prompt_length: Maximum prompt length.
        sft_mode: If True, yield only chosen responses (for SFT training).
            If False, yield chosen/rejected pairs (for DPO training).
        n_epochs: Number of epochs to iterate. Must specify this or n_examples.
        n_examples: Number of examples to iterate. Must specify this or n_epochs.
        seed: Random seed for reproducibility.
        silent: If True, suppress progress bars and logging.
        cache_dir: Directory to cache downloaded datasets.

    Yields:
        Batches as dictionaries of padded tensors with keys like
        'chosen_input_ids', 'rejected_input_ids', etc.
    """
    assert n_epochs is not None or n_examples is not None, (
        "Must specify either n_epochs or n_examples"
    )
    if silent:
        datasets.logging.disable_progress_bar()
        datasets.logging.set_verbosity_error()

    with TemporarilySeededRandom(seed):
        permutation_seeds = iter(np.random.randint(0, 2**32, size=1000000))
        flat_data = []
        for name in names:
            truncation_mode = "keep_end" if name == "hh" else "keep_start"
            for prompt, data in get_dataset(name, split, silent=silent, cache_dir=cache_dir).items():
                flat_data.append(
                    (prompt, data["responses"], data["pairs"], data["sft_target"], truncation_mode)
                )

    collate_fn = get_collate_fn(tokenizer)

    epoch_idx = 0
    example_idx = 0
    done = False

    while True:
        if n_epochs is not None and epoch_idx >= n_epochs:
            if not silent:
                logger.info("Finished generating %d epochs on %s split", n_epochs, split)
            break
        if shuffle:
            with TemporarilySeededRandom(next(permutation_seeds)):
                random.shuffle(flat_data)

        batch = []
        for prompt, responses, pairs, sft_target, truncation_mode in flat_data:
            if done:
                break
            if sft_mode:
                batch_element = tokenize_batch_element(
                    prompt, sft_target, sft_target, truncation_mode,
                    tokenizer, max_length, max_prompt_length,
                )
                batch_element = {k: v for k, v in batch_element.items() if "rejected" not in k}
                batch.append(batch_element)
                example_idx += 1
                if len(batch) == batch_size:
                    yield collate_fn(batch)
                    if n_examples is not None and example_idx >= n_examples:
                        if not silent:
                            logger.info(
                                "Finished generating %d examples on %s split",
                                n_examples, split,
                            )
                        done = True
                    batch = []
            else:
                for p in pairs:
                    if done:
                        break
                    batch_element = tokenize_batch_element(
                        prompt, responses[p[0]], responses[p[1]], truncation_mode,
                        tokenizer, max_length, max_prompt_length,
                    )
                    batch.append(batch_element)
                    example_idx += 1
                    if len(batch) == batch_size:
                        yield collate_fn(batch)
                        if n_examples is not None and example_idx >= n_examples:
                            if not silent:
                                logger.info(
                                    "Finished generating %d examples on %s split",
                                    n_examples, split,
                                )
                            done = True
                        batch = []
        if done:
            break

        epoch_idx += 1
