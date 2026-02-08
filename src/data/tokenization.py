"""
Tokenization utilities for preference data.

Handles tokenizing prompt-response pairs for both SFT and DPO training,
including truncation logic and label masking.
"""

import logging
from typing import Callable, Dict, List, Union

import torch
from torch.nn.utils.rnn import pad_sequence

logger = logging.getLogger(__name__)


def tokenize_batch_element(
    prompt: str,
    chosen: str,
    rejected: str,
    truncation_mode: str,
    tokenizer,
    max_length: int,
    max_prompt_length: int,
) -> Dict:
    """Tokenize a single preference example (prompt + chosen/rejected responses).

    Handles truncation when the prompt + response exceeds max_length:
    first truncates the prompt, then the responses if still too long.
    Creates labels with -100 for prompt tokens (ignored in loss computation).

    Args:
        prompt: The prompt text.
        chosen: The preferred response text.
        rejected: The dispreferred response text.
        truncation_mode: How to truncate prompts ('keep_start' or 'keep_end').
        tokenizer: HuggingFace tokenizer instance.
        max_length: Maximum combined length of prompt + response.
        max_prompt_length: Maximum length of the prompt alone.

    Returns:
        Dictionary containing tokenized inputs for chosen and rejected responses,
        with keys like 'chosen_input_ids', 'chosen_attention_mask', 'chosen_labels',
        'rejected_input_ids', etc.
    """
    chosen_tokens = tokenizer(chosen, add_special_tokens=False)
    rejected_tokens = tokenizer(rejected, add_special_tokens=False)
    prompt_tokens = tokenizer(prompt, add_special_tokens=False)

    assert tokenizer.eos_token_id not in prompt_tokens["input_ids"], (
        f"Prompt contains EOS token: {prompt}"
    )
    assert tokenizer.eos_token_id not in chosen_tokens["input_ids"], (
        f"Chosen response contains EOS token: {chosen}"
    )
    assert tokenizer.eos_token_id not in rejected_tokens["input_ids"], (
        f"Rejected response contains EOS token: {rejected}"
    )

    # Append EOS token to responses
    chosen_tokens["input_ids"].append(tokenizer.eos_token_id)
    chosen_tokens["attention_mask"].append(1)
    rejected_tokens["input_ids"].append(tokenizer.eos_token_id)
    rejected_tokens["attention_mask"].append(1)

    longer_response_length = max(
        len(chosen_tokens["input_ids"]), len(rejected_tokens["input_ids"])
    )

    # Truncate prompt if combined sequence is too long
    if len(prompt_tokens["input_ids"]) + longer_response_length > max_length:
        if truncation_mode == "keep_start":
            prompt_tokens = {k: v[:max_prompt_length] for k, v in prompt_tokens.items()}
        elif truncation_mode == "keep_end":
            prompt_tokens = {k: v[-max_prompt_length:] for k, v in prompt_tokens.items()}
        else:
            raise ValueError(f"Unknown truncation mode: {truncation_mode}")

    # Truncate responses if still too long
    if len(prompt_tokens["input_ids"]) + longer_response_length > max_length:
        chosen_tokens = {
            k: v[: max_length - max_prompt_length] for k, v in chosen_tokens.items()
        }
        rejected_tokens = {
            k: v[: max_length - max_prompt_length] for k, v in rejected_tokens.items()
        }

    # Build full sequences (prompt + response) and create labels
    chosen_sequence_tokens = {k: prompt_tokens[k] + chosen_tokens[k] for k in chosen_tokens}
    rejected_sequence_tokens = {
        k: prompt_tokens[k] + rejected_tokens[k] for k in rejected_tokens
    }

    # Labels: -100 for prompt tokens (ignored in loss), actual token IDs for response
    chosen_sequence_tokens["labels"] = chosen_sequence_tokens["input_ids"][:]
    chosen_sequence_tokens["labels"][: len(prompt_tokens["input_ids"])] = [-100] * len(
        prompt_tokens["input_ids"]
    )
    rejected_sequence_tokens["labels"] = rejected_sequence_tokens["input_ids"][:]
    rejected_sequence_tokens["labels"][: len(prompt_tokens["input_ids"])] = [-100] * len(
        prompt_tokens["input_ids"]
    )

    batch = {}
    batch["prompt"] = prompt
    batch["chosen"] = prompt + chosen
    batch["rejected"] = prompt + rejected
    batch["chosen_response_only"] = chosen
    batch["rejected_response_only"] = rejected

    for k, toks in {
        "chosen": chosen_sequence_tokens,
        "rejected": rejected_sequence_tokens,
        "prompt": prompt_tokens,
    }.items():
        for type_key, tokens in toks.items():
            if type_key == "token_type_ids":
                continue
            batch[f"{k}_{type_key}"] = tokens

    return batch


def get_collate_fn(tokenizer) -> Callable[[List[Dict]], Dict[str, Union[List, torch.Tensor]]]:
    """Create a collate function for batching tokenized preference examples.

    Pads sequences to the maximum length in the batch. Prompt sequences are
    left-padded (padding on the left side) for compatibility with causal LMs.

    Args:
        tokenizer: HuggingFace tokenizer instance (used for pad_token_id).

    Returns:
        A collate function suitable for use with DataLoader or manual batching.
    """

    def collate_fn(batch: List[Dict]) -> Dict[str, Union[List, torch.Tensor]]:
        padded_batch = {}
        for k in batch[0].keys():
            if (
                k.endswith("_input_ids")
                or k.endswith("_attention_mask")
                or k.endswith("_labels")
            ):
                # Left-pad prompts, right-pad everything else
                if "prompt" in k:
                    to_pad = [torch.LongTensor(ex[k][::-1]) for ex in batch]
                else:
                    to_pad = [torch.LongTensor(ex[k]) for ex in batch]

                if k.endswith("_input_ids"):
                    padding_value = tokenizer.pad_token_id
                elif k.endswith("_labels"):
                    padding_value = -100
                elif k.endswith("_attention_mask"):
                    padding_value = 0
                else:
                    raise ValueError(f"Unexpected key in batch '{k}'")

                padded_batch[k] = pad_sequence(
                    to_pad, batch_first=True, padding_value=padding_value
                )
                if "prompt" in k:
                    padded_batch[k] = padded_batch[k].flip(dims=[1])
            else:
                padded_batch[k] = [ex[k] for ex in batch]

        return padded_batch

    return collate_fn
