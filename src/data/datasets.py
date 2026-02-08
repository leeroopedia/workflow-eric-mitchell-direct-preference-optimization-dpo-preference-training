"""
Preference dataset loaders for DPO training.

Supports three datasets out of the box:
  - hh: Anthropic Helpful-Harmless (Anthropic/hh-rlhf)
  - shp: Stanford Human Preferences (stanfordnlp/SHP)
  - se: StackExchange Preferences (HuggingFaceH4/stack-exchange-preferences)

Each loader returns data in a canonical format:
    {
        prompt_string: {
            'responses': List[str],
            'pairs': List[Tuple[int, int]],  # (winner_idx, loser_idx)
            'sft_target': str                # best response for SFT
        },
        ...
    }
"""

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union

import datasets
import tqdm
from bs4 import BeautifulSoup, NavigableString

logger = logging.getLogger(__name__)


def extract_anthropic_prompt(prompt_and_response: str) -> str:
    """Extract the prompt from an Anthropic HH-format string.

    The prompt ends at the last occurrence of '\\n\\nAssistant:'.

    Args:
        prompt_and_response: Full conversation string containing prompt and response.

    Returns:
        The prompt portion of the string, including the trailing '\\n\\nAssistant:'.
    """
    search_term = "\n\nAssistant:"
    search_term_idx = prompt_and_response.rfind(search_term)
    assert search_term_idx != -1, f"Prompt and response does not contain '{search_term}'"
    return prompt_and_response[: search_term_idx + len(search_term)]


def strip_html_tags(html_string: str) -> str:
    """Strip HTML tags from a string, preserving <code> blocks.

    Args:
        html_string: Raw HTML string from StackExchange.

    Returns:
        Cleaned text with code blocks preserved.
    """
    soup = BeautifulSoup(html_string, "html.parser")
    text = []
    for element in soup.children:
        if isinstance(element, NavigableString):
            continue
        if element.name == "p":
            text.append(
                "".join(
                    child.string
                    for child in element.children
                    if isinstance(child, NavigableString)
                )
            )
        elif element.name == "pre":
            for code in element.find_all("code"):
                text.append("<code>" + code.get_text() + "</code>")
        elif element.name == "code":
            text.append("<code>" + element.get_text() + "</code>")
    return "\n\n".join(text)


def get_hh(
    split: str,
    silent: bool = False,
    cache_dir: Optional[str] = None,
) -> Dict[str, Dict[str, Union[List[Tuple[int, int]], List[str], str]]]:
    """Load the Anthropic Helpful-Harmless dataset.

    Args:
        split: Dataset split, either 'train' or 'test'.
        silent: If True, suppress progress bars.
        cache_dir: Directory to cache the downloaded dataset.

    Returns:
        Dictionary mapping prompts to their responses, preference pairs, and SFT targets.
    """
    logger.info("Loading HH dataset (%s split) from HuggingFace...", split)
    dataset = datasets.load_dataset("Anthropic/hh-rlhf", split=split, cache_dir=cache_dir)
    logger.info("Loaded %d examples", len(dataset))

    def split_prompt_and_responses(ex):
        prompt = extract_anthropic_prompt(ex["chosen"])
        chosen_response = ex["chosen"][len(prompt) :]
        rejected_response = ex["rejected"][len(prompt) :]
        return prompt, chosen_response, rejected_response

    data = defaultdict(lambda: defaultdict(list))
    for row in tqdm.tqdm(dataset, desc="Processing HH", disable=silent):
        prompt, chosen, rejected = split_prompt_and_responses(row)
        responses = [chosen, rejected]
        n_responses = len(data[prompt]["responses"])
        data[prompt]["pairs"].append((n_responses, n_responses + 1))
        data[prompt]["responses"].extend(responses)
        data[prompt]["sft_target"] = chosen

    return data


def get_shp(
    split: str,
    silent: bool = False,
    cache_dir: Optional[str] = None,
) -> Dict[str, Dict[str, Union[List[Tuple[int, int]], List[str], str]]]:
    """Load the Stanford Human Preferences dataset.

    Filters preference pairs to only keep those where the score ratio is at least 2.

    Args:
        split: Dataset split, either 'train' or 'test'.
        silent: If True, suppress progress bars.
        cache_dir: Directory to cache the downloaded dataset.

    Returns:
        Dictionary mapping prompts to their responses, preference pairs, and SFT targets.
    """
    logger.info("Loading SHP dataset (%s split) from HuggingFace...", split)
    dataset = datasets.load_dataset("stanfordnlp/SHP", split=split, cache_dir=cache_dir)
    logger.info("Loaded %d examples", len(dataset))

    data = defaultdict(lambda: defaultdict(list))
    for row in tqdm.tqdm(dataset, desc="Processing SHP", disable=silent):
        prompt = "\n\nHuman: " + row["history"] + "\n\nAssistant:"
        responses = [" " + row["human_ref_A"], " " + row["human_ref_B"]]
        scores = [row["score_A"], row["score_B"]]
        if prompt in data:
            n_responses = len(data[prompt]["responses"])
        else:
            n_responses = 0
        score_ratio = max(scores[0] / scores[1], scores[1] / scores[0])
        if score_ratio < 2:
            continue

        data[prompt]["pairs"].append(
            (n_responses, n_responses + 1) if row["labels"] == 1 else (n_responses + 1, n_responses)
        )
        data[prompt]["responses"].extend(responses)
        data[prompt]["scores"].extend(scores)

    for prompt in data:
        data[prompt]["sft_target"] = max(
            data[prompt]["responses"],
            key=lambda x: data[prompt]["scores"][data[prompt]["responses"].index(x)],
        )
        del data[prompt]["scores"]

    return data


def get_se(
    split: str,
    silent: bool = False,
    cache_dir: Optional[str] = None,
) -> Dict[str, Dict[str, Union[List[Tuple[int, int]], List[str], str]]]:
    """Load the StackExchange Preferences dataset.

    HTML tags are stripped from responses (except <code> blocks).

    Args:
        split: Dataset split, either 'train' or 'test'.
        silent: If True, suppress progress bars.
        cache_dir: Directory to cache the downloaded dataset.

    Returns:
        Dictionary mapping prompts to their responses, preference pairs, and SFT targets.
    """
    logger.info("Loading SE dataset (%s split) from HuggingFace...", split)
    dataset = datasets.load_dataset(
        "HuggingFaceH4/stack-exchange-preferences", cache_dir=cache_dir
    )["train"]
    logger.info("Loaded %d examples", len(dataset))

    # Shuffle and split: 1% for test, 99% for train
    dataset = dataset.shuffle(seed=42)
    if split == "test":
        dataset = dataset.select(range(int(len(dataset) * 0.01)))
    else:
        dataset = dataset.select(range(int(len(dataset) * 0.01), len(dataset)))

    def strip_html(x):
        x["question"] = strip_html_tags(x["question"])
        for a in x["answers"]:
            a["text"] = strip_html_tags(a["text"])
        return x

    dataset = dataset.map(strip_html, num_proc=64)

    data = defaultdict(dict)
    for row in tqdm.tqdm(dataset, desc="Processing SE", disable=silent):
        prompt = "\n\nHuman: " + row["question"] + "\n\nAssistant:"
        responses = [" " + a["text"] for a in row["answers"]]
        scores = [a["pm_score"] for a in row["answers"]]

        pairs = []
        for i in range(len(responses)):
            for j in range(i + 1, len(responses)):
                pairs.append((i, j) if scores[i] > scores[j] else (j, i))

        data[prompt]["responses"] = responses
        data[prompt]["pairs"] = pairs
        data[prompt]["sft_target"] = max(responses, key=lambda x: scores[responses.index(x)])

    return data


def get_dataset(
    name: str,
    split: str,
    silent: bool = False,
    cache_dir: Optional[str] = None,
) -> Dict:
    """Load a preference dataset by name.

    Supported datasets: 'hh', 'shp', 'se'.

    Args:
        name: Dataset identifier.
        split: Dataset split ('train' or 'test').
        silent: If True, suppress progress bars.
        cache_dir: Directory to cache the downloaded dataset.

    Returns:
        Dictionary in canonical preference format.

    Raises:
        ValueError: If the dataset name is not recognized.
    """
    if name == "shp":
        data = get_shp(split, silent=silent, cache_dir=cache_dir)
    elif name == "hh":
        data = get_hh(split, silent=silent, cache_dir=cache_dir)
    elif name == "se":
        data = get_se(split, silent=silent, cache_dir=cache_dir)
    else:
        raise ValueError(
            f"Unknown dataset '{name}'. Supported datasets: 'hh', 'shp', 'se'"
        )

    assert set(list(data.values())[0].keys()) == {
        "responses",
        "pairs",
        "sft_target",
    }, f"Unexpected keys in dataset: {list(list(data.values())[0].keys())}"

    return data
