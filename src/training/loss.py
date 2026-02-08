"""
DPO loss functions.

Implements the core DPO loss (Equation 7 of Rafailov et al., 2023),
conservative DPO (cDPO), and IPO (Identity Preference Optimization) variants.
"""

import logging
from typing import Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def preference_loss(
    policy_chosen_logps: torch.FloatTensor,
    policy_rejected_logps: torch.FloatTensor,
    reference_chosen_logps: torch.FloatTensor,
    reference_rejected_logps: torch.FloatTensor,
    beta: float,
    label_smoothing: float = 0.0,
    ipo: bool = False,
    reference_free: bool = False,
) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
    """Compute the DPO loss for a batch of policy and reference model log probabilities.

    Supports three loss variants:
      - Standard DPO (Eq. 7 of https://arxiv.org/pdf/2305.18290.pdf)
      - Conservative DPO with label smoothing (https://ericmitchell.ai/cdpo.pdf)
      - IPO (Eq. 17 of https://arxiv.org/pdf/2310.12036v2.pdf)

    Args:
        policy_chosen_logps: Log probs of the policy for chosen responses. Shape: (batch_size,)
        policy_rejected_logps: Log probs of the policy for rejected responses. Shape: (batch_size,)
        reference_chosen_logps: Log probs of the reference for chosen responses. Shape: (batch_size,)
        reference_rejected_logps: Log probs of the reference for rejected responses. Shape: (batch_size,)
        beta: Temperature parameter controlling deviation from reference policy.
            Typical range: 0.1 to 0.5. Lower values allow more deviation.
        label_smoothing: Conservative DPO noise parameter. Assumes preferences
            are noisy (flipped with this probability). 0 gives standard DPO.
        ipo: If True, use IPO loss instead of DPO loss.
        reference_free: If True, assume a uniform reference distribution
            (ignore reference model log probs).

    Returns:
        Tuple of (losses, chosen_rewards, rejected_rewards), each shape (batch_size,).
    """
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps

    if reference_free:
        ref_logratios = 0

    logits = pi_logratios - ref_logratios

    if ipo:
        # IPO loss: Eq. 17 of https://arxiv.org/pdf/2310.12036v2.pdf
        losses = (logits - 1 / (2 * beta)) ** 2
    else:
        # DPO loss with optional label smoothing (conservative DPO)
        # Eq. 3 of https://ericmitchell.ai/cdpo.pdf
        # label_smoothing=0 gives original DPO (Eq. 7 of the DPO paper)
        losses = (
            -F.logsigmoid(beta * logits) * (1 - label_smoothing)
            - F.logsigmoid(-beta * logits) * label_smoothing
        )

    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()

    return losses, chosen_rewards, rejected_rewards


def _get_batch_logps(
    logits: torch.FloatTensor,
    labels: torch.LongTensor,
    average_log_prob: bool = False,
) -> torch.FloatTensor:
    """Compute per-example log probabilities of labels under model logits.

    Args:
        logits: Model output logits. Shape: (batch_size, seq_length, vocab_size)
        labels: Token labels. Tokens with value -100 are masked. Shape: (batch_size, seq_length)
        average_log_prob: If True, return average log prob per non-masked token.
            Otherwise, return sum of log probs.

    Returns:
        Per-example log probabilities. Shape: (batch_size,)
    """
    assert logits.shape[:-1] == labels.shape

    labels = labels[:, 1:].clone()
    logits = logits[:, :-1, :]
    loss_mask = labels != -100

    # Replace -100 with 0 for gather (values will be masked out)
    labels[labels == -100] = 0

    per_token_logps = torch.gather(
        logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)
    ).squeeze(2)

    if average_log_prob:
        return (per_token_logps * loss_mask).sum(-1) / loss_mask.sum(-1)
    else:
        return (per_token_logps * loss_mask).sum(-1)
