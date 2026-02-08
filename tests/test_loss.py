"""Tests for the DPO loss function."""

import torch
import pytest

from src.training.loss import preference_loss, _get_batch_logps


def test_preference_loss_basic():
    """Test that DPO loss produces valid outputs with correct shapes."""
    batch_size = 4
    policy_chosen_logps = torch.randn(batch_size)
    policy_rejected_logps = torch.randn(batch_size)
    reference_chosen_logps = torch.randn(batch_size)
    reference_rejected_logps = torch.randn(batch_size)

    losses, chosen_rewards, rejected_rewards = preference_loss(
        policy_chosen_logps,
        policy_rejected_logps,
        reference_chosen_logps,
        reference_rejected_logps,
        beta=0.1,
    )

    assert losses.shape == (batch_size,)
    assert chosen_rewards.shape == (batch_size,)
    assert rejected_rewards.shape == (batch_size,)
    assert torch.all(losses >= 0), "DPO losses should be non-negative"


def test_preference_loss_perfect_policy():
    """Test that loss is low when policy strongly prefers chosen over rejected."""
    batch_size = 4
    # Policy strongly prefers chosen
    policy_chosen_logps = torch.zeros(batch_size)
    policy_rejected_logps = torch.full((batch_size,), -10.0)
    # Reference is indifferent
    reference_chosen_logps = torch.full((batch_size,), -5.0)
    reference_rejected_logps = torch.full((batch_size,), -5.0)

    losses, chosen_rewards, rejected_rewards = preference_loss(
        policy_chosen_logps,
        policy_rejected_logps,
        reference_chosen_logps,
        reference_rejected_logps,
        beta=0.1,
    )

    assert torch.all(chosen_rewards > rejected_rewards), (
        "Chosen rewards should exceed rejected rewards for a well-aligned policy"
    )


def test_preference_loss_ipo():
    """Test IPO loss variant produces valid outputs."""
    batch_size = 4
    losses, _, _ = preference_loss(
        torch.randn(batch_size),
        torch.randn(batch_size),
        torch.randn(batch_size),
        torch.randn(batch_size),
        beta=0.1,
        ipo=True,
    )
    assert losses.shape == (batch_size,)


def test_preference_loss_reference_free():
    """Test reference-free mode ignores reference log probs."""
    batch_size = 4
    policy_chosen = torch.randn(batch_size)
    policy_rejected = torch.randn(batch_size)

    # Different reference values should give the same loss in reference-free mode
    losses1, _, _ = preference_loss(
        policy_chosen, policy_rejected,
        torch.randn(batch_size), torch.randn(batch_size),
        beta=0.1, reference_free=True,
    )
    losses2, _, _ = preference_loss(
        policy_chosen, policy_rejected,
        torch.randn(batch_size), torch.randn(batch_size),
        beta=0.1, reference_free=True,
    )
    assert torch.allclose(losses1, losses2), (
        "Reference-free losses should be independent of reference log probs"
    )


def test_get_batch_logps():
    """Test batch log probability computation."""
    batch_size = 2
    seq_length = 5
    vocab_size = 10

    logits = torch.randn(batch_size, seq_length, vocab_size)
    labels = torch.randint(0, vocab_size, (batch_size, seq_length))
    # Mask some tokens
    labels[0, :2] = -100

    logps = _get_batch_logps(logits, labels, average_log_prob=False)
    assert logps.shape == (batch_size,)

    avg_logps = _get_batch_logps(logits, labels, average_log_prob=True)
    assert avg_logps.shape == (batch_size,)
