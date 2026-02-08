"""Training logic for DPO preference optimization."""

from src.training.loss import preference_loss
from src.training.trainer import DPOTrainer

__all__ = ["preference_loss", "DPOTrainer"]
