# DPO Preference Training

> Train language models from human preference data using Direct Preference Optimization, bypassing the need for a separate reward model.

## Overview

### What is this?

This workflow implements Direct Preference Optimization (DPO) for aligning language models with human preferences. Instead of the traditional RLHF pipeline (which requires training a reward model and then running PPO), DPO directly optimizes the language model policy using pairs of preferred and dispreferred responses. The result is a simpler, more stable training process that achieves comparable alignment quality.

### Why use this?

Traditional RLHF requires three separate stages: SFT, reward model training, and RL fine-tuning. DPO collapses the last two stages into a single supervised learning objective. This means:

- **No reward model needed** -- saves GPU memory and training time
- **More stable training** -- no RL instabilities (reward hacking, mode collapse)
- **Simpler pipeline** -- just two stages (SFT then DPO) instead of three

### When to use this?

Use this workflow when you want to:
- Align a pre-trained language model with human preferences
- Fine-tune a model to produce outputs that humans rate more highly
- Implement preference learning without the complexity of PPO/RLHF

**Example use cases:**
- Training a helpful and harmless conversational assistant
- Aligning code generation models with developer preferences
- Fine-tuning summarization models based on human quality judgments

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ with CUDA support (for GPU training)
- At least 16GB GPU memory for GPT-2 scale models
- At least 48GB GPU memory for Pythia-2.8B scale models (requires two model copies)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-eric-mitchell-direct-preference-optimization-dpo-preference-training.git
cd workflow-eric-mitchell-direct-preference-optimization-dpo-preference-training
pip install -r requirements.txt
```

### Basic Usage

The DPO training pipeline has two stages:

**Stage 1: Supervised Fine-Tuning (SFT)**
```bash
python scripts/train.py --config config/default.yaml \
    --loss.name sft \
    --exp_name my_sft_run
```

**Stage 2: DPO Preference Training**
```bash
python scripts/train.py --config config/default.yaml \
    --loss.name dpo \
    --loss.beta 0.1 \
    --model.archive outputs/my_sft_run/LATEST/policy.pt \
    --exp_name my_dpo_run
```

---

## Project Structure

```
workflow-eric-mitchell-direct-preference-optimization-dpo-preference-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                    # Default training configuration
│   └── experiments/
│       ├── dpo_pythia28_hh.yaml        # Pythia-2.8B DPO on Anthropic HH
│       └── sft_gpt2_hh.yaml           # GPT-2 SFT on Anthropic HH
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── datasets.py                 # Dataset loaders (HH, SHP, StackExchange)
│   │   ├── tokenization.py             # Tokenization and collation utilities
│   │   └── iterator.py                 # Batch iterator with epoch management
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py                   # Model loading, dropout disabling, checkpoint handling
│   ├── training/
│   │   ├── __init__.py
│   │   ├── loss.py                     # DPO/IPO/cDPO loss functions
│   │   └── trainer.py                  # Training loop, evaluation, checkpointing
│   └── utils/
│       ├── __init__.py
│       └── helpers.py                  # Tensor utilities, seeded randomness, formatting
├── scripts/
│   ├── train.py                        # Main training entry point
│   └── evaluate.py                     # Evaluation and metrics computation
└── tests/
    ├── __init__.py
    └── test_loss.py                    # Unit tests for loss functions
```

**Why this structure?** This is an ML training workflow, so the code is organized following standard ML project conventions: data handling, model management, and training logic are separated into distinct modules. The `config/` directory uses YAML files for reproducible experiments, and `scripts/` provides clear entry points that compose the library modules.

---

## Configuration

All training parameters are controlled via YAML config files. Use `config/default.yaml` as a starting point, or create experiment-specific configs under `config/experiments/`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `loss.name` | Loss function: `dpo`, `ipo`, or `sft` | `dpo` |
| `loss.beta` | DPO temperature (KL divergence strength) | `0.1` |
| `loss.label_smoothing` | Conservative DPO noise (0 = standard DPO) | `0.0` |
| `loss.reference_free` | Use uniform reference instead of loaded model | `false` |
| `model.name_or_path` | HuggingFace model ID or local path | `gpt2` |
| `model.archive` | Path to SFT checkpoint for DPO training | `null` |
| `model.policy_dtype` | Torch dtype for trainable policy | `float32` |
| `model.reference_dtype` | Torch dtype for frozen reference model | `float16` |
| `batch_size` | Training batch size | `4` |
| `lr` | Learning rate | `5e-7` |
| `n_epochs` | Number of training epochs | `1` |
| `eval_every` | Evaluate every N examples | `20000` |
| `datasets` | List of datasets to train on | `[hh]` |

### CLI Overrides

Override any config parameter from the command line:

```bash
python scripts/train.py --config config/default.yaml \
    --model.name_or_path gpt2-large \
    --batch_size 8 \
    --lr 1e-6 \
    --loss.beta 0.5
```

---

## Detailed Usage

### Step-by-Step Guide

#### 1. SFT Checkpoint Preparation

DPO training requires a supervised fine-tuned (SFT) checkpoint as the starting point. Both the trainable policy and the frozen reference model are initialized from these weights.

```bash
python scripts/train.py --config config/experiments/sft_gpt2_hh.yaml
```

The SFT checkpoint will be saved to `outputs/<exp_name>/LATEST/policy.pt`.

#### 2. DPO Training

With an SFT checkpoint in hand, run DPO training:

```bash
python scripts/train.py --config config/default.yaml \
    --loss.name dpo \
    --loss.beta 0.1 \
    --model.archive outputs/sft_gpt2_hh/LATEST/policy.pt \
    --exp_name dpo_gpt2_hh
```

During training, the following metrics are tracked:
- **reward_accuracy**: Fraction of examples where the policy assigns higher reward to the chosen response (should increase toward 1.0)
- **reward_margin**: Average difference between chosen and rejected rewards (should increase)
- **loss/train**: DPO training loss (should decrease)

#### 3. Evaluation

Evaluate a trained checkpoint:

```bash
python scripts/evaluate.py --config config/default.yaml \
    --checkpoint outputs/dpo_gpt2_hh/LATEST/policy.pt \
    --n-examples 512 \
    --output results.json
```

### Loss Variants

| Variant | Flag | Description |
|---------|------|-------------|
| **Standard DPO** | `--loss.name dpo` | Original DPO loss (Rafailov et al., 2023) |
| **Conservative DPO** | `--loss.name dpo --loss.label_smoothing 0.1` | Robust to noisy preferences |
| **IPO** | `--loss.name ipo` | Identity Preference Optimization (Azar et al., 2023) |
| **Reference-free** | `--loss.reference_free true` | Uses uniform reference distribution |

### Supported Datasets

| Dataset | Key | Description |
|---------|-----|-------------|
| Anthropic HH | `hh` | Helpful-Harmless conversations with preference pairs |
| Stanford HP | `shp` | Reddit-based human preferences (score ratio >= 2) |
| StackExchange | `se` | Q&A preferences based on answer scores |

Combine multiple datasets: `--datasets "[hh, shp]"`

### Weights & Biases Integration

Enable W&B logging for experiment tracking:

```bash
python scripts/train.py --config config/default.yaml \
    --wandb.enabled true \
    --wandb.project my-dpo-project
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Organization

- **`src/data/`**: Dataset loading follows a canonical format where each prompt maps to responses, preference pairs, and an SFT target. New datasets can be added by implementing a loader function in `datasets.py`.
- **`src/training/loss.py`**: Pure functions for loss computation, separated from the training loop for testability.
- **`src/training/trainer.py`**: The `DPOTrainer` class orchestrates the full training loop, calling into loss functions and data iterators.

---

## References

- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) (Rafailov et al., 2023)
- [Conservative DPO (cDPO)](https://ericmitchell.ai/cdpo.pdf) -- Label smoothing variant for noisy preferences
- [A General Theoretical Paradigm to Understand Learning from Human Feedback (IPO)](https://arxiv.org/abs/2310.12036) (Azar et al., 2023)
- [Original implementation](https://github.com/eric-mitchell/direct-preference-optimization)

---

## License

This project is based on the [DPO reference implementation](https://github.com/eric-mitchell/direct-preference-optimization) by Eric Mitchell. Please refer to the original repository for license terms.
