# VPCLIP: Visual Prior-Guided Prompt Learning for Zero-Shot Anomaly Detection

This repository contains the official implementation of **VPCLIP**, a visual prior-guided prompt learning framework for zero-shot anomaly detection (ZSAD).

## Overview

VPCLIP aims to improve zero-shot anomaly detection by incorporating region-level visual priors into prompt learning during auxiliary training.

The framework consists of two main modules:

- **Mask-Guided Attention Module (MGAM):** Constructs normal-aware and abnormal-aware visual contexts under region-level supervision.
- **Visual-Context Prompt Reweighting (VCPR):** Establishes token-level associations between visual contexts and learnable prompt tokens to guide prompt optimization.

Both modules are used during training and removed during inference. The optimized prompts are retained for zero-shot anomaly detection without additional inference-stage modules.

## Repository Structure

```text
VPCLIP/
├── generate_dataset_json/  # Dataset preparation utilities
├── lib/                    # Core model components
├── logger.py               # Logging utilities
├── loss.py                 # Loss functions
├── metrics.py              # Evaluation metrics
├── prompt_ensemble.py      # Prompt ensemble
├── requirements.txt        # Python dependencies
├── train.py                # Training script
├── train.sh                # Training launcher
├── test.py                 # Evaluation script
├── test.sh                 # Evaluation launcher
├── utils.py                # Utility functions
└── README.md
```

## Installation

Clone this repository:

```bash
git clone https://github.com/lyy70/VPCLIP.git
cd VPCLIP
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Prepare the required datasets and pretrained model weights before training and evaluation.

Dataset configurations and paths should be specified in the corresponding scripts.

## Training

Configure the training settings and dataset paths in `train.sh`, then run:

```bash
bash train.sh
```

## Evaluation

Configure the evaluation settings and checkpoint paths in `test.sh`, then run:

```bash
bash test.sh
```
