VPCLIP: Visual Prior-Guided Prompt Learning for Zero-Shot Anomaly Detection

This repository provides the official implementation of VPCLIP, a visual prior-guided prompt learning framework for zero-shot anomaly detection (ZSAD).

VPCLIP introduces two key modules:

MGAM (Mask-Guided Attention Module): Constructs normal-aware and abnormal-aware visual contexts using region-level supervision.

VCPR (Visual-Context Prompt Reweighting): Establishes token-level associations between visual contexts and learnable prompt tokens.

These modules guide prompt optimization during training without introducing additional modules during inference.

Repository Structure

VPCLIP/
├── backbone/              # Backbone models
├── checkpoint/            # Model checkpoints
├── generate_dataset_json/ # Dataset preparation
├── lib/                   # Model and utility modules
├── logger.py
├── loss.py
├── metrics.py
├── prompt_ensemble.py
├── requirements.txt
├── train.py               # Training script
├── train.sh               # Training launcher
├── test.py                # Testing script
├── test.sh                # Testing launcher
└── utils.py

Installation

Clone the repository:

git clone https://github.com/lyy70/VPCLIP.git
cd VPCLIP

Install the required dependencies:

pip install -r requirements.txt

Dataset Preparation

Prepare the datasets and pretrained backbone weights before running the experiments.

Please configure the corresponding dataset and checkpoint paths in the scripts.

Usage

Training

bash train.sh

Testing

bash test.sh

Please check the script configurations before execution.

Acknowledgement

We thank the authors of previous works for their contributions to zero-shot anomaly detection and vision-language learning.
