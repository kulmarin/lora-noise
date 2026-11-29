# LoRA Noise Project

This project investigates the performance and robustness 
of **LoRA (Low-Rank Adaptation)** and **Full Fine-Tuning** 
in the presence of **noisy labels**. 

## Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Data](#data)
- [Usage](#usage)
    - [Single Training Runs](#single-training-runs)
    - [Running Experiments](#running-experiments)
- [Key Components](#key-components)

## Overview
The goal of this study project is to evaluate whether LoRA provides better 
generalization or noise resistance than traditional full parameter fine-tuning 
when the training data contains incorrect labels (label noise). The project 
includes tools for:
- Creating noisy versions of datasets.
- Fine-tuning models with LoRA or Full Tuning.
- Benchmarking performance across different noise levels and seeds.
- Automated hyperparameter search for LoRA configurations.

## Project Structure
```text
lora-noise/
├── data/               # Project-level data storage
├── src/                # Source code
│   ├── NOISE/          # Core training scripts
│   │   ├── NOISE_lora.py   # LoRA training and evaluation
│   │   └── NOISE_bert.py   # Full BERT fine-tuning
│   ├── experiments/    # Experiment orchestration
│   │   ├── full_vs_lora.py        # Compares Full Tuning vs LoRA
│   │   ├── lora_noise_vs_clean.py  # Compares training on Noisy vs Clean labels
│   │   ├── lora_parameters.py      # LoRA hyperparameter search
│   │   └── results/               # CSV outputs of experiments
│   ├── models/         # Model architectures and wrappers
│   │   └── lora_wrapper.py        # Custom LoRA integration
│   ├── utils/          # Utility functions
│   │   ├── mydataloader.py        # Custom Dataset and DataLoader
│   │   ├── importer.py            # Dynamic script importing
│   │   └── seed.py                # Reproducibility utilities
│   └── data/           # Data generation scripts
│       └── noisy_datasets_creator.py
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## Installation
Ensure you have Python 3.11+ installed. Install dependencies using:
```bash
pip install -r requirements.txt
```

## Data
The project uses CSV files for training and evaluation. The expected columns are:
- `text`: The input text.
- `label`: The (potentially noisy) label.
- `gt`: The ground truth (clean) label.

You can generate noisy datasets using `src/data/noisy_datasets_creator.py`.

## Usage

### Single Training Runs
You can run individual training sessions using the scripts in `src/NOISE/`.

**LoRA Training:**
```bash
python src/NOISE/NOISE_lora.py
python src/NOISE/NOISE_lora.py --train-data-path path/to/train.csv --val-data-path path/to/val.csv --test-data-path path/to/test.csv --rank 8 --lora-alpha 16
```

**Full BERT Tuning:**
```bash
python src/NOISE/NOISE_bert.py
python src/NOISE/NOISE_bert.py --train-data-path path/to/train.csv --val-data-path path/to/val.csv --test-data-path path/to/test.csv
```

### Running Experiments
The scripts in `src/experiments/` automate multiple runs across different seeds and noise levels.

**Compare Full vs LoRA:**
```bash
python src/experiments/full_vs_lora.py
#to run with small files
python src/experiments/full_vs_lora.py  --train-data-prefix ../../data/samples400train --val-data-prefix ../../data/samples100val --test-data-path ../../data/samplesTest76.csv
```

**Evaluate Noise Impact on LoRA:**
```bash
python src/experiments/lora_noise_vs_clean.py
#to run with small files
python src/experiments/lora_noise_vs_clean.py --train-data-prefix ../../data/samples400train --val-data-prefix ../../data/samples100val --test-data-path ../../data/samplesTest76.csv
```
*Note: These scripts use `src/utils/importer.py` to dynamically load the core training logic.*

## Key Components

### `NOISE_lora.py`
The main entry point for LoRA experiments. It handles:
- LoRA-wrapped model creation using the `peft` library.
- Training loops with evaluation and caching.
- Argument parsing for hyperparameters (`rank`, `alpha`, `dropout`).

### `mydataloader.py`
A data loader that uses `csv.Sniffer` to automatically detect delimiters and `pandas` for efficient CSV parsing. It provides a `NoiseDataset` that yields `input_ids`, `attention_mask`, `noisy_label`, and `clean_label`.

### `lora_wrapper.py`
Contains helper classes and functions to wrap base Transformers models with LoRA layers, specifically targeting `Query` and `Value` projections in the attention mechanism.

### `experiment_cache`
Experiments automatically cache results in `src/experiments/experiment_cache` to avoid redundant computations when re-running benchmarks.
