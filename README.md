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
The goal of this study project is to evaluate whether LoRA provides better noise resistance than traditional fine-tuning when the training data contains incorrect labels (label noise).
The project includes tools for:
- Loading datasets.
- Fine-tuning model with LoRA or Full Tuning.
- Benchmarking performance across different noise levels and seeds.
- Searching for LoRA configurations.



## Project Structure
```text
lora-noise/
├── data/               # Input data for training and evaluating models
├── src/                # Source code
│   ├── experiments/    # Experiment orchestration
│   │   ├── full_vs_lora.py        # Compares Full Tuning vs Fine-tuning with LoRA
│   │   ├── lora_noise_vs_clean.py  # Compares training on Noisy vs Clean labels
│   │   ├── lora_parameters.py      # LoRA hyperparameters search
│   │   ├── run_seed.py             # Runs experiments across multiple seeds
│   ├── model/          # Core model training scripts
│   │   ├── NOISE_lora.py   # LoRA training and evaluation
│   │   └── NOISE_bert.py   # Full BERT fine-tuning
│   └── utils/          # Utility functions
│       ├── mydataloader.py        # Custom Dataset and DataLoader
│       ├── importer.py            # Dynamic script importing
│       ├── noisy_datasets_creator.py # Noisy dataset generation
│       └── seed.py                # Reproducibility utilities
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

You can generate noisy datasets using `src/utils/noisy_datasets_creator.py`.
Before, you need to extract the data by unpacking `data/NoisyAG-News.zip`.

## Usage
All the commands should be executed from the project root.
### Single Training Runs
You can run individual training sessions using the scripts in `src/model/`.

**LoRA Training:**
```bash
python -m src.model.NOISE_lora
python -m src.model.NOISE_lora --train-data-path path/to/train.csv --val-data-path path/to/val.csv --test-data-path path/to/test.csv --rank 8 --lora-alpha 16
```

**Full BERT Tuning:**
```bash
python -m src.model.NOISE_bert
python -m src.model.NOISE_bert --train-data-path path/to/train.csv --val-data-path path/to/val.csv --test-data-path path/to/test.csv
```

### Running Experiments
The scripts in `src/experiments/` automate multiple runs across different seeds and noise levels. All experiments should be executed from the project root.

**Compare Full vs LoRA:**
```bash
python -m src.experiments.full_vs_lora
#to run with small files when called from project root
python -m src.experiments.full_vs_lora  --train-data-prefix ./data/samples400train --val-data-prefix ./data/samples100val --test-data-path ./data/samplesTest76.csv
```

**Evaluate Noise Impact on LoRA:**
```bash
python -m src.experiments.lora_noise_vs_clean
#to run with small files
python -m src.experiments.lora_noise_vs_clean --train-data-prefix ./data/samples400train --val-data-prefix ./data/samples100val --test-data-path ./data/samplesTest76.csv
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

### `experiment_cache`
Experiments automatically cache results in the `experiment_cache/` directory in the project root to avoid redundant computations when re-running benchmarks.
