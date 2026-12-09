# SANS
(AAAI 2027) Towards Robust Noisy Partial Label Learning via Sample-Adaptive Noise Separation

## Introduction

Noisy partial-label learning allows the ground-truth label to be absent from the observed candidate label set, making candidate-set reliability estimation particularly challenging.

We propose **SANS**, a plug-and-play framework that uses sample-adaptive, neighborhood-aware noise separation to identify unreliable candidate sets and reconstruct candidate labels. SANS estimates candidate-set reliability through local semantic consistency without requiring a predefined noise rate.

The framework includes:

- Sample-adaptive noise separation using granular-ball neighborhoods.
- Candidate-label reconstruction based on high-confidence regions.
- Adaptive pruning and granular-ball consistency compensation.
- Integration with different partial-label learning backbones.

## Repository Structure

```text
.
├── algorithms/          # SANS algorithm
├── backbone/            # Neural network architectures
├── dataset/             # Dataset loading and preprocessing
├── model/               # Partial-label learning backbones
├── text_classes/        # Text descriptions of dataset classes
├── utils/               # Training and evaluation utilities
├── configs/             # Experiment configurations
├── main.py              # Training entry point
├── requirements.txt     # Python dependencies
└── README.md
```

## Installation

Create a Python environment and install the dependencies:

```bash
conda create -n sans python=3.10
conda activate sans
pip install -r requirements.txt
```

Install a PyTorch build compatible with your CUDA environment if necessary.

## Data Preparation

Place datasets under the directory specified by `--data-dir`. The default training examples below use:

```text
./data/
```

Some datasets support automatic downloading, while others require manual preparation. Refer to the corresponding loaders in `dataset/` for the expected directory structure.

Please follow the original datasets' licenses and terms of use.

## Vision-Language Features

Following the experimental protocol of PLRC, SANS supports frozen BLIP-2 features for semantic neighborhood construction.

The default model identifier is:

```text
Salesforce/blip2-itm-vit-g
```

An internet connection is required when downloading the model for the first time. For offline execution, prepare the complete model directory and specify:

```bash
--blip2-model-path /path/to/blip2-itm-vit-g --local-files-only
```

Use the following options to control neighborhood features:

```bash
--use-vl-features
```

Construct neighborhoods using frozen vision-language features.

```bash
--no-use-vl-features
```

Construct neighborhoods using the current training features.

These options change the feature source used for neighborhood construction and should be kept consistent with the experiment being reproduced.

## Training

For CIFAR-100 with a partial-label rate of 0.05 and a noisy-label rate of 0.3:

```bash
python main.py \
  --dataset cifar100 \
  --data-dir ./data \
  --exp-dir ./experiment \
  --partial-rate 0.05 \
  --noisy-rate 0.3 \
  --wp 150 \
  --epochs 500 \
  --features BLIP2 \
  --use-vl-features
```

For offline BLIP-2 loading:

```bash
python main.py \
  --dataset cifar100 \
  --data-dir ./data \
  --exp-dir ./experiment \
  --partial-rate 0.05 \
  --noisy-rate 0.3 \
  --wp 150 \
  --epochs 500 \
  --features BLIP2 \
  --use-vl-features \
  --blip2-model-path /path/to/blip2-itm-vit-g \
  --local-files-only
```

Display all available arguments:

```bash
python main.py --help
```

## Experiment Configurations

Preview the commands in the CIFAR-100 experiment grid:

```bash
python -m configs.cifar100_grid
```

Execute the grid:

```bash
python -m configs.cifar100_grid --run
```

## Reproducibility

When reproducing the reported experiments, match the dataset, partial-label rate, noisy-label rate, PLL backbone, neighborhood feature source, warm-up duration, and training schedule.

Record the random seed and software environment for each run. Results may vary across seeds, hardware, and library versions.

## Acknowledgments

Our implementation builds upon prior work on partial-label learning and noisy partial-label learning, including PLRC. We thank the authors of the relevant open-source projects.

BLIP-2 is provided by Salesforce Research.

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{sans2027,
  title     = {Towards Robust Noisy Partial Label Learning via Sample-Adaptive Noise Separation},
  author    = {Wei, Wei and Lin, Yuting and Wang, Zhenyu and Liu, Jinghua and Lan, Weiyao and Lin, Feng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
