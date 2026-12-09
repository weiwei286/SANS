# SANS: Sample-Adaptive Noise Separation

This repository contains the reference implementation of **SANS**, a plug-in
method for noisy partial-label learning (NPLL). SANS identifies unreliable
candidate label sets using granular-ball local neighborhoods and a
sample-adaptive high-confidence region. It reconstructs unreliable candidate
sets, adaptively prunes them using global semantic neighbors, and compensates
for potentially over-pruned labels with granular-ball consistency.



## Repository layout

- `algorithms/SANS.py` - SANS noise separation and candidate-set reconstruction.
- `backbone/` - image encoders.
- `dataset/` - dataset loading, augmentation, and noisy partial-label generation.
- `model/` - PLL learning backbone (PaPi).
- `text_classes/` - class-name files used to build vision-language prompts.
- `utils/` - losses, templates, and helper functions.
- `main.py` - training entry point.
- `configs/` - reproducible experiment launch configurations.

## Environment

Create a Python environment (Python 3.9 or later is recommended) and install
the dependencies:

```bash
pip install -r requirements.txt
```

Install the PyTorch build appropriate for the local CUDA version if the
generic PyPI build is not suitable. The first run may download the requested
benchmark data and the public BLIP2 checkpoint.

## Training

Example: CIFAR-100 with the default frozen vision-language neighborhood:

```bash
python main.py \\
  --dataset cifar100 --data-dir ./data --exp-dir ./experiment \\
  --partial-rate 0.05 --noisy-rate 0.3 --wp 150 --epochs 500 \\
  --features BLIP2 --use-vl-features
```

To use the current training representations instead, disable the same switch:

```bash
python main.py --dataset cifar100 --no-use-vl-features
```

`--use-vl-features` controls only the representation used to build and query
SANS neighborhoods. Learned representations are still used to update
granular-ball centers during training. Vision-language features are cached in
`--model-dir` (default: `./pre_train_features`) and can be reused between
runs. Set `--local-files-only` when the BLIP2 checkpoint is already available
locally and network access must be disabled.

## Reproducible configurations

The CIFAR-100 grid corresponding to the released settings is in
`configs/cifar100_grid.py`. It prints commands by default; add `--run` to
launch them sequentially.

## Data and models

Dataset loaders use torchvision where available. CUB-200, Treeversity, and
Benthic datasets require their source files to be placed under `--data-dir` in
the layout expected by their loader. This repository does not redistribute
datasets or pretrained checkpoints. BLIP2 is loaded from the public identifier
configured by `--blip2-model-path`.
