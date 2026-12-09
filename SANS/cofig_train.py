"""Backward-compatible entry point for the released CIFAR-100 configuration grid.

Prefer ``python configs/cifar100_grid.py`` for new experiments.
"""

from configs.cifar100_grid import main


if __name__ == "__main__":
    main()
