"""Launch the CIFAR-100 SANS grid used for the released experiments.

Run ``python configs/cifar100_grid.py`` to preview commands, or append
``--run`` to execute them sequentially.
"""

from __future__ import annotations

import argparse
import subprocess
import sys


CONFIGS = [
    {"partial_rate": partial_rate, "noisy_rate": noisy_rate, "wp": warmup}
    for partial_rate, warmup in ((0.03, 100), (0.05, 200), (0.10, 300))
    for noisy_rate in (0.2, 0.3, 0.4)
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Execute instead of only printing commands.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--exp-dir", default="./experiment")
    args = parser.parse_args()

    for config in CONFIGS:
        command = [
            sys.executable, "-u", "main.py",
            "--dataset", "cifar100", "--data-dir", args.data_dir,
            "--exp-dir", args.exp_dir, "--num-class", "100", "--seed", "0",
            "--lr", "0.05", "--wd", "1e-3", "--epochs", "1200",
            "--batch-size", "256", "--alpha-weight", "1.0",
            "--partial-rate", str(config["partial_rate"]),
            "--noisy-rate", str(config["noisy_rate"]), "--wp", str(config["wp"]),
            "--features", "BLIP2", "--use-vl-features", "--print2file",
        ]
        print(" ".join(command))
        if args.run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
