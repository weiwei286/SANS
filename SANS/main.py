"""Training entrypoint for PaPi with SANS noise separation."""

from __future__ import annotations

import argparse
import builtins
import datetime
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import scipy.io
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from tqdm import tqdm

from algorithms.SANS import SANS
from backbone.resnet import *
from dataset.benthic8 import load_benthic
from dataset.cifar10 import load_noisy_cifar10
from dataset.cifar100 import load_noisy_cifar100
from dataset.cub200 import load_noisy_cub200
from dataset.fgvc100 import load_noisy_fgvc100
from dataset.flower102 import load_flower102
from dataset.minst import load_noisy_mnist
from dataset.pet37 import load_noisy_pet37
from dataset.treeversity6 import load_treeversity
from dataset.utils_algo import AverageMeter, accuracy, adjust_learning_rate
from model.PaPi import PaPi
from utils.utils_loss import PaPiLoss


# -----------------------------------------------------------------------------
# Argument parsing
# -----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a PLL backbone with Sample-Adaptive Noise Separation (SANS).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Dataset and feature extraction.
    parser.add_argument(
        "--dataset",
        choices=["cifar10", "cifar100", "mnist", "flower102", "cub200", 'treeversity3', 'treeversity2',"benthic8", "pet37", "fgvc100"],
        default="cifar10",
    )
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument(
        "--features",
        type=str,
        default="BLIP2",
        choices=["BLIP2"],
    )
    parser.add_argument("--model-dir", type=str, default="./pre_train_features")
    parser.add_argument(
        "--blip2-model-path",
        type=str,
        default="Salesforce/blip2-itm-vit-g",
        help="HuggingFace model name or local path for BLIP2 feature extraction.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load BLIP2 only from local HuggingFace cache/path.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--use-vl-features",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use frozen vision-language features for SANS neighborhoods; disable to use current training features.",
    )

    # Experiment setup.
    parser.add_argument("--exp-dir", default="./experiment", type=str)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--gpu", default="1", type=str, help="GPU id to use.")
    parser.add_argument(
        "--cuda-visible-devices",
        default="0",
        type=str,
        help="Visible GPU ids, e.g., '0' or '0,1'.",
    )
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument(
        "--print2file",
        action="store_true",
        default=True,
        help="Redirect stdout to output.log in each experiment directory.",
    )

    # Model and training.
    parser.add_argument(
        "-a",
        "--arch",
        metavar="ARCH",
        default="resnet18",
        choices=["resnet18", "resnet34"],
    )
    parser.add_argument("-b", "--batch-size", default=256, type=int)
    parser.add_argument("--epochs", default=500, type=int)
    parser.add_argument("--start-epoch", default=0, type=int)
    parser.add_argument("--resume", default="", type=str)
    parser.add_argument("--lr", "--learning-rate", default=0.05, type=float, dest="lr")
    parser.add_argument("--momentum", default=0.9, type=float)
    parser.add_argument("--wd", "--weight-decay", default=1e-3, type=float, dest="weight_decay")
    parser.add_argument("--cosine", action="store_true", default=True)
    parser.add_argument("--lr-decay-epochs", type=str, default="99,199,299")
    parser.add_argument("--lr-decay-rate", type=float, default=0.1)
    parser.add_argument("--low-dim", default=128, type=int, help="Embedding dimension.")

    # Partial-label and noisy-label settings.
    parser.add_argument("--partial-rate", default=0.5, type=float)
    parser.add_argument("--noisy-rate", default=0.4, type=float)
    parser.add_argument("--num-class", default=200, type=int)
    parser.add_argument("--hierarchical", action="store_true", default=False)

    # PaPi-specific hyperparameters.
    parser.add_argument("--wp", default=0, type=int, help="Warm-up epochs.")
    parser.add_argument("--gamma", default=0.9, type=float)
    parser.add_argument("--tau-proto", type=float, default=0.3)
    parser.add_argument("--proto-m", default=0.99, type=float)
    parser.add_argument("--pseudo-label-weight-range", default="0.95,0.8", type=str)
    parser.add_argument("--pro-weight-range", default="0.9,0.5", type=str)
    parser.add_argument("--alpha-weight", default=1.0, type=float)
    parser.add_argument("--alpha-mixup", type=float, default=8.0)
    parser.add_argument("--prior", default=0.0, type=float, help="Prior used by ALIM/PaPi.")

    parser.add_argument('--lamb', default=1.5, type=float,
                        help='reconstruction hyper-parameter')
    # SANS-specific hyperparameters.
    parser.add_argument(
        "--method",
        default="sans",
        type=str,
        choices=["sans"],
    )
    parser.add_argument("--rho-range", default="0.7,0.9", type=str)
    parser.add_argument("--ball-epoch", default=100, type=int)
    parser.add_argument("--gb-mu", default=50, type=int, help="Minimum granular-ball size.")
    # parser.add_argument("--gb-max-iter", default=100, type=int, help="Max GB division iterations.")
    parser.add_argument("--global-knn", default=5, type=int, help="Global KNN used in candidate reconstruction.")
    parser.add_argument("--local-knn", default=5, type=int, help="Local KNN used in GB.")
    parser.add_argument("--knn-batch-size", default=1024, type=int, help="Batch size for batched KNN similarity.")
    #
    # parser.add_argument("--clip-plabel-mode", default='prob_ratio_thres', type=str, choices=['topk', 'prob_ratio_thres'], help="Batch size for batched KNN similarity.")

    # Backward-compatible alias for the original `--K-Fold`.
    parser.add_argument(
        "--k-fold",
        "--K-Fold",
        dest="k_fold",
        default=1,
        type=int,
        help="Number of independent runs/folds.",
    )

    return parser


# -----------------------------------------------------------------------------
# Logging and reproducibility
# -----------------------------------------------------------------------------


_ORIGINAL_PRINT = print
_SAVED_STDOUT = sys.stdout



def print_with_time(*args: Any, **kwargs: Any) -> None:
    current_time = datetime.datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
    _ORIGINAL_PRINT(current_time, end=" ")
    _ORIGINAL_PRINT(*args, **kwargs)



def install_timestamped_print() -> None:
    builtins.print = print_with_time



def set_random_seed(seed: Optional[int]) -> None:
    if seed is None:
        cudnn.benchmark = True
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True



def parse_float_pair(value: str, name: str) -> List[float]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if len(items) != 2:
        raise ValueError(f"{name} should contain two comma-separated values, got: {value}")
    return [float(items[0]), float(items[1])]



def prepare_args(args: argparse.Namespace) -> argparse.Namespace:
    args.pseudo_label_weight_range = parse_float_pair(
        args.pseudo_label_weight_range,
        "pseudo_label_weight_range",
    )
    args.pro_weight_range = parse_float_pair(args.pro_weight_range, "pro_weight_range")
    args.rho_start, args.rho_end = parse_float_pair(args.rho_range, "rho_range")
    args.lr_decay_epochs = [
        int(item.strip()) for item in args.lr_decay_epochs.split(",") if item.strip()
    ]

    # Backward compatibility with code that still accesses args.K_Fold.
    args.K_Fold = args.k_fold

    return args



def resolve_device(args: argparse.Namespace) -> torch.device:
    if args.cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    if args.device is not None:
        return torch.device(args.device)

    if torch.cuda.is_available():
        return torch.device("cuda:0")

    return torch.device("cpu")



def normalize_candidate_labels(candidate_labels: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Convert a candidate-label matrix into uniform soft labels."""
    candidate_labels = candidate_labels.float()
    denom = candidate_labels.sum(dim=1, keepdim=True).clamp_min(eps)
    return candidate_labels / denom



def make_experiment_dir(args: argparse.Namespace) -> Path:
    model_name = (
        "ds{ds}_{arch}_ep{ep}_wp{wp}_pr{pr}_nr{nr}_ball_epoch{ball_epoch}_"
        "seed{seed}_{time}_{features}_lr{lr}_gb_knn{gb_knn}_mu{mu}"
    ).format(
        ds=args.dataset,
        arch=args.arch,
        ep=args.epochs,
        wp=args.wp,
        pr=args.partial_rate,
        nr=args.noisy_rate,
        ball_epoch=args.ball_epoch,
        seed=args.seed,
        time=time.strftime("%Y.%m.%d.%H:%M", time.localtime()),
        features=args.features,
        lr=args.lr,
        gb_knn=args.global_knn,
        mu=args.gb_mu
    )
    exp_dir = Path(args.exp_dir) / args.method / args.dataset / model_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    args.exp_dir2 = str(exp_dir)
    return exp_dir


# -----------------------------------------------------------------------------
# Dataset loading
# -----------------------------------------------------------------------------



def load_dataset(args: argparse.Namespace):
    if args.dataset == "cifar10":
        args.num_class = 10
        return load_noisy_cifar10(
            partial_rate=args.partial_rate,
            batch_size=args.batch_size,
            noisy_rate=args.noisy_rate,
            data_root=args.data_dir,
        )

    if args.dataset == "mnist":
        args.num_class = 10
        return load_noisy_mnist(
            partial_rate=args.partial_rate,
            batch_size=args.batch_size,
            noisy_rate=args.noisy_rate,
            data_root=args.data_dir,
        )

    if args.dataset == "cifar100":
        args.num_class = 100
        return load_noisy_cifar100(
            partial_rate=args.partial_rate,
            batch_size=args.batch_size,
            hierarchical=args.hierarchical,
            noisy_rate=args.noisy_rate,
            data_root=args.data_dir,
        )

    if args.dataset == "flower102":
        args.num_class = 102
        return load_flower102(
            partial_rate=args.partial_rate,
            batch_size=args.batch_size,
            noisy_rate=args.noisy_rate,
            data_root=args.data_dir,
        )
    if args.dataset == "fgvc100":
        args.num_class = 100
        return load_noisy_fgvc100(
            partial_rate=args.partial_rate,
            batch_size=args.batch_size,
            noisy_rate=args.noisy_rate,
            data_root=args.data_dir,
        )

    if args.dataset == "cub200":
        args.num_class = 200
        return load_noisy_cub200(
            partial_rate=args.partial_rate,
            batch_size=args.batch_size,
            noisy_rate=args.noisy_rate,
            data_root=args.data_dir,
        )

    if args.dataset == "treeversity2":
        args.num_class = 6
        return load_treeversity(
            batch_size=args.batch_size,
            data_root=args.data_dir,
            num_selected=2
        )
    if args.dataset == "treeversity3":
        args.num_class = 6
        return load_treeversity(
            batch_size=args.batch_size,
            data_root=args.data_dir,
            num_selected=3
        )
    if args.dataset == "benthic8":
        args.num_class = 8
        return load_benthic(
            batch_size=args.batch_size,
            data_root=args.data_dir,
            num_selected=2
        )

    if args.dataset == "pet37":
        args.num_class = 37
        return load_noisy_pet37(
            partial_rate=args.partial_rate,
            batch_size=args.batch_size,
            noisy_rate=args.noisy_rate,
            data_root=args.data_dir,
        )


    raise NotImplementedError(f"Unsupported dataset: {args.dataset}")


# -----------------------------------------------------------------------------
# Main entrypoint
# -----------------------------------------------------------------------------



def main() -> None:
    install_timestamped_print()

    parser = build_parser()
    args = parser.parse_args()
    args = prepare_args(args)

    torch.set_printoptions(precision=5, sci_mode=False)
    set_random_seed(args.seed)

    print(args)

    result_acc: List[List[float]] = []

    for fold_idx in range(args.k_fold):
        print(f"\n========== Run/Fold {fold_idx + 1}/{args.k_fold} ==========")
        exp_dir = make_experiment_dir(args)

        if args.print2file:
            log_file = exp_dir / "output.log"
            print(f"The std output is saved in {log_file}")
            sys.stdout = open(log_file, "w", encoding="utf-8")

        acc_test, gb_test_acc, best_acc, gb_best_acc = main_worker(args)
        result_acc.append(
            [
                float(acc_test),
                float(gb_test_acc),
                float(best_acc),
                float(gb_best_acc),
            ]
        )

        if args.print2file:
            sys.stdout.close()
            sys.stdout = _SAVED_STDOUT

        print("Done!")

    save_dir = Path("./acc_dir") / args.method
    save_dir.mkdir(parents=True, exist_ok=True)
    save_name = save_dir / f"{args.dataset}_{args.partial_rate}_{args.noisy_rate}_{args.features}.mat"
    scipy.io.savemat(save_name, {"result": result_acc})
    print(f"Saved final results to {save_name}")


# -----------------------------------------------------------------------------
# Worker
# -----------------------------------------------------------------------------



def main_worker(args: argparse.Namespace) -> Tuple[float, float, float, float]:
    device = resolve_device(args)
    print(f"Using device: {device}")

    train_loader, train_partialY_matrix, Y, test_loader = load_dataset(args)

    train_partialY_matrix = train_partialY_matrix.float()
    Y = Y.long()

    print(f"\nAverage candidate num: {train_partialY_matrix.sum(1).float().mean():.4f}\n")
    print(f"=> creating model '{args.arch}'\n")

    model = PaPi(args, BaseNet)  # noqa: F405. BaseNet is imported from backbone.resnet.
    model.to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    train_partialY_matrix = train_partialY_matrix.to(device)
    Y = Y.to(device)

    uniform_confidence = normalize_candidate_labels(train_partialY_matrix).to(device)
    new_partial_labels = train_partialY_matrix.clone().to(device)
    train_PL = train_partialY_matrix.clone().to(device)
    sans = None

    loss_PaPi_func = PaPiLoss(
        predicted_score_cls=uniform_confidence,
        pseudo_label_weight=0.99,
    )
    sim_criterion = torch.nn.KLDivLoss(reduction="batchmean").to(device)

    all_features = torch.empty(
        (train_partialY_matrix.shape[0], args.low_dim),
        dtype=torch.float32,
        device=device,
    )
    outputs_soft_labels = F.softmax(uniform_confidence + 1e-5, dim=1).to(device)
    outputs_soft_labels2 = F.softmax(uniform_confidence + 1e-5, dim=1).to(device)

    best_acc = 0.0
    proto_best_acc = 0.0
    gb_best_acc = 0.0
    acc_test = 0.0
    gb_test_acc = 0.0
    warmup = True

    if args.resume:
        load_checkpoint(args, model, optimizer, device)

    for epoch in range(args.start_epoch, args.epochs):
        warmup = epoch <= args.wp

        adjust_learning_rate(args, optimizer, epoch)
        loss_PaPi_func.set_alpha(epoch, args)

        if epoch % 100 == 0 or epoch > (args.epochs - 20):
            log_candidate_diagnostics(
                outputs_soft_labels=outputs_soft_labels.detach(),
                outputs_soft_labels2=outputs_soft_labels2.detach(),
                new_partial_labels=new_partial_labels.detach(),
                labels=Y,
            )

        (
            acc_train_cls,
            ball_acc_cls,
            loss_cls_log,
            loss_papi_log,
            all_features,
            outputs_soft_labels,
            outputs_soft_labels2,
            sans,
        ) = train(
            train_loader=train_loader,
            model=model,
            loss_PaPi_func=loss_PaPi_func,
            optimizer=optimizer,
            epoch=epoch,
            args=args,
            sim_criterion=sim_criterion,
            sans=sans,
            partial_labels=new_partial_labels,
            all_features=all_features,
            outputs_soft_labels=outputs_soft_labels,
            outputs_soft_labels2=outputs_soft_labels2,
            device=device,
            warmup=warmup,
        )

        loss_PaPi_func.set_pseudo_label_weight(epoch, args)
        model.set_prototype_update_weight(epoch, args)

        if not warmup:
            if sans is None:
                sans = SANS(
                    new_partial_labels,
                    args,
                    device,
                    feature=all_features.detach(),
                    prob=outputs_soft_labels.detach()
                )

            new_partial_labels = sans.recon_candidate_set(
                all_features.detach(),
                train_PL.detach(),
                outputs_soft_labels.detach(),
                args,
                new_partial_labels.detach(),
            )


            # a = new_partial_labels.sum(1)

        cut_coverage = compute_candidate_coverage(new_partial_labels, Y)
        confidence = loss_PaPi_func.predicted_score_cls1.detach().to(device)
        disambiguated_label = torch.argmax(confidence, dim=-1)
        disambiguation_acc = (disambiguated_label == Y).float().mean().item()

        print(f"After GB cut, candidate coverage is {cut_coverage:.5f}")
        print(f"Disambiguation accuracy is {disambiguation_acc:.5f}")
        print(
            "After GB cut Average candidate num: "
            f"{new_partial_labels.sum(1).float().mean().item():.5f}"
        )

        if epoch % 1 == 0 or epoch > (args.epochs - 20):
            acc_test, gb_test_acc, proto_test_acc = test(model, test_loader, device, sans)
        else:
            acc_test = 0.0
            gb_test_acc = 0.0
            proto_test_acc = 0.0

        best_acc = max(best_acc, float(acc_test))
        proto_best_acc = max(proto_best_acc, float(proto_test_acc))
        gb_best_acc = max(gb_best_acc, float(gb_test_acc))

        print(
            "Epoch {}: Train_Acc {:.4f}, Train_ball Acc {:.4f}, Test_Acc {:.4f}, "
            "Gb_test_acc {:.4f}, Proto_test_acc {:.4f}, Best_Acc {:.4f}, Gb_best_acc {:.4f}, Proto_best_acc {:.4f}. "
            "cut coverage {:.4f}, Avg_candidates {:.2f} (lr:{})\n".format(
                epoch,
                acc_train_cls.avg,
                ball_acc_cls.avg,
                float(acc_test),
                float(gb_test_acc),
                float(proto_test_acc),
                best_acc,
                gb_best_acc,
                proto_best_acc,
                cut_coverage,
                new_partial_labels.sum(1).float().mean().item(),
                optimizer.param_groups[0]["lr"],
            )
        )

        append_epoch_log(
            args=args,
            epoch=epoch,
            acc_train=acc_train_cls.avg,
            ball_acc_train=ball_acc_cls.avg,
            acc_test=float(acc_test),
            gb_test_acc=float(gb_test_acc),
            best_acc=best_acc,
            gb_best_acc=gb_best_acc,
            lr=optimizer.param_groups[0]["lr"],
        )


    return float(acc_test), float(gb_test_acc), best_acc, gb_best_acc



def load_checkpoint(
    args: argparse.Namespace,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> None:
    if not os.path.isfile(args.resume):
        print(f"=> no checkpoint found at '{args.resume}'")
        return

    print(f"=> loading checkpoint '{args.resume}'")
    checkpoint = torch.load(args.resume, map_location=device)
    args.start_epoch = int(checkpoint["epoch"])
    model.load_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    print(f"=> loaded checkpoint '{args.resume}' (epoch {checkpoint['epoch']})")



def log_candidate_diagnostics(
    outputs_soft_labels: torch.Tensor,
    outputs_soft_labels2: torch.Tensor,
    new_partial_labels: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    labels = labels.to(outputs_soft_labels.device).long()

    top_mean = outputs_soft_labels >= outputs_soft_labels.mean(dim=1, keepdim=True)
    top_mean2 = outputs_soft_labels2 >= outputs_soft_labels2.mean(dim=1, keepdim=True)

    _, top5 = torch.topk(outputs_soft_labels, k=min(5, outputs_soft_labels.size(1)), dim=1)
    _, top5_2 = torch.topk(outputs_soft_labels2, k=min(5, outputs_soft_labels2.size(1)), dim=1)

    row_idx = torch.arange(labels.numel(), device=labels.device)
    top_mean_acc = top_mean[row_idx, labels].float().mean().item()
    top_mean2_acc = top_mean2[row_idx, labels].float().mean().item()
    top5_acc = (top5 == labels.view(-1, 1)).any(dim=1).float().mean().item()
    top5_2_acc = (top5_2 == labels.view(-1, 1)).any(dim=1).float().mean().item()

    pred_from_candidates = torch.argmax(new_partial_labels * outputs_soft_labels, dim=1)
    candidate_pred_acc = (pred_from_candidates == labels).float().mean().item()

    print(f"Top-mean acc: {top_mean_acc:.5f}, Top-5 acc: {top5_acc:.5f}")
    print(f"Top-mean 2 acc: {top_mean2_acc:.5f}, Top-5 2 acc: {top5_2_acc:.5f}")
    print(f"P*Y acc: {candidate_pred_acc:.5f}")



def compute_candidate_coverage(candidate_labels: torch.Tensor, labels: torch.Tensor) -> float:
    candidate_labels = candidate_labels.to(labels.device)
    labels = labels.long()
    row_idx = torch.arange(labels.numel(), device=labels.device)
    return (candidate_labels[row_idx, labels] == 1).float().mean().item()



def append_epoch_log(
    args: argparse.Namespace,
    epoch: int,
    acc_train: float,
    ball_acc_train: float,
    acc_test: float,
    gb_test_acc: float,
    best_acc: float,
    gb_best_acc: float,
    lr: float,
) -> None:
    log_path = Path(args.exp_dir2) / "result.log"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(
            "Epoch {}: Train_Acc {:.4f}, Train_ball Acc {:.4f}, Test_Acc {:.4f}, "
            "Gb_test_acc {:.4f}, Best_Acc {:.4f}, Gb_best_acc {:.4f}. (lr:{})\n".format(
                epoch,
                acc_train,
                ball_acc_train,
                acc_test,
                gb_test_acc,
                best_acc,
                gb_best_acc,
                lr,
            )
        )


# -----------------------------------------------------------------------------
# Training and evaluation
# -----------------------------------------------------------------------------


def train(
    train_loader,
    model: torch.nn.Module,
    loss_PaPi_func: PaPiLoss,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    args: argparse.Namespace,
    sim_criterion: torch.nn.Module,
    sans: Optional[SANS],
    partial_labels: Optional[torch.Tensor] = None,
    all_features: Optional[torch.Tensor] = None,
    outputs_soft_labels: Optional[torch.Tensor] = None,
    outputs_soft_labels2: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
    warmup: bool = True,
):
    if device is None:
        device = next(model.parameters()).device

    batch_time = AverageMeter("Time", ":1.2f")
    data_time = AverageMeter("Data", ":1.2f")
    acc_cls = AverageMeter("Acc@Cls", ":2.2f")
    ball_acc_cls = AverageMeter("Ball_Acc@Cls", ":2.2f")
    acc_proto_cls = AverageMeter("Acc@proto_Cls", ":2.2f")
    loss_cls_log = AverageMeter("Loss@cls", ":2.2f")
    loss_PaPi_log = AverageMeter("Loss@PaPi", ":2.2f")

    features = all_features.detach().clone() if all_features is not None else None
    soft_labels = outputs_soft_labels.detach().clone() if outputs_soft_labels is not None else None
    soft_labels2 = outputs_soft_labels2.detach().clone() if outputs_soft_labels2 is not None else None

    model.train()
    end = time.time()

    for batch_idx, (images_1, images_2, labels, true_labels, index) in enumerate(tqdm(train_loader)):
        data_time.update(time.time() - end)

        images_1 = images_1.to(device, non_blocking=True)
        images_2 = images_2.to(device, non_blocking=True)
        candidate_y = labels.to(device, non_blocking=True).float()
        true_y = true_labels.long().to(device, non_blocking=True)
        index = index.long().to(device, non_blocking=True)

        if partial_labels is not None:
            candidate_y = partial_labels[index].to(device).float()

        mix_lambda = np.random.beta(args.alpha_mixup, args.alpha_mixup)
        rand_idx = torch.randperm(images_1.shape[0], device=device)

        images_1_mix = mix_lambda * images_1 + (1.0 - mix_lambda) * images_1[rand_idx]
        images_2_mix = mix_lambda * images_2 + (1.0 - mix_lambda) * images_2[rand_idx]

        (
            cls_out_1,
            cls_out_2,
            logits_prot_1,
            logits_prot_2,
            logits_prot_1_mix,
            logits_prot_2_mix,
            feats_q,
        ) = model(
            img_q=images_1,
            img_k=images_2,
            img_q_mix=images_1_mix,
            img_k_mix=images_2_mix,
            partial_Y=candidate_y,
            prior=args.prior,
        )

        cls_loss, sim_loss, alpha_td = loss_PaPi_func(
            cls_out_1,
            cls_out_2,
            logits_prot_1,
            logits_prot_2,
            logits_prot_1_mix,
            logits_prot_2_mix,
            rand_idx,
            mix_lambda,
            index,
            args,
            sim_criterion,
        )

        loss = cls_loss + alpha_td * sim_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if sans is not None:
            if (not warmup) and epoch >= args.wp + args.ball_epoch:

                sans.tuning_ball(
                    feats_q.detach(),
                    index,
                    cls_out_1.detach(),
                    candidate_y.detach(),
                    )
            sans.update_gbs(
                feats_q.detach(),
                index,
                cls_out_1.detach(),
                candidate_y.detach(),
                model.proto_weight,
            )

        if features is not None:
            features[index] = feats_q.detach()
        if soft_labels is not None and soft_labels2 is not None:
            soft_labels[index] = F.softmax(cls_out_1.detach() / 8.0, dim=1)
            soft_labels2[index] = F.softmax(cls_out_1.detach() / 10.0, dim=1)

        loss_PaPi_func.update_weight_byclsout1(
            cls_predicted_score=cls_out_1.detach(),
            batch_index=index,
            batch_partial_Y=candidate_y,
        )

        loss_cls_log.update(float(cls_loss.item()))
        loss_PaPi_log.update(float(loss.item()))

        if sans is not None and sans.center is not None:
            ball_acc = compute_ball_accuracy(feats_q.detach(), true_y, sans)
        else:
            ball_acc = 0.0
        ball_acc_cls.update(ball_acc)

        cls_acc = accuracy(cls_out_1.detach(), true_y)
        acc_cls.update(cls_acc[0].item())

        proto_acc = accuracy(logits_prot_1.detach(), true_y)
        acc_proto_cls.update(proto_acc[0].item())

        batch_time.update(time.time() - end)
        end = time.time()

        if (batch_idx % 100 == 0) or ((batch_idx + 1) == len(train_loader)):
            print(
                "Epoch:[{0}][{1}/{2}]\t"
                "Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                "Data {data_time.val:.3f} ({data_time.avg:.3f})\t"
                "A_cls {Acc_cls.val:.4f} ({Acc_cls.avg:.4f})\t"
                "A_ball_cls {ball_acc_cls.val:.4f} ({ball_acc_cls.avg:.4f})\t"
                "A_proto_cls {Acc_proto_cls.val:.4f} ({Acc_proto_cls.avg:.4f})\t"
                "L_cls {Loss_cls.val:.4f} ({Loss_cls.avg:.4f})\t"
                "L_all {Loss_PaPi.val:.4f} ({Loss_PaPi.avg:.4f})\t".format(
                    epoch,
                    batch_idx + 1,
                    len(train_loader),
                    batch_time=batch_time,
                    data_time=data_time,
                    Acc_cls=acc_cls,
                    ball_acc_cls=ball_acc_cls,
                    Acc_proto_cls=acc_proto_cls,
                    Loss_cls=loss_cls_log,
                    Loss_PaPi=loss_PaPi_log,
                )
            )

    return (
        acc_cls,
        ball_acc_cls,
        loss_cls_log,
        loss_PaPi_log,
        features,
        soft_labels,
        soft_labels2,
        sans,
    )



def compute_ball_accuracy(feats_q: torch.Tensor, labels: torch.Tensor, sans: SANS) -> float:
    if sans.center is None:
        return 0.0

    center = sans.center.to(feats_q.device)
    ball_label = sans.ball_label.to(feats_q.device)
    nearest_ball = torch.argmax(feats_q @ center.t(), dim=-1)
    pred_label = ball_label[nearest_ball]
    return (pred_label == labels).float().mean().item()



@torch.no_grad()
def test(
    model: torch.nn.Module,
    test_loader,
    device: torch.device,
    sans: Optional[SANS] = None,
) -> Tuple[float, float, float]:
    print("\n=====> Evaluation...\n")
    model.eval()

    acc_cnt = 0
    total_num = 0
    gb_acc_cnt = 0
    proto_acc_cnt = 0

    # data = next(iter(test_loader))
    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).long()

        outputs, outputs_pro, q = model(img_q=images, eval_only=True)
        # del outputs_pro

        if sans is not None and sans.center is not None:
            center = sans.center.to(device)
            ball_label = sans.ball_label.to(device)
            nearest_ball = torch.argmax(q @ center.t(), dim=-1)
            gb_pred = ball_label[nearest_ball]
            gb_acc_cnt += int((gb_pred == labels).sum().item())

        total_num += outputs.size(0)
        acc_cnt += int((outputs.argmax(dim=1) == labels).sum().item())
        proto_acc_cnt += int((outputs_pro.argmax(dim=1) == labels).sum().item())

    top1 = acc_cnt / max(total_num, 1)
    proto_top1 = proto_acc_cnt / max(total_num, 1)
    gb_top1 = gb_acc_cnt / max(total_num, 1)
    print(f"Top1 Accuracy is {top1:.5%}, Ball Top1 Accuracy is {gb_top1:.5%}, Prototypes Top1 Accuracy is {gb_top1:.5%}\n")
    return top1, gb_top1, proto_top1


if __name__ == "__main__":
    main()
