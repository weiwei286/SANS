"""Sample-Adaptive Noise Separation (SANS).

This module provides a cleaned and reproducible implementation of the
Granular-Ball based candidate-label pruning/reconstruction pipeline used in
partial-label learning experiments.


Note:
    This file assumes the following project-local modules exist:
        - dataset.cub200.EXT_CUB200
        - utils.templates.ZEROSHOT_TEMPLATES
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    Blip2Processor,
    Blip2TextModelWithProjection,
    Blip2VisionModelWithProjection,
)

from dataset.benthic8 import ext_benthic_dataset
from dataset.cub200 import EXT_CUB200
from dataset.treeversity6 import load_treeversity_dataset, ext_treeversity_dataset
from utils.templates import ZEROSHOT_TEMPLATES

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """Apply L2 normalization with numerical stability."""
    return F.normalize(x, p=2, dim=dim, eps=eps)



def safe_row_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Normalize each row by its row sum with zero-division protection."""
    return x / x.sum(dim=1, keepdim=True).clamp_min(eps)



def to_device(x: Optional[torch.Tensor], device: torch.device) -> Optional[torch.Tensor]:
    """Move a tensor to the target device if it is not None."""
    if x is None:
        return None
    return x.to(device)



def batched_topk_similarity(
    query: torch.Tensor,
    key: torch.Tensor,
    k: int,
    batch_size: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute top-k dot-product neighbors without materializing the full matrix.

    Args:
        query: Query features with shape [N, D].
        key: Key features with shape [M, D].
        k: Number of nearest neighbors.
        batch_size: Batch size used for similarity computation.

    Returns:
        values: Top-k similarity values with shape [N, k].
        indices: Top-k indices with shape [N, k].
    """
    if query.ndim != 2 or key.ndim != 2:
        raise ValueError("query and key must be 2-D tensors.")
    if query.size(1) != key.size(1):
        raise ValueError(
            f"Feature dimension mismatch: query={query.shape}, key={key.shape}."
        )

    k = min(k, key.size(0))
    values: List[torch.Tensor] = []
    indices: List[torch.Tensor] = []

    for start in range(0, query.size(0), batch_size):
        end = min(start + batch_size, query.size(0))
        sim = query[start:end] @ key.t()
        val, idx = torch.topk(sim, k=k, dim=1)
        values.append(val)
        indices.append(idx)

    return torch.cat(values, dim=0), torch.cat(indices, dim=0)



def load_class_names(class_file: Path) -> List[str]:
    """Load class names from a JSON file.

    The JSON file can be either:
        1. A list: ["class_a", "class_b", ...]
        2. A dict: {"0": "class_a", "1": "class_b", ...}
    """
    with class_file.open("r", encoding="utf-8") as f:
        class_data = json.load(f)

    if isinstance(class_data, list):
        return [str(x) for x in class_data]

    if isinstance(class_data, dict):
        try:
            return [
                str(name)
                for _, name in sorted(class_data.items(), key=lambda item: int(item[0]))
            ]
        except ValueError:
            return [str(name) for _, name in sorted(class_data.items())]

    raise TypeError(f"Unsupported class-name JSON format: {type(class_data)}")


# -----------------------------------------------------------------------------
# Granular Ball
# -----------------------------------------------------------------------------


class GB:
    """Granular Ball container.

    Args:
        data: Feature matrix with shape [N, D]. Features are expected to be
            normalized before ball construction.
        labels: Ground-truth labels. Used only for diagnostics/evaluation.
        prob_label: Model logits or probability scores with shape [N, C].
        plabel: Candidate-label matrix with shape [N, C].
        idx: Original sample indices with shape [N].
        mu: Minimum ball size threshold.
    """

    def __init__(
        self,
        data: torch.Tensor,
        labels: Optional[torch.Tensor],
        prob_label: torch.Tensor,
        plabel: torch.Tensor,
        idx: torch.Tensor,
        mu: int = 16,
    ) -> None:
        if not torch.is_tensor(data):
            data = torch.as_tensor(data)
        if data.ndim != 2:
            raise ValueError(f"data must be 2-D, but got shape {tuple(data.shape)}.")
        if data.size(0) == 0:
            raise ValueError("GB cannot be initialized with zero samples.")

        self.data = data.detach()
        self.labels = None if labels is None else labels.detach()
        self.plabel = plabel.detach().float()
        self.prob_label = prob_label.detach().float()
        self.prob_y = torch.argmax(self.prob_label, dim=-1)
        self.mu = int(mu)
        self.center = l2_normalize(self.data.mean(dim=0, keepdim=True), dim=-1)
        self.idx = idx.detach().long()
        self.radius: Optional[torch.Tensor] = None
        self.gb_label = self.get_gb_label()
        self.sub_ball1: Optional["GB"] = None
        self.sub_ball2: Optional["GB"] = None
        self.is_root = False

    def __len__(self) -> int:
        return self.data.size(0)

    def get_gb_label(self) -> torch.Tensor:
        """Return the ball-level pseudo label."""
        return torch.argmax(self.prob_label.mean(dim=0), dim=-1).long()

    def split_ball(self) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Split a ball using two farthest anchors in cosine-similarity space.

        Returns:
            A pair of local-index tensors. If a valid non-empty split cannot be
            produced, returns None.
        """
        if len(self) <= 1:
            return None

        data = self.data
        center = self.center.to(data.device)

        sim_to_center = data @ center.t()
        anchor_1 = int(sim_to_center.argmin().item())

        sim_to_anchor_1 = data @ data[anchor_1 : anchor_1 + 1].t()
        anchor_2 = int(sim_to_anchor_1.argmin().item())

        sim_1 = (data @ data[anchor_1 : anchor_1 + 1].t()).squeeze(1)
        sim_2 = (data @ data[anchor_2 : anchor_2 + 1].t()).squeeze(1)

        assign_to_first = sim_1 >= sim_2
        ball1_idx = torch.nonzero(assign_to_first, as_tuple=False).flatten()
        ball2_idx = torch.nonzero(~assign_to_first, as_tuple=False).flatten()

        if ball1_idx.numel() == 0 or ball2_idx.numel() == 0:
            return None

        return ball1_idx.long(), ball2_idx.long()

    def dot_split_ball(self) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Backward-compatible alias of split_ball()."""
        return self.split_ball()

    def get_dm(self, gb_features: torch.Tensor) -> torch.Tensor:
        """Return mean compactness measured by cosine similarity to local center."""
        if gb_features.size(0) <= 2:
            return gb_features.new_tensor(0.0)

        center = l2_normalize(gb_features.mean(dim=0, keepdim=True), dim=-1)
        distances = gb_features @ center.t()
        return distances.mean()

    def get_dot_dm(self, gb_features: torch.Tensor) -> torch.Tensor:
        """Backward-compatible compactness function."""
        return self.get_dm(gb_features)


# -----------------------------------------------------------------------------
# Granular-Ball construction
# -----------------------------------------------------------------------------

def _make_child_ball(parent: GB, local_indices: torch.Tensor, mu: int) -> GB:
    return GB(
        data=parent.data[local_indices],
        labels=None if parent.labels is None else parent.labels[local_indices],
        prob_label=parent.prob_label[local_indices],
        plabel=parent.plabel[local_indices],
        idx=parent.idx[local_indices],
        mu=mu,
    )



def division(
    gb_list: Sequence[GB],
    gb_list_not: List[GB],
    mu: int = 16,
) -> Tuple[List[GB], List[GB]]:
    """Divide granular balls if child balls improve weighted compactness."""
    gb_list_new: List[GB] = []

    for gb in gb_list:
        if len(gb.data) <= mu:
            gb_list_not.append(gb)
            continue

        split_indices = gb.split_ball()
        if split_indices is None:
            gb_list_not.append(gb)
            continue

        sub_ball1_idx, sub_ball2_idx = split_indices

        dm_parent = gb.get_dm(gb.data)
        dm_child_1 = gb.get_dm(gb.data[sub_ball1_idx])
        dm_child_2 = gb.get_dm(gb.data[sub_ball2_idx])

        total_size = sub_ball1_idx.numel() + sub_ball2_idx.numel()
        w1 = sub_ball1_idx.numel() / total_size
        w2 = sub_ball2_idx.numel() / total_size
        weighted_child_dm = w1 * dm_child_1 + w2 * dm_child_2

        if weighted_child_dm > dm_parent:
            gb_list_new.append(_make_child_ball(gb, sub_ball1_idx, mu))
            gb_list_new.append(_make_child_ball(gb, sub_ball2_idx, mu))
        else:
            gb_list_not.append(gb)

    return gb_list_new, gb_list_not



def init_GB(
    data: torch.Tensor,
    labels: Optional[torch.Tensor],
    prob_label: torch.Tensor,
    plabel: torch.Tensor,
    num_class: int,
    seed: int = 0,
    mu: int = 16,
) -> List[GB]:
    """Initialize granular balls with K-Means clusters."""
    if data.size(0) < num_class:
        raise ValueError(
            f"num_class={num_class} is larger than number of samples={data.size(0)}."
        )

    gb_list: List[GB] = []
    idx = torch.arange(data.size(0), dtype=torch.long, device=data.device)
    features_np = data.detach().cpu().numpy()

    assignments = KMeans(
        n_clusters=num_class,
        random_state=seed,
        max_iter=100,
        n_init='auto',
    ).fit_predict(features_np)

    for class_id in range(num_class):
        local_idx_np = np.flatnonzero(assignments == class_id)
        if local_idx_np.size == 0:
            logger.warning("K-Means produced an empty initial ball: cluster=%d", class_id)
            continue

        local_idx = torch.as_tensor(local_idx_np, dtype=torch.long, device=data.device)
        gb_list.append(
            GB(
                data=data[local_idx],
                labels=None if labels is None else labels[local_idx],
                prob_label=prob_label[local_idx],
                plabel=plabel[local_idx],
                idx=idx[local_idx],
                mu=mu,
            )
        )

    return gb_list



def GBC(
    data: torch.Tensor,
    plabels: torch.Tensor,
    prob_label: torch.Tensor,
    labels: Optional[torch.Tensor],
    num_class: int,
    mu: int = 50,
    seed: int = 0,
    max_iter: int = 100,
) -> List[GB]:
    """Generate a set of granular balls.

    Args:
        data: Feature matrix with shape [N, D].
        plabels: Candidate-label matrix with shape [N, C].
        prob_label: Model logits/probability scores with shape [N, C].
        labels: Ground-truth labels. Used for diagnostics only.
        num_class: Number of classes.
        mu: Minimum ball size threshold.
        seed: Random seed used by K-Means.
        max_iter: Maximum number of ball-division iterations.
    """
    # data = l2_normalize(data.detach(), dim=-1)
    data = data.clone().detach()
    plabels = plabels.detach().float().to(data.device)
    prob_label = prob_label.detach().float().to(data.device)
    labels = None if labels is None else labels.detach().long().to(data.device)

    active_balls = init_GB(
        data=data,
        labels=labels,
        prob_label=prob_label,
        plabel=plabels,
        num_class=num_class,
        seed=seed,
        mu=mu,
    )
    frozen_balls: List[GB] = []

    while 1:
        if len(active_balls) == 0:
            break

        old_count = len(active_balls) + len(frozen_balls)
        active_balls, frozen_balls = division(active_balls, frozen_balls, mu=mu)
        new_count = len(active_balls) + len(frozen_balls)

        if new_count == old_count:
            break

    return frozen_balls + active_balls


# -----------------------------------------------------------------------------
# SANS main class
# -----------------------------------------------------------------------------


class SANS:
    """Sample-adaptive noise separation for noisy partial-label learning.

    SANS builds granular balls from either learned image representations or
    frozen vision-language representations. The latter is useful when a
    stronger semantic neighborhood is available before PLL training begins.
    """

    def __init__(
        self,
        plabels: torch.Tensor,
        args: Any,
        device: torch.device,
        feature: Optional[torch.Tensor] = None,
        prob: Optional[torch.Tensor] = None,
    ) -> None:
        self.args = args
        self.device = torch.device(device)

        self.plabels = plabels.to(self.device).float()
        self.center: Optional[torch.Tensor] = None
        self.sample_to_ball: Optional[torch.Tensor] = None
        self.qr = 0.7

        if feature is None or prob is None:
            raise ValueError("SANS requires current training features and predictions.")

        # Training features update granular-ball centers, while neighbor
        # features define the local and global semantic neighborhoods.
        self.feature = feature.to(self.device).float()
        self.prob_clip = prob.to(self.device).float()
        if args.use_vl_features:
            vl_feature, _ = self.extractor_feature(args)
            self.vl_feature = l2_normalize(vl_feature.to(self.device).float(), dim=-1)
            logger.info("SANS neighborhoods use frozen vision-language features.")
        else:
            self.vl_feature = l2_normalize(self.feature, dim=-1)
            logger.info("SANS neighborhoods use current training features.")

        self.feature_dim = args.low_dim
        self.vl_feature_dim = self.vl_feature.size(1)

        self.expanded = torch.zeros(self.plabels.size(0), dtype=torch.bool, device=self.device)
        self.num_class = int(args.num_class)
        self.rho_start = float(args.rho_start)
        self.rho_end = float(args.rho_end)
        self.start_epoch = int(args.wp)
        self.end_epoch = int(args.wp + 100)
        self.rho = float(args.rho_start)
        self.method = str(args.method)

        self.gbs = self.init_the_ball()

    # ------------------------------------------------------------------
    # Ball initialization and maintenance
    # ------------------------------------------------------------------

    def init_the_ball(self) -> List[GB]:
        """Initialize granular balls and sample-to-ball mappings."""
        min_ball_size = int(getattr(self.args, "gb_mu", 50))
        max_iter = int(getattr(self.args, "gb_max_iter", 100))

        gbs = GBC(
            data=self.vl_feature,
            plabels=self.plabels,
            prob_label=self.prob_clip,
            labels=None,
            num_class=self.num_class,
            mu=min_ball_size,
            max_iter=max_iter,
        )



        logger.info("Initialized %d granular balls.", len(gbs))
        self.num_ball = len(gbs)
        self.center = torch.zeros(
            self.num_ball,
            self.feature_dim,
            dtype=self.feature.dtype,
            device=self.device,
        )
        self.ball_label = torch.empty(self.num_ball, dtype=torch.long, device=self.device)
        self.sample_to_ball = torch.full(
            (len(self.feature),),
            fill_value=-1,
            dtype=torch.long,
            device=self.device,
        )
        self.sample_idx: List[torch.Tensor] = []

        for ball_id, gb in enumerate(gbs):
            global_idx = gb.idx.to(self.device).long()
            self.ball_label[ball_id] = gb.gb_label.to(self.device).long()
            self.sample_to_ball[global_idx] = ball_id
            self.sample_idx.append(global_idx)

            
            self.center[ball_id] = l2_normalize(
                self.feature[global_idx].mean(dim=0, keepdim=True),
                dim=-1,
                ).squeeze(0)


        if torch.any(self.sample_to_ball < 0):
            missing = int((self.sample_to_ball < 0).sum().item())
            logger.warning("%d samples are not assigned to any granular ball.", missing)

        return gbs

    def update_gbs(
        self,
        proto_feat: torch.Tensor,
        idx: torch.Tensor,
        prob: torch.Tensor,
        partial_Y: torch.Tensor,
        gamma: float = 0.99,
    ) -> None:
        """Update ball centers with high-confidence samples."""
        if self.center is None or self.sample_to_ball is None:
            raise RuntimeError("Granular balls have not been initialized.")

        proto_feat = proto_feat.to(self.device).float()
        idx = idx.to(self.device).long()
        prob = prob.to(self.device).float()
        partial_Y = partial_Y.to(self.device).float()

        ball_ids = self.sample_to_ball[idx]
        pred_y = torch.argmax(prob * partial_Y, dim=-1)

        for sample_i, ball_id in enumerate(ball_ids):
            ball_id_int = int(ball_id.item())
            if ball_id_int < 0:
                continue
            if pred_y[sample_i] == self.ball_label[ball_id_int]:
                self.center[ball_id_int] = (
                    proto_feat[sample_i] * (1.0 - gamma)
                    + self.center[ball_id_int] * gamma
                )

        self.center = l2_normalize(self.center, dim=-1).detach()

    def tuning_ball(
        self,
        proto_feat: torch.Tensor,
        idx: torch.Tensor,
        prob: torch.Tensor,
        partial_Y: torch.Tensor,
    ) -> None:
        """Move samples to closer balls when the predicted label agrees."""
        if self.center is None or self.sample_to_ball is None:
            raise RuntimeError("Granular balls have not been initialized.")

        proto_feat = proto_feat.to(self.device).float()
        idx = idx.to(self.device).long()
        prob = prob.to(self.device).float()
        partial_Y = partial_Y.to(self.device).float()

        pred_label = torch.argmax(prob * partial_Y, dim=1)
        distance = proto_feat @ self.center.t()
        nearest_ball = torch.argmax(distance, dim=-1)

        for sample_i, feat in enumerate(proto_feat):
            del feat  # The feature is not used directly; kept only for loop readability.
            target_label = pred_label[sample_i]
            old_ball = self.sample_to_ball[idx[sample_i]]
            new_ball = nearest_ball[sample_i]

            old_ball_id = int(old_ball.item())
            new_ball_id = int(new_ball.item())
            if old_ball_id < 0 or new_ball_id < 0:
                continue

            new_ball_label = self.ball_label[new_ball_id]
            if target_label != new_ball_label or old_ball_id == new_ball_id:
                continue

            old_sample_idx = self.sample_idx[old_ball_id].to(self.device)
            new_sample_idx = self.sample_idx[new_ball_id].to(self.device)

            if old_sample_idx.numel() == 1 and self.num_ball == self.num_class:
                continue

            sample_global_idx = idx[sample_i].view(1)
            self.sample_idx[new_ball_id] = torch.cat(
                [new_sample_idx, sample_global_idx.to(new_sample_idx.device)],
                dim=0,
            )
            self.sample_idx[old_ball_id] = old_sample_idx[old_sample_idx != idx[sample_i]]
            self.sample_to_ball[idx[sample_i]] = new_ball_id


    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def _build_dataset_and_loader(self, args: Any, processor: Blip2Processor) -> DataLoader:
        """Build a dataset loader for BLIP2 feature extraction."""
        del processor  # Images are processed inside the collate loop by BLIP2Processor.

        dataset_name = str(args.dataset).lower()
        batch_size = int(args.batch_size)
        data_root = getattr(args, "data_dir", "./data")
        num_workers = int(getattr(args, "num_workers", 0))

        if dataset_name == "cifar10":
            dataset = torchvision.datasets.CIFAR10(
                root=data_root, train=True, transform=None, download=True
            )
        elif dataset_name == "cifar100":
            dataset = torchvision.datasets.CIFAR100(
                root=data_root, train=True, transform=None, download=True
            )
        elif dataset_name == "mnist":
            dataset = torchvision.datasets.MNIST(
                root=data_root, train=True, transform=None, download=True
            )
        elif dataset_name == "flower102":
            dataset = torchvision.datasets.Flowers102(
                root=data_root, split="train", transform=None, download=True
            )
        elif dataset_name == "pet37":
            dataset = torchvision.datasets.OxfordIIITPet(
                root=data_root, split="trainval", transform=None, download=True
            )
        elif dataset_name == "fgvc100":
            dataset = torchvision.datasets.FGVCAircraft(
                root=data_root, split="trainval", transform=None, download=True
            )
        elif dataset_name == "cub200":
            dataset = EXT_CUB200(root=data_root)
        elif dataset_name == "treeversity2":
            dataset = ext_treeversity_dataset(data_root=data_root, train=True, transform=None, num_selected=2)
        elif dataset_name == "treeversity3":
            dataset = ext_treeversity_dataset(data_root=data_root, train=True, transform=None, num_selected=3)
        elif dataset_name == "benthic8":
            dataset = ext_benthic_dataset(data_root=data_root, train=True, transform=None, num_selected=2)
        else:
            raise ValueError(f"Unsupported dataset: {args.dataset}")

        def collate_fn(batch: Sequence[Tuple[Any, int]]) -> Tuple[List[Any], torch.Tensor]:
            images = [img.convert("RGB") for img, _ in batch]
            labels = torch.tensor([label for _, label in batch], dtype=torch.long)
            return images, labels

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate_fn,
        )

    @torch.no_grad()
    def _build_text_features(
        self,
        class_names: Sequence[str],
        templates: Sequence[str],
        processor: Blip2Processor,
        text_model: Blip2TextModelWithProjection,
    ) -> torch.Tensor:
        """Build class text prototypes by averaging template embeddings."""
        all_class_features: List[torch.Tensor] = []

        for class_name in class_names:
            texts = [template.format(class_name) for template in templates]
            inputs = processor(
                text=texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            inputs = {key: value.to(self.device) for key, value in inputs.items()}

            outputs = text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                return_dict=True,
            )

            # BLIP2-with-projection exposes text_embeds. We use the first token
            # embedding for compatibility with the user's original code.
            text_feat = outputs.text_embeds[:, 0]
            text_feat = l2_normalize(text_feat, dim=-1)
            text_feat = l2_normalize(text_feat.mean(dim=0, keepdim=True), dim=-1)
            all_class_features.append(text_feat.squeeze(0))

        return torch.stack(all_class_features, dim=0)
    @torch.no_grad()
    def extractor_feature(
        self,
        args: Any,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract or load cached BLIP2 image features and zero-shot logits.

        Returns:
            image_features: Tensor with shape [N, D].
            logits: Tensor with shape [N, C].
        """
        if device is None:
            device = self.device
        device = torch.device(device)

        cache_dir = Path(args.model_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        cache_file = cache_dir / f"{args.features}-{args.dataset}.pt"
        legacy_cache_file = cache_dir / f"{args.features}-{args.dataset}.npy"

        if cache_file.exists():
            logger.info("Loading cached features from %s", cache_file)
            cache = torch.load(cache_file, map_location=device, weights_only=False)
            if isinstance(cache, dict):
                image_features = cache["image_features"]
                logits = cache["logits"]
            else:
                # Backward compatibility with the original list format:
                # [features, text_features, logits]
                image_features, logits = cache[0], cache[2]

            return image_features.cpu(), logits.cpu()

        if legacy_cache_file.exists():
            logger.warning(
                "Loading legacy torch cache with .npy suffix from %s. "
                "Consider renaming/rebuilding it as .pt.",
                legacy_cache_file,
            )
            cache = torch.load(legacy_cache_file, map_location=device, weights_only=False)
            image_features, logits = cache[0], cache[2]
            return image_features.cpu(), logits.cpu()

        logger.info("Extracting %s features on %s", args.features, device)
        model_name_or_path = args.blip2_model_path
        local_files_only = bool(getattr(args, "local_files_only", False))

        processor = Blip2Processor.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        text_model = Blip2TextModelWithProjection.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        ).to(device).eval()
        vision_model = Blip2VisionModelWithProjection.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        ).to(device).eval()

        dataloader = self._build_dataset_and_loader(args, processor)

        class_file = Path("./text_classes") / f"{args.dataset}_classes.json"
        class_names = load_class_names(class_file)
        templates = ZEROSHOT_TEMPLATES[args.dataset]

        logger.info("Building text features for %s", args.dataset)
        text_features = self._build_text_features(
            class_names=class_names,
            templates=templates,
            processor=processor,
            text_model=text_model,
        )

        logger.info("Extracting image features for %s", args.dataset)
        all_features: List[np.ndarray] = []
        all_logits: List[np.ndarray] = []
        for images, labels in tqdm(dataloader, desc="Extracting BLIP2 features"):
            inputs = processor(images=images, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}

            image_outputs = vision_model(
                pixel_values=inputs["pixel_values"],
                return_dict=True,
            )

            image_features = image_outputs.image_embeds[:, 0]
            image_features = l2_normalize(image_features, dim=-1)

            logits = image_features @ text_features.t()
            all_features.append(image_features.cpu().numpy())
            all_logits.append(logits.cpu().numpy())

        image_features_tensor = torch.from_numpy(np.vstack(all_features)).float()
        logits_tensor = torch.from_numpy(np.vstack(all_logits)).float()

        torch.save(
            {
                "image_features": image_features_tensor,
                "text_features": text_features.cpu(),
                "logits": logits_tensor,
                "dataset": args.dataset,
                "feature_extractor": args.features,
                "model_name_or_path": str(model_name_or_path),
            },
            cache_file,
        )
        logger.info("Saved feature cache to %s", cache_file)

        return image_features_tensor, logits_tensor

    @torch.no_grad()
    def recon_candidate_set(
        self,
        all_feature: torch.Tensor,
        new_partial_label: torch.Tensor,
        outputs_soft_labels: torch.Tensor,
        args: Any,
        train_pY: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstruct candidate-label sets using ball-aware and global neighbors."""
        del all_feature  # Neighborhoods consistently use the configured feature source.

        device = self.device
        new_partial_label = new_partial_label.to(device).float()
        outputs_soft_labels = outputs_soft_labels.to(device).float()
        train_pY = train_pY.to(device).float()

        reconstructed = torch.zeros_like(new_partial_label, device=device)
        total_noise = torch.zeros(len(self.feature), device=device)
        ball_label_per_sample = torch.zeros(len(self.feature), dtype=torch.long, device=device)

        ball_sizes: List[int] = []

        top_mean = (outputs_soft_labels > outputs_soft_labels.mean(dim=1, keepdim=True)).float()

        for ball_id, ball_indices in enumerate(self.sample_idx):
            ball_indices = ball_indices.to(device).long()
            if ball_indices.numel() == 0:
                continue

            ball_partial_label = new_partial_label[ball_indices]
            ball_prob = outputs_soft_labels[ball_indices]
            ball_train_pY = train_pY[ball_indices]

            ball_prob_masked = ball_prob * ball_train_pY
            gb_label = torch.argmax(ball_prob_masked.mean(dim=0))
            self.ball_label[ball_id] = gb_label.long()

            if ball_indices.numel() == 1:
                reconstructed[ball_indices] = new_partial_label[ball_indices]
                ball_sizes.append(1)
                continue

            k = min(ball_indices.numel(), args.local_knn)
            ball_label_per_sample[ball_indices] = gb_label

            ball_vl_feature = self.vl_feature[ball_indices]
            dot_sim = ball_vl_feature @ ball_vl_feature.t()
            knn_val, knn_idx = torch.topk(dot_sim, k=k, dim=1)

            sparse_sim = torch.zeros_like(dot_sim)
            sparse_sim.scatter_(1, knn_idx, knn_val)

            q_hat = F.softmax(sparse_sim @ outputs_soft_labels[ball_indices], dim=1)
            q_label = torch.argmax(q_hat, dim=-1)
            ball_sizes.append(ball_indices.numel())

            intersection = top_mean[ball_indices] * ball_partial_label
            local_range = torch.arange(ball_indices.numel(), device=device)
            reliable = intersection[local_range, q_label] == 1

            total_noise[ball_indices[~reliable]] = 1
            total_noise[ball_indices[reliable]] = 0

        noise_idx = torch.where(total_noise == 1)[0]
        noise_plabel = new_partial_label.clone().detach()
        noise_plabel[noise_idx] = top_mean[noise_idx]

        revised_soft_labels = safe_row_normalize(outputs_soft_labels * noise_plabel)

        # Global neighbor propagation without explicitly constructing the full NxN matrix.
        global_k = int(getattr(args, "global_knn", 5))
        knn_batch_size = int(getattr(args, "knn_batch_size", 1024))
        knn_val, knn_idx = batched_topk_similarity(
            query=self.vl_feature,
            key=self.vl_feature,
            k=global_k,
            batch_size=knn_batch_size,
        )

        neighbor_weights = knn_val.reshape(knn_val.shape[0], -1, 1)
        neighbor_outputs = revised_soft_labels[knn_idx]
        q_hat_global = F.softmax(torch.sum(neighbor_outputs * neighbor_weights, dim=1), dim=1)

        selected_candidates = noise_plabel
        threshold_score = (q_hat_global * selected_candidates).max(dim=1)[0] / args.lamb
        threshold = (q_hat_global * selected_candidates > threshold_score.unsqueeze(-1)).sum(1)
        threshold = torch.clamp(
            threshold,
            torch.ones_like(threshold),
            new_partial_label.sum(1)).long()

        reconstructed = torch.zeros_like(selected_candidates)
        _, sorted_idx = torch.sort(q_hat_global * selected_candidates, dim=1, descending=True)

        for sample_i in range(reconstructed.size(0)):
            reconstructed[sample_i, sorted_idx[sample_i, : threshold[sample_i]]] = 1.0

        predicted_y = torch.argmax(outputs_soft_labels, dim=1)
        same_as_ball = torch.where(predicted_y == ball_label_per_sample)[0]
        missing_pred = reconstructed[same_as_ball, predicted_y[same_as_ball]] != 1
        if missing_pred.numel() > 0:
            missing_idx = same_as_ball[missing_pred]
            reconstructed[missing_idx, predicted_y[missing_idx]] = 1.0

        self.num_ball = len(ball_sizes)

        if ball_sizes:
            ball_sizes_np = np.asarray(ball_sizes)
            logger.info(
                "Granular balls: count=%d, size min=%d, max=%d, mean=%.2f.",
                len(ball_sizes), int(ball_sizes_np.min()), int(ball_sizes_np.max()),
                float(ball_sizes_np.mean()),
            )
        logger.info(
            "SANS separated %d/%d samples; mean candidate-set size changed from %.2f to %.2f.",
            int(total_noise.sum().item()), total_noise.numel(),
            new_partial_label.sum(dim=1).float().mean().item(),
            reconstructed.sum(dim=1).float().mean().item(),
        )
        return reconstructed.detach()


__all__ = [
    "GB",
    "GBC",
    "SANS",
    "division",
    "init_GB",
    "l2_normalize",
    "safe_row_normalize",
    "batched_topk_similarity",
]
