"""Phase 2: custom CNN detector trained from scratch with a manual training loop.

Model: a compact, anchor-free, CenterNet-style detector.
    * Encoder  : 5 stages of plain conv + residual blocks (no off-the-shelf backbone).
    * Decoder  : FPN-like top-down path with lateral skip connections to stride 4.
    * Heads    : class heat-map, box size, sub-pixel centre offset.
Loss  : penalty-reduced focal loss (heat-map) + masked L1 (size, offset).
Sched : linear warm-up -> cosine decay (``LambdaLR``).
Stop  : patience-based early stopping on validation loss.
Track : TensorBoard (default) or Weights & Biases, incl. augmented sample images.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torchvision.ops import box_iou

from dataset import COCODetectionDataset, build_dataloaders, denormalize_image

LOGGER = logging.getLogger("train")
STRIDE = 4


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class ConvBNAct(nn.Sequential):
    """Conv -> BatchNorm -> SiLU."""

    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1) -> None:
        super().__init__(
            nn.Conv2d(c_in, c_out, k, s, padding=k // 2, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    """Two 3x3 convs with an identity skip: y = x + F(x)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels, 3)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


def make_stage(c_in: int, c_out: int, blocks: int) -> nn.Sequential:
    """Strided downsampling conv followed by ``blocks`` residual blocks."""
    layers: List[nn.Module] = [ConvBNAct(c_in, c_out, 3, s=2)]
    layers += [ResidualBlock(c_out) for _ in range(blocks)]
    return nn.Sequential(*layers)


class CenterDetector(nn.Module):
    """Anchor-free detector; output stride 4."""

    def __init__(self, num_classes: int, widths: Tuple[int, ...] = (32, 64, 128, 256, 256),
                 depths: Tuple[int, ...] = (1, 2, 2, 1), head_width: int = 64) -> None:
        super().__init__()
        w0, w1, w2, w3, w4 = widths
        self.stem = ConvBNAct(3, w0, 3, s=2)                  # stride 2
        self.stage1 = make_stage(w0, w1, depths[0])           # stride 4   (c1)
        self.stage2 = make_stage(w1, w2, depths[1])           # stride 8   (c2)
        self.stage3 = make_stage(w2, w3, depths[2])           # stride 16  (c3)
        self.stage4 = make_stage(w3, w4, depths[3])           # stride 32  (c4)

        self.lat3 = nn.Conv2d(w3, head_width, 1)
        self.lat2 = nn.Conv2d(w2, head_width, 1)
        self.lat1 = nn.Conv2d(w1, head_width, 1)
        self.top = nn.Conv2d(w4, head_width, 1)
        self.smooth3 = ConvBNAct(head_width, head_width, 3)
        self.smooth2 = ConvBNAct(head_width, head_width, 3)
        self.smooth1 = ConvBNAct(head_width, head_width, 3)

        self.heat_head = self._head(head_width, num_classes)
        self.size_head = self._head(head_width, 2)
        self.offset_head = self._head(head_width, 2)
        nn.init.constant_(self.heat_head[-1].bias, -2.19)     # prior p = 0.1
        self._init_weights()

    @staticmethod
    def _head(c_in: int, c_out: int) -> nn.Sequential:
        return nn.Sequential(ConvBNAct(c_in, c_in, 3), nn.Conv2d(c_in, c_out, 1))

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d) and module.out_channels > 4:
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    @staticmethod
    def _up_add(top: torch.Tensor, lateral: torch.Tensor) -> torch.Tensor:
        return lateral + F.interpolate(top, size=lateral.shape[-2:], mode="nearest")

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.stem(x)
        c1 = self.stage1(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)
        p3 = self.smooth3(self._up_add(self.top(c4), self.lat3(c3)))
        p2 = self.smooth2(self._up_add(p3, self.lat2(c2)))
        p1 = self.smooth1(self._up_add(p2, self.lat1(c1)))
        return {"heat": self.heat_head(p1), "size": self.size_head(p1),
                "offset": self.offset_head(p1)}


# --------------------------------------------------------------------------- #
# Targets, loss, decoding
# --------------------------------------------------------------------------- #
def encode_targets(targets: List[Dict[str, Any]], num_classes: int, img_size: int,
                   stride: int = STRIDE) -> Dict[str, torch.Tensor]:
    """Rasterise boxes into dense CenterNet-style training targets (CPU, numpy)."""
    out = img_size // stride
    batch = len(targets)
    heat = np.zeros((batch, num_classes, out, out), dtype=np.float32)
    size = np.zeros((batch, 2, out, out), dtype=np.float32)
    offset = np.zeros((batch, 2, out, out), dtype=np.float32)
    mask = np.zeros((batch, 1, out, out), dtype=np.float32)
    xs = np.arange(out, dtype=np.float32)[None, :]
    ys = np.arange(out, dtype=np.float32)[:, None]

    for b, target in enumerate(targets):
        boxes = target["boxes"].numpy() / stride
        labels = target["labels"].numpy()
        for (x1, y1, x2, y2), label in zip(boxes, labels):
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            ix = int(min(max(cx, 0), out - 1))
            iy = int(min(max(cy, 0), out - 1))
            sx, sy = max(w / 6.0, 0.8), max(h / 6.0, 0.8)    # elliptical gaussian
            gauss = np.exp(-(((xs - ix) ** 2) / (2 * sx ** 2) + ((ys - iy) ** 2) / (2 * sy ** 2)))
            heat[b, label] = np.maximum(heat[b, label], gauss)
            heat[b, label, iy, ix] = 1.0
            size[b, :, iy, ix] = (w, h)
            offset[b, :, iy, ix] = (cx - ix, cy - iy)
            mask[b, 0, iy, ix] = 1.0
    return {k: torch.from_numpy(v) for k, v in
            dict(heat=heat, size=size, offset=offset, mask=mask).items()}


class TargetCollator:
    """Collate fn that also builds dense targets inside DataLoader workers."""

    def __init__(self, num_classes: int, img_size: int) -> None:
        self.num_classes, self.img_size = num_classes, img_size

    def __call__(self, batch: List[Tuple[torch.Tensor, Dict[str, Any]]]
                 ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], List[Dict[str, Any]]]:
        images = torch.stack([b[0] for b in batch], dim=0)
        raw = [b[1] for b in batch]
        return images, encode_targets(raw, self.num_classes, self.img_size), raw


class CenterNetLoss(nn.Module):
    """Penalty-reduced focal loss + masked L1 for size and offset."""

    def __init__(self, size_weight: float = 0.1, offset_weight: float = 1.0,
                 alpha: float = 2.0, beta: float = 4.0) -> None:
        super().__init__()
        self.size_weight, self.offset_weight = size_weight, offset_weight
        self.alpha, self.beta = alpha, beta

    def forward(self, preds: Dict[str, torch.Tensor], gt: Dict[str, torch.Tensor]
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # Focal term in float32 and clamped for numerical safety.
        prob = torch.sigmoid(preds["heat"].float()).clamp(1e-4, 1.0 - 1e-4)
        target = gt["heat"]
        pos = target.eq(1.0).float()
        neg_w = torch.pow(1.0 - target, self.beta)
        pos_loss = (torch.log(prob) * torch.pow(1.0 - prob, self.alpha) * pos).sum()
        neg_loss = (torch.log(1.0 - prob) * torch.pow(prob, self.alpha) * neg_w * (1.0 - pos)).sum()
        num_pos = pos.sum().clamp(min=1.0)
        heat_loss = -(pos_loss + neg_loss) / num_pos

        mask = gt["mask"]
        denom = mask.sum().clamp(min=1.0) * 2.0
        size_loss = (F.l1_loss(preds["size"], gt["size"], reduction="none") * mask).sum() / denom
        off_loss = (F.l1_loss(preds["offset"], gt["offset"], reduction="none") * mask).sum() / denom
        total = heat_loss + self.size_weight * size_loss + self.offset_weight * off_loss
        return total, {"heat": heat_loss.item(), "size": size_loss.item(), "offset": off_loss.item()}


@torch.no_grad()
def decode_predictions(preds: Dict[str, torch.Tensor], top_k: int = 50,
                       stride: int = STRIDE) -> List[Dict[str, torch.Tensor]]:
    """Heat-map peaks (3x3 max-pool NMS) -> boxes in input-pixel xyxy."""
    heat = torch.sigmoid(preds["heat"])
    keep = (F.max_pool2d(heat, 3, stride=1, padding=1) == heat).float()
    heat = heat * keep
    batch, classes, height, width = heat.shape
    scores, flat = heat.reshape(batch, -1).topk(min(top_k, classes * height * width), dim=1)
    labels = flat // (height * width)
    pix = flat % (height * width)
    ys, xs = (pix // width).float(), (pix % width).float()
    results = []
    for b in range(batch):
        iy, ix = ys[b].long(), xs[b].long()
        off = preds["offset"][b][:, iy, ix]
        wh = preds["size"][b][:, iy, ix].clamp(min=0.0)
        cx, cy = xs[b] + off[0], ys[b] + off[1]
        boxes = torch.stack([cx - wh[0] / 2, cy - wh[1] / 2,
                             cx + wh[0] / 2, cy + wh[1] / 2], dim=1) * stride
        results.append({"boxes": boxes, "scores": scores[b], "labels": labels[b]})
    return results


# --------------------------------------------------------------------------- #
# Metric: AP@IoU (all-point interpolation, per class, mean over present classes)
# --------------------------------------------------------------------------- #
def average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    rec = np.concatenate([[0.0], recalls, [1.0]])
    prec = np.concatenate([[0.0], precisions, [0.0]])
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    changed = np.where(rec[1:] != rec[:-1])[0]
    return float(np.sum((rec[changed + 1] - rec[changed]) * prec[changed + 1]))


def mean_average_precision(preds: List[Dict[str, torch.Tensor]], gts: List[Dict[str, torch.Tensor]],
                           num_classes: int, iou_thr: float = 0.5) -> float:
    aps: List[float] = []
    for cls in range(num_classes):
        n_gt = sum(int((g["labels"] == cls).sum()) for g in gts)
        if n_gt == 0:
            continue
        detections = []
        for img_idx, p in enumerate(preds):
            sel = p["labels"] == cls
            for box, score in zip(p["boxes"][sel], p["scores"][sel]):
                detections.append((float(score), img_idx, box))
        detections.sort(key=lambda d: -d[0])
        matched = [torch.zeros(int((g["labels"] == cls).sum()), dtype=torch.bool) for g in gts]
        tp = np.zeros(len(detections))
        for d_idx, (_, img_idx, box) in enumerate(detections):
            g_boxes = gts[img_idx]["boxes"][gts[img_idx]["labels"] == cls]
            if len(g_boxes) == 0:
                continue
            ious = box_iou(box[None].cpu(), g_boxes.cpu())[0]
            best = int(ious.argmax())
            if ious[best] >= iou_thr and not matched[img_idx][best]:
                matched[img_idx][best] = True
                tp[d_idx] = 1.0
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(1.0 - tp)
        recalls = cum_tp / n_gt
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
        aps.append(average_precision(recalls, precisions) if len(detections) else 0.0)
    return float(np.mean(aps)) if aps else 0.0


# --------------------------------------------------------------------------- #
# Scheduler / early stopping / tracking
# --------------------------------------------------------------------------- #
def warmup_cosine(optimizer: torch.optim.Optimizer, total_epochs: int, warmup_epochs: int,
                  min_factor: float = 0.01) -> LambdaLR:
    """LR multiplier: linear warm-up, then cosine decay to ``min_factor``."""
    def factor(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return min_factor + (1 - min_factor) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return LambdaLR(optimizer, lr_lambda=factor)


class EarlyStopping:
    """Stops when the monitored value hasn't improved by ``min_delta`` for ``patience`` epochs."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4) -> None:
        self.patience, self.min_delta = patience, min_delta
        self.best = float("inf")
        self.counter = 0

    def step(self, value: float) -> Tuple[bool, bool]:
        """Returns ``(improved, should_stop)``."""
        if value < self.best - self.min_delta:
            self.best, self.counter = value, 0
            return True, False
        self.counter += 1
        return False, self.counter >= self.patience


class Tracker:
    """Thin wrapper over TensorBoard / W&B / nothing."""

    def __init__(self, kind: str, out_dir: Path, config: Dict[str, Any], project: str) -> None:
        self.kind = kind
        self._tb = self._wandb = None
        if kind == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter
            self._tb = SummaryWriter(log_dir=str(out_dir / "tensorboard"))
            self._tb.add_text("config", json.dumps(config, indent=2))
        elif kind == "wandb":
            import wandb
            self._wandb = wandb
            wandb.init(project=project, config=config, dir=str(out_dir))

    def scalars(self, values: Dict[str, float], step: int) -> None:
        if self._tb:
            for key, val in values.items():
                self._tb.add_scalar(key, val, step)
        if self._wandb:
            self._wandb.log({**values, "epoch": step}, step=step)

    def image(self, tag: str, image_rgb: np.ndarray, step: int) -> None:
        if self._tb:
            self._tb.add_image(tag, image_rgb, step, dataformats="HWC")
        if self._wandb:
            self._wandb.log({tag: self._wandb.Image(image_rgb)}, step=step)

    def close(self) -> None:
        if self._tb:
            self._tb.close()
        if self._wandb:
            self._wandb.finish()


def draw_boxes(image_rgb: np.ndarray, boxes: np.ndarray, labels: np.ndarray,
               names: List[str], scores: Optional[np.ndarray] = None,
               color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    canvas = np.ascontiguousarray(image_rgb.copy())
    for i, (box, label) in enumerate(zip(boxes.astype(int), labels)):
        cv2.rectangle(canvas, (box[0], box[1]), (box[2], box[3]), color, 1)
        text = names[int(label)] + (f" {scores[i]:.2f}" if scores is not None else "")
        cv2.putText(canvas, text, (box[0], max(box[1] - 3, 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    return canvas


def sample_grid(images: torch.Tensor, boxes: List[np.ndarray], labels: List[np.ndarray],
                names: List[str], scores: Optional[List[np.ndarray]] = None,
                n: int = 8, color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    tiles = [draw_boxes(denormalize_image(images[i]), boxes[i], labels[i], names,
                        None if scores is None else scores[i], color)
             for i in range(min(n, len(images)))]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)])


# --------------------------------------------------------------------------- #
# Train / evaluate
# --------------------------------------------------------------------------- #
def train_one_epoch(model: nn.Module, loader, criterion: nn.Module, optimizer: torch.optim.Optimizer,
                    device: torch.device, grad_clip: float) -> Dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "heat": 0.0, "size": 0.0, "offset": 0.0}
    n_batches = 0
    for images, gt, _ in loader:
        images = images.to(device, non_blocking=True)
        gt = {k: v.to(device, non_blocking=True) for k, v in gt.items()}
        optimizer.zero_grad(set_to_none=True)
        loss, parts = criterion(model(images), gt)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss; lower the LR or inspect the data.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        totals["loss"] += loss.item()
        for key, val in parts.items():
            totals[key] += val
        n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in totals.items()}


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion: nn.Module, device: torch.device,
             num_classes: int, class_names: List[str]
             ) -> Tuple[Dict[str, float], Optional[np.ndarray]]:
    model.eval()
    total, n_batches = 0.0, 0
    preds_all: List[Dict[str, torch.Tensor]] = []
    gts_all: List[Dict[str, torch.Tensor]] = []
    preview: Optional[np.ndarray] = None
    for images, gt, raw in loader:
        images_dev = images.to(device)
        outputs = model(images_dev)
        loss, _ = criterion(outputs, {k: v.to(device) for k, v in gt.items()})
        total += loss.item()
        n_batches += 1
        decoded = decode_predictions(outputs)
        preds_all += [{k: v.cpu() for k, v in d.items()} for d in decoded]
        gts_all += [{"boxes": r["boxes"], "labels": r["labels"]} for r in raw]
        if preview is None:
            keep = [d["scores"].cpu().numpy() > 0.3 for d in decoded]
            preview = sample_grid(
                images, [d["boxes"].cpu().numpy()[k] for d, k in zip(decoded, keep)],
                [d["labels"].cpu().numpy()[k] for d, k in zip(decoded, keep)], class_names,
                [d["scores"].cpu().numpy()[k] for d, k in zip(decoded, keep)], color=(255, 80, 0))
    metrics = {"loss": total / max(n_batches, 1),
               "mAP50": mean_average_precision(preds_all, gts_all, num_classes, 0.5)}
    return metrics, preview


@dataclass
class TrainConfig:
    ann: str
    images: str
    out_dir: str = "outputs"
    epochs: int = 60
    batch_size: int = 16
    img_size: int = 320
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    patience: int = 10
    grad_clip: float = 10.0
    val_fraction: float = 0.2
    seed: int = 42
    num_workers: int = 2
    tracker: str = "tensorboard"
    project: str = "augle-ai-intern"
    max_samples: Optional[int] = None
    device: str = "auto"


def run_training(cfg: TrainConfig) -> Dict[str, Any]:
    seed_everything(cfg.seed)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if cfg.device == "auto" else cfg.device))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from dataset import CocoIndex
    num_classes = len(CocoIndex(Path(cfg.ann)).categories)
    collator = TargetCollator(num_classes, cfg.img_size)
    train_loader, val_loader, train_set = build_dataloaders(
        cfg.images, cfg.ann, cfg.img_size, cfg.batch_size, cfg.val_fraction, cfg.seed,
        cfg.num_workers, collate_fn=collator, max_samples=cfg.max_samples)
    names = train_set.class_names

    model = CenterDetector(num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    LOGGER.info("device=%s | params=%.2fM | classes=%s", device, n_params / 1e6, names)

    criterion = CenterNetLoss()
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = warmup_cosine(optimizer, cfg.epochs, cfg.warmup_epochs)
    stopper = EarlyStopping(cfg.patience)
    tracker = Tracker(cfg.tracker, out_dir, vars(cfg) | {"params": n_params}, cfg.project)

    log_path = out_dir / "metrics_log.jsonl"
    log_path.write_text("")
    best_path = out_dir / "best.pt"
    history: List[Dict[str, Any]] = []

    for epoch in range(1, cfg.epochs + 1):
        started = time.time()
        train_set.set_epoch(epoch)
        lr = optimizer.param_groups[0]["lr"]
        train_m = train_one_epoch(model, train_loader, criterion, optimizer, device, cfg.grad_clip)
        val_m, val_preview = evaluate(model, val_loader, criterion, device, num_classes, names)
        scheduler.step()
        improved, stop = stopper.step(val_m["loss"])

        record = {"epoch": epoch, "lr": lr, "train_loss": train_m["loss"],
                  "train_heat": train_m["heat"], "train_size": train_m["size"],
                  "train_offset": train_m["offset"], "val_loss": val_m["loss"],
                  "val_mAP50": val_m["mAP50"], "best": improved,
                  "epoch_seconds": round(time.time() - started, 2)}
        history.append(record)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        tracker.scalars({"lr": lr, "loss/train": train_m["loss"], "loss/val": val_m["loss"],
                         "loss/train_heat": train_m["heat"], "loss/train_size": train_m["size"],
                         "metric/val_mAP50": val_m["mAP50"]}, epoch)

        # augmented training samples with their transformed GT boxes + val predictions
        images, _, raw = next(iter(train_loader))
        tracker.image("samples/train_augmented", sample_grid(
            images, [r["boxes"].numpy() for r in raw], [r["labels"].numpy() for r in raw], names), epoch)
        if val_preview is not None:
            tracker.image("samples/val_predictions", val_preview, epoch)

        LOGGER.info("epoch %03d | lr %.2e | train %.4f | val %.4f | mAP50 %.3f%s",
                    epoch, lr, train_m["loss"], val_m["loss"], val_m["mAP50"],
                    "  *best*" if improved else "")
        if improved:
            torch.save({"model": model.state_dict(), "class_names": names, "epoch": epoch,
                        "img_size": cfg.img_size, "config": vars(cfg)}, best_path)
        if stop:
            LOGGER.info("early stopping at epoch %d (no val-loss gain for %d epochs)",
                        epoch, cfg.patience)
            break

    tracker.close()
    best = min(history, key=lambda r: r["val_loss"])

    # Reload the best checkpoint and perform an independent final validation pass.
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    final_m, _ = evaluate(model, val_loader, criterion, device, num_classes, names)

    summary = {"epochs_run": len(history), "best_epoch": best["epoch"],
               "best_val_loss": best["val_loss"], "best_val_mAP50": best["val_mAP50"],
               "final_val_loss": final_m["loss"], "final_val_mAP50": final_m["mAP50"],
               "early_stopped": len(history) < cfg.epochs, "params": n_params}
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    LOGGER.info("summary: %s", summary)
    return summary


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train the custom CenterNet-style detector")
    parser.add_argument("--ann", default="data/annotations/instances.json")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=320)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--tracker", choices=["tensorboard", "wandb", "none"], default="tensorboard")
    parser.add_argument("--project", default="augle-ai-intern")
    parser.add_argument("--max-samples", type=int, default=None, help="debug: cap #train images")
    parser.add_argument("--device", default="auto")
    ns = parser.parse_args()
    return TrainConfig(ann=ns.ann, images=ns.images, out_dir=ns.out_dir, epochs=ns.epochs,
                       batch_size=ns.batch_size, img_size=ns.img_size, lr=ns.lr,
                       weight_decay=ns.weight_decay, warmup_epochs=ns.warmup_epochs,
                       patience=ns.patience, val_fraction=ns.val_fraction, seed=ns.seed,
                       num_workers=ns.num_workers, tracker=ns.tracker, project=ns.project,
                       max_samples=ns.max_samples, device=ns.device)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    run_training(parse_args())
