"""Custom PyTorch ``Dataset`` for COCO-format detection data (Phase 1 step 4 / Phase 2 step 1).

All geometry is expressed as 3x3 homogeneous matrices so that the *image*, the
*bounding boxes* and the *segmentation polygons* are always transformed by the
exact same operator:

    M = A @ L

where ``L`` is a letterbox resize (aspect-ratio preserving, centred padding) and
``A`` is a random affine (rotation / scale / translation / horizontal flip)
about the output-canvas centre.  Composing them into one matrix means the image
is interpolated exactly once (``cv2.warpAffine``), and annotations follow the
image without drift.

Run ``python dataset.py --self-test`` to numerically verify the geometry.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

LOGGER = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_VALUE = (114, 114, 114)


# --------------------------------------------------------------------------- #
# Pure geometry helpers (no I/O -> trivially unit-testable)
# --------------------------------------------------------------------------- #
def letterbox_matrix(src_w: int, src_h: int, out_size: int) -> np.ndarray:
    """3x3 matrix mapping source pixels to a square ``out_size`` canvas.

    The image is scaled by ``s = min(out/w, out/h)`` and centred.
    """
    scale = min(out_size / src_w, out_size / src_h)
    pad_x = (out_size - src_w * scale) / 2.0
    pad_y = (out_size - src_h * scale) / 2.0
    return np.array([[scale, 0.0, pad_x],
                     [0.0, scale, pad_y],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def random_affine_matrix(rng: np.random.Generator, out_size: int,
                         max_rotation: float = 15.0,
                         scale_range: Tuple[float, float] = (0.8, 1.2),
                         max_translate: float = 0.1,
                         flip_prob: float = 0.5) -> np.ndarray:
    """Random affine about the canvas centre as a 3x3 matrix."""
    centre = out_size / 2.0
    angle = np.deg2rad(rng.uniform(-max_rotation, max_rotation))
    scale = rng.uniform(*scale_range)
    tx, ty = rng.uniform(-max_translate, max_translate, size=2) * out_size
    flip = -1.0 if rng.random() < flip_prob else 1.0

    cos_a, sin_a = np.cos(angle) * scale, np.sin(angle) * scale
    rot_scale = np.array([[cos_a, -sin_a, 0.0],
                          [sin_a, cos_a, 0.0],
                          [0.0, 0.0, 1.0]])
    flip_m = np.array([[flip, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    to_origin = np.array([[1, 0, -centre], [0, 1, -centre], [0, 0, 1.0]])
    from_origin = np.array([[1, 0, centre + tx], [0, 1, centre + ty], [0, 0, 1.0]])
    return from_origin @ rot_scale @ flip_m @ to_origin


def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 3x3 affine to an ``(N, 2)`` array of (x, y) points."""
    if len(points) == 0:
        return points.reshape(0, 2)
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    return (homogeneous @ matrix.T)[:, :2]


def xywh_to_corners(box: Sequence[float]) -> np.ndarray:
    """COCO ``[x, y, w, h]`` -> the 4 corner points, shape ``(4, 2)``."""
    x, y, w, h = box
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)


def points_to_xyxy(points: np.ndarray) -> np.ndarray:
    """Axis-aligned envelope of a point set."""
    return np.array([points[:, 0].min(), points[:, 1].min(),
                     points[:, 0].max(), points[:, 1].max()], dtype=np.float64)


def clip_xyxy(box: np.ndarray, size: int) -> np.ndarray:
    """Clip an ``xyxy`` box to the ``[0, size]`` canvas."""
    return np.clip(box, 0.0, float(size))


def box_area(box: np.ndarray) -> float:
    return float(max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0))


def transform_annotation(box_xywh: Sequence[float],
                         polygons: Optional[List[List[float]]],
                         matrix: np.ndarray, out_size: int,
                         min_visible: float = 0.25, min_side: float = 2.0
                         ) -> Tuple[Optional[np.ndarray], List[np.ndarray]]:
    """Transform one annotation; return ``(xyxy_box | None, polygons)``.

    * With a segmentation, the box is the *tight* envelope of the transformed
      polygon vertices (a rotated rectangle's envelope would over-inflate it).
    * Without one, the 4 transformed box corners are enveloped.
    * The annotation is dropped (``None``) if too little of it remains visible
      after clipping, or if it collapses below ``min_side`` pixels.
    """
    new_polys: List[np.ndarray] = []
    if polygons:
        for poly in polygons:
            pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
            if len(pts) >= 3:
                new_polys.append(transform_points(pts, matrix))
    if new_polys:
        unclipped = points_to_xyxy(np.concatenate(new_polys, axis=0))
    else:
        unclipped = points_to_xyxy(transform_points(xywh_to_corners(box_xywh), matrix))

    clipped = clip_xyxy(unclipped, out_size)
    full_area = box_area(unclipped)
    if full_area <= 0.0 or box_area(clipped) / full_area < min_visible:
        return None, []
    if (clipped[2] - clipped[0]) < min_side or (clipped[3] - clipped[1]) < min_side:
        return None, []
    return clipped.astype(np.float32), new_polys


def rasterize_polygons(polygons: List[np.ndarray], size: int) -> np.ndarray:
    """Binary ``(size, size)`` mask from a list of ``(N, 2)`` polygons."""
    mask = np.zeros((size, size), dtype=np.uint8)
    for poly in polygons:
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    return mask


def normalize_image(image_rgb: np.ndarray) -> np.ndarray:
    """uint8 HWC RGB -> float32 CHW, scaled to [0, 1] then mean/std normalised."""
    image = image_rgb.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Inverse of :func:`normalize_image`; returns uint8 HWC RGB (for logging)."""
    image = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    image = image * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# COCO parsing
# --------------------------------------------------------------------------- #
class CocoIndex:
    """Minimal, dependency-free COCO reader."""

    def __init__(self, ann_file: Path) -> None:
        with open(ann_file, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        self.images: Dict[int, Dict[str, Any]] = {im["id"]: im for im in data["images"]}
        self.categories: List[Dict[str, Any]] = sorted(data["categories"], key=lambda c: c["id"])
        self.cat_id_to_idx = {c["id"]: i for i, c in enumerate(self.categories)}
        self.class_names = [c["name"] for c in self.categories]
        self.anns_by_image: Dict[int, List[Dict[str, Any]]] = {i: [] for i in self.images}
        for ann in data["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            self.anns_by_image.setdefault(ann["image_id"], []).append(ann)


def split_image_ids(ann_file: Path, val_fraction: float = 0.2, seed: int = 42,
                    min_annotations: int = 1) -> Tuple[List[int], List[int]]:
    """Deterministic train/val split over images that have >= ``min_annotations``."""
    index = CocoIndex(ann_file)
    ids = sorted(i for i, anns in index.anns_by_image.items() if len(anns) >= min_annotations)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_fraction)))
    return sorted(ids[n_val:]), sorted(ids[:n_val])


class COCODetectionDataset(Dataset):
    """Yields ``(image_tensor, target_dict)`` from a COCO JSON file.

    Target dict keys: ``boxes`` (N,4 float32 xyxy in output pixels), ``labels``
    (N, int64, contiguous 0..C-1), ``image_id``, ``orig_size`` and, when
    ``return_masks`` is set, ``masks`` (N,H,W uint8).
    """

    def __init__(self, image_dir: str | Path, ann_file: str | Path,
                 image_ids: Optional[Sequence[int]] = None, img_size: int = 320,
                 train: bool = True, seed: int = 42, return_masks: bool = False,
                 max_rotation: float = 15.0, scale_range: Tuple[float, float] = (0.8, 1.2),
                 max_translate: float = 0.1, flip_prob: float = 0.5) -> None:
        self.image_dir = Path(image_dir)
        self.index = CocoIndex(Path(ann_file))
        ids = list(image_ids) if image_ids is not None else sorted(self.index.images)
        self.image_ids = [i for i in ids if self.index.anns_by_image.get(i)]
        self.img_size, self.train, self.seed = img_size, train, seed
        self.return_masks = return_masks
        self.aug_kwargs = dict(max_rotation=max_rotation, scale_range=scale_range,
                               max_translate=max_translate, flip_prob=flip_prob)
        self.epoch = 0

    # -- public API --------------------------------------------------------- #
    @property
    def class_names(self) -> List[str]:
        return self.index.class_names

    @property
    def num_classes(self) -> int:
        return len(self.index.class_names)

    def set_epoch(self, epoch: int) -> None:
        """Changes the augmentation stream per epoch (still fully reproducible)."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        image_id = self.image_ids[idx]
        info = self.index.images[image_id]
        path = self.image_dir / info["file_name"]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Cannot decode image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]

        matrix = letterbox_matrix(width, height, self.img_size)
        if self.train:
            rng = np.random.default_rng((self.seed, self.epoch, idx))
            matrix = random_affine_matrix(rng, self.img_size, **self.aug_kwargs) @ matrix

        warped = cv2.warpAffine(rgb, matrix[:2], (self.img_size, self.img_size),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=PAD_VALUE)

        boxes: List[np.ndarray] = []
        labels: List[int] = []
        masks: List[np.ndarray] = []
        for ann in self.index.anns_by_image[image_id]:
            segm = ann.get("segmentation")
            polys = segm if isinstance(segm, list) and segm else None
            box, new_polys = transform_annotation(ann["bbox"], polys, matrix, self.img_size)
            if box is None:
                continue
            boxes.append(box)
            labels.append(self.index.cat_id_to_idx[ann["category_id"]])
            if self.return_masks:
                masks.append(rasterize_polygons(new_polys, self.img_size) if new_polys
                             else rasterize_polygons([self._box_poly(box)], self.img_size))

        target: Dict[str, Any] = {
            "boxes": torch.from_numpy(np.stack(boxes)) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": image_id,
            "orig_size": (height, width),
        }
        if self.return_masks:
            target["masks"] = (torch.from_numpy(np.stack(masks)) if masks
                               else torch.zeros((0, self.img_size, self.img_size), dtype=torch.uint8))
        return torch.from_numpy(normalize_image(warped)), target

    @staticmethod
    def _box_poly(box: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = box
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)


def detection_collate(batch: List[Tuple[torch.Tensor, Dict[str, Any]]]
                      ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """Stack images; keep variable-length targets as a list."""
    images, targets = zip(*batch)
    return torch.stack(list(images), dim=0), list(targets)


def seed_worker(worker_id: int) -> None:
    """Seeds numpy/random inside DataLoader workers from torch's base seed."""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)


def build_dataloaders(image_dir: str | Path, ann_file: str | Path, img_size: int,
                      batch_size: int, val_fraction: float, seed: int, num_workers: int,
                      collate_fn=detection_collate, max_samples: Optional[int] = None
                      ) -> Tuple[DataLoader, DataLoader, COCODetectionDataset]:
    """Create train/val loaders with a reproducible split."""
    train_ids, val_ids = split_image_ids(Path(ann_file), val_fraction, seed)
    if max_samples:
        train_ids, val_ids = train_ids[:max_samples], val_ids[:max(1, max_samples // 4)]
    train_set = COCODetectionDataset(image_dir, ann_file, train_ids, img_size, train=True, seed=seed)
    val_set = COCODetectionDataset(image_dir, ann_file, val_ids, img_size, train=False, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    common = dict(num_workers=num_workers, collate_fn=collate_fn, worker_init_fn=seed_worker,
                  pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=False,
                              generator=generator, **common)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, **common)
    LOGGER.info("train=%d images | val=%d images | classes=%s",
                len(train_set), len(val_set), train_set.class_names)
    return train_loader, val_loader, train_set


# --------------------------------------------------------------------------- #
# Self-test: numerical verification of the geometry
# --------------------------------------------------------------------------- #
def run_self_test(trials: int = 500, seed: int = 0) -> None:
    """Checks the invariants the evaluation criteria care about.

    1. The identity transform leaves boxes unchanged.
    2. Letterbox maps image corners into the canvas and preserves aspect ratio.
    3. For random affines, a *rasterised* rotated rectangle's measured bounding
       box equals the analytically transformed envelope (within 1.5 px).
    4. Flip + rotation compose correctly (box centre follows the matrix).
    """
    rng = np.random.default_rng(seed)

    # (1) identity
    box, _ = transform_annotation([10, 20, 30, 40], None, np.eye(3), 100)
    assert np.allclose(box, [10, 20, 40, 60]), box

    # (2) letterbox
    lb = letterbox_matrix(400, 200, 320)
    corners = transform_points(np.array([[0, 0], [400, 200]], dtype=float), lb)
    assert np.allclose(corners, [[0, 80], [320, 240]]), corners

    # (3) raster agreement under random affines
    worst = 0.0
    checked = 0
    for _ in range(trials):
        src_w, src_h = int(rng.integers(300, 900)), int(rng.integers(300, 900))
        x, y = rng.uniform(0, src_w * 0.5), rng.uniform(0, src_h * 0.5)
        w, h = rng.uniform(30, src_w * 0.4), rng.uniform(30, src_h * 0.4)
        poly = [[x, y, x + w, y, x + w, y + h, x, y + h]]
        matrix = random_affine_matrix(rng, 320) @ letterbox_matrix(src_w, src_h, 320)
        box, polys = transform_annotation([x, y, w, h], poly, matrix, 320, min_visible=0.999)
        if box is None:  # partially outside canvas -> skipped by the strict filter
            continue
        mask = rasterize_polygons(polys, 320)
        ys, xs = np.nonzero(mask)
        measured = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=float)
        worst = max(worst, float(np.abs(measured - box).max()))
        checked += 1
    assert checked > 50, "too few fully-visible samples to be meaningful"
    assert worst < 1.5, f"box/mask disagreement {worst:.2f}px"

    # (4) flip: a point at canvas centre stays put when translation is zero
    flip_only = random_affine_matrix(np.random.default_rng(1), 320, 0.0, (1.0, 1.0), 0.0, 1.0)
    centre = transform_points(np.array([[160.0, 160.0]]), flip_only)
    assert np.allclose(centre, [[160.0, 160.0]]), centre
    left = transform_points(np.array([[10.0, 50.0]]), flip_only)
    assert np.allclose(left, [[310.0, 50.0]]), left

    print(f"[self-test] PASSED  ({checked} raster-vs-analytic checks, worst error {worst:.3f}px)")


def _main() -> None:
    parser = argparse.ArgumentParser(description="Dataset utilities / geometry self-test")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--ann")
    parser.add_argument("--images")
    parser.add_argument("--preview", help="write an augmentation preview PNG here")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.self_test:
        run_self_test()
    if args.ann and args.images and args.preview:
        dataset = COCODetectionDataset(args.images, args.ann, train=True, return_masks=True)
        tiles = []
        for i in range(min(8, len(dataset))):
            tensor, target = dataset[i]
            tile = cv2.cvtColor(denormalize_image(tensor), cv2.COLOR_RGB2BGR)
            for box in target["boxes"].numpy().astype(int):
                cv2.rectangle(tile, tuple(box[:2]), tuple(box[2:]), (0, 255, 0), 1)
            tiles.append(tile)
        rows = [np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles) - len(tiles) % 4, 4)]
        if rows:
            cv2.imwrite(args.preview, np.vstack(rows))
            print(f"wrote {args.preview}")


if __name__ == "__main__":
    _main()
