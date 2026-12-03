"""Phase 1: Playwright scraping + zero-shot auto-labelling (Grounding DINO [+ SAM]) -> COCO JSON.

Sub-commands
------------
scrape    Drive headless Chromium over Wikimedia Commons search results and download
          >= N high-resolution images of the target category (default: circuit boards).
annotate  Run Grounding DINO (text-prompted detection) and optionally SAM (box-prompted
          masks) over the images, then write ``instances.json`` in COCO format.
validate  Check a COCO file against the schema (run automatically after ``annotate``).
all       scrape -> annotate -> validate.

Heavy dependencies (playwright / torch / transformers) are imported lazily so that
``validate`` works in a minimal environment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import cv2
import numpy as np

LOGGER = logging.getLogger("collect_and_annotate")

DEFAULT_QUERIES = ["printed circuit board", "circuit board electronics", "motherboard",
                   "PCB electronic components", "electronic circuit board macro"]
DEFAULT_CATEGORIES = ["integrated circuit", "capacitor", "resistor", "connector"]
EXCLUDE_TITLE = re.compile(r"diagram|schematic|logo|icon|map|drawing|flag|screenshot|poster|"
                           r"layout|footprint|svg", re.IGNORECASE)
USER_AGENT = ("AugleInternDatasetBot/1.0 (research assignment; contact: your-email@example.com) "
              "Playwright")
COMMONS_SEARCH = "https://commons.wikimedia.org/w/index.php"
COMMONS_FILEPATH = "https://commons.wikimedia.org/wiki/Special:FilePath/"


# --------------------------------------------------------------------------- #
# 1. Browser automation
# --------------------------------------------------------------------------- #
def scrape_images(queries: List[str], out_dir: Path, target: int = 160, min_side: int = 600,
                  width: int = 1600, headless: bool = True, delay: float = 1.0,
                  max_pages_per_query: int = 8) -> List[Dict[str, Any]]:
    """Scrape and download images; returns provenance records (also written to sources.json)."""
    from playwright.sync_api import sync_playwright  # lazy import

    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    seen_titles: set = set()
    seen_hashes: set = set()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        context = browser.new_context(user_agent=USER_AGENT)
        page = context.new_page()
        for query in queries:
            for page_no in range(max_pages_per_query):
                if len(records) >= target:
                    break
                url = (f"{COMMONS_SEARCH}?search={quote(query + ' filetype:bitmap')}"
                       f"&title=Special:Search&profile=advanced&fulltext=1&ns6=1"
                       f"&limit=50&offset={page_no * 50}")
                LOGGER.info("search '%s' page %d", query, page_no + 1)
                page.goto(url, wait_until="domcontentloaded")
                titles = page.eval_on_selector_all(
                    ".mw-search-result-heading a", "els => els.map(e => e.getAttribute('title'))")
                if not titles:
                    break
                for title in titles:
                    if len(records) >= target:
                        break
                    if not title or title in seen_titles or EXCLUDE_TITLE.search(title):
                        continue
                    if not title.lower().endswith((".jpg", ".jpeg", ".png")):
                        continue
                    seen_titles.add(title)
                    record = _download_one(context, title, out_dir, len(records) + 1,
                                           min_side, width, seen_hashes)
                    if record:
                        records.append(record)
                        LOGGER.info("[%03d/%d] %s (%dx%d)", len(records), target, title,
                                    record["width"], record["height"])
                    time.sleep(delay)
        browser.close()

    (out_dir / "sources.json").write_text(json.dumps(records, indent=2))
    LOGGER.info("scraped %d images -> %s", len(records), out_dir)
    if len(records) < target:
        LOGGER.warning("only %d/%d images collected; add queries or lower --min-side", len(records), target)
    return records


def _download_one(context, title: str, out_dir: Path, index: int, min_side: int,
                  width: int, seen_hashes: set) -> Optional[Dict[str, Any]]:
    """Download one Commons file at ``width`` px (server-side resize), validate, de-duplicate."""
    file_name = title.split(":", 1)[-1].replace(" ", "_")
    url = f"{COMMONS_FILEPATH}{quote(file_name)}?width={width}"
    for attempt in range(3):
        response = context.request.get(url, timeout=60_000)
        if response.status == 429:  # rate limited -> back off
            time.sleep(5 * (attempt + 1))
            continue
        break
    else:
        return None
    if not response.ok:
        LOGGER.debug("skip %s (HTTP %s)", title, response.status)
        return None
    body = response.body()
    digest = hashlib.sha1(body).hexdigest()
    if digest in seen_hashes:
        return None
    image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    if image is None or min(image.shape[:2]) < min_side:
        return None
    seen_hashes.add(digest)
    out_name = f"img_{index:04d}.jpg"
    cv2.imwrite(str(out_dir / out_name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {"file_name": out_name, "width": int(image.shape[1]), "height": int(image.shape[0]),
            "source_title": title, "page_url": f"https://commons.wikimedia.org/wiki/{quote(title)}",
            "sha1": digest, "license_note": "See the Commons file page for author/licence."}


# --------------------------------------------------------------------------- #
# 2. Zero-shot annotation
# --------------------------------------------------------------------------- #
@dataclass
class Detection:
    box_xyxy: List[float]
    score: float
    category: str
    polygons: List[List[float]] = field(default_factory=list)
    mask_area: Optional[float] = None


def match_category(label: str, categories: List[str]) -> Optional[str]:
    """Map Grounding-DINO's free-text label to one prompt category (longest-substring match)."""
    label = label.lower().strip()
    hits = [c for c in categories if c in label]
    return max(hits, key=len) if hits else None


def mask_to_polygons(mask: np.ndarray, min_points: int = 3) -> List[List[float]]:
    """Binary mask -> COCO polygon list (flattened x,y lists)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if len(contour) >= min_points and cv2.contourArea(contour) > 4:
            polygons.append([float(v) for v in contour.reshape(-1)])
    return polygons


class ZeroShotAnnotator:
    """Grounding DINO for boxes, optional SAM for masks."""

    def __init__(self, categories: List[str], dino_id: str, sam_id: Optional[str],
                 device: str, box_threshold: float, text_threshold: float,
                 nms_iou: float, max_dets: int) -> None:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.categories = [c.lower() for c in categories]
        self.prompt = ". ".join(self.categories) + "."
        self.device = device
        self.box_threshold, self.text_threshold = box_threshold, text_threshold
        self.nms_iou, self.max_dets = nms_iou, max_dets
        self.processor = AutoProcessor.from_pretrained(dino_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(device).eval()
        self.sam = self.sam_processor = None
        if sam_id:
            from transformers import SamModel, SamProcessor
            self.sam_processor = SamProcessor.from_pretrained(sam_id)
            self.sam = SamModel.from_pretrained(sam_id).to(device).eval()

    def detect(self, image_rgb: np.ndarray) -> List[Detection]:
        from PIL import Image
        from torchvision.ops import batched_nms

        torch = self.torch
        height, width = image_rgb.shape[:2]
        pil = Image.fromarray(image_rgb)
        inputs = self.processor(images=pil, text=self.prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=self.box_threshold,
            text_threshold=self.text_threshold, target_sizes=[(height, width)])[0]

        boxes, scores, names = [], [], []
        for box, score, label in zip(result["boxes"], result["scores"], result["labels"]):
            category = match_category(str(label), self.categories)
            if category is None:
                continue
            boxes.append(box.cpu().numpy())
            scores.append(float(score))
            names.append(category)
        if not boxes:
            return []

        box_t = torch.tensor(np.stack(boxes), dtype=torch.float32)
        score_t = torch.tensor(scores)
        cls_t = torch.tensor([self.categories.index(n) for n in names])
        keep = batched_nms(box_t, score_t, cls_t, self.nms_iou)[: self.max_dets]
        detections = []
        for i in keep.tolist():
            x1, y1, x2, y2 = np.clip(box_t[i].numpy(), 0, [width, height, width, height])
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            detections.append(Detection([float(x1), float(y1), float(x2), float(y2)],
                                        scores[i], names[i]))
        if self.sam is not None and detections:
            self._add_masks(pil, detections)
        return detections

    def _add_masks(self, pil_image, detections: List[Detection]) -> None:
        torch = self.torch
        boxes = [[d.box_xyxy for d in detections]]
        inputs = self.sam_processor(pil_image, input_boxes=boxes, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.sam(**inputs, multimask_output=False)
        masks = self.sam_processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu())[0]          # (N, 1, H, W) bool
        for det, mask in zip(detections, masks):
            binary = mask[0].numpy().astype(np.uint8)
            det.polygons = mask_to_polygons(binary)
            det.mask_area = float(binary.sum())


# --------------------------------------------------------------------------- #
# 3. COCO structuring + validation
# --------------------------------------------------------------------------- #
def build_coco(per_image: List[Tuple[Dict[str, Any], List[Detection]]],
               categories: List[str], description: str) -> Dict[str, Any]:
    """Assemble a COCO dict from ``(image_info, detections)`` pairs."""
    coco: Dict[str, Any] = {
        "info": {"description": description, "version": "1.0", "year": datetime.now().year,
                 "date_created": datetime.now(timezone.utc).isoformat()},
        "licenses": [{"id": 1, "name": "See sources.json / Wikimedia Commons file pages", "url": ""}],
        "images": [], "annotations": [],
        "categories": [{"id": i + 1, "name": name, "supercategory": "component"}
                       for i, name in enumerate(categories)],
    }
    cat_id = {name.lower(): i + 1 for i, name in enumerate(categories)}
    ann_id = 1
    for image_id, (info, detections) in enumerate(per_image, start=1):
        coco["images"].append({"id": image_id, "file_name": info["file_name"],
                               "width": info["width"], "height": info["height"], "license": 1})
        for det in detections:
            x1, y1, x2, y2 = det.box_xyxy
            w, h = x2 - x1, y2 - y1
            coco["annotations"].append({
                "id": ann_id, "image_id": image_id, "category_id": cat_id[det.category],
                "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                "area": round(det.mask_area if det.mask_area else w * h, 2),
                "iscrowd": 0, "score": round(det.score, 4),
                "segmentation": [[round(v, 2) for v in poly] for poly in det.polygons],
            })
            ann_id += 1
    return coco


def validate_coco(coco: Dict[str, Any], image_dir: Optional[Path] = None, tol: float = 1.0) -> List[str]:
    """Return a list of schema violations (empty list == compliant)."""
    errors: List[str] = []
    for key in ("images", "annotations", "categories"):
        if not isinstance(coco.get(key), list):
            errors.append(f"missing/invalid top-level list '{key}'")
    if errors:
        return errors

    image_ids = [im.get("id") for im in coco["images"]]
    cat_ids = [c.get("id") for c in coco["categories"]]
    ann_ids = [a.get("id") for a in coco["annotations"]]
    for label, ids in (("image", image_ids), ("category", cat_ids), ("annotation", ann_ids)):
        if len(ids) != len(set(ids)):
            errors.append(f"duplicate {label} ids")
    images = {im["id"]: im for im in coco["images"] if "id" in im}

    for im in coco["images"]:
        for key, typ in (("id", int), ("file_name", str), ("width", int), ("height", int)):
            if not isinstance(im.get(key), typ):
                errors.append(f"image {im.get('id')}: bad '{key}'")
        if image_dir is not None and not (image_dir / str(im.get("file_name"))).exists():
            errors.append(f"image {im.get('id')}: file '{im.get('file_name')}' not found")
    for cat in coco["categories"]:
        if not isinstance(cat.get("id"), int) or not isinstance(cat.get("name"), str):
            errors.append(f"category {cat}: needs int id and str name")

    cat_set = set(cat_ids)
    for ann in coco["annotations"]:
        aid = ann.get("id")
        if ann.get("image_id") not in images:
            errors.append(f"annotation {aid}: unknown image_id")
            continue
        if ann.get("category_id") not in cat_set:
            errors.append(f"annotation {aid}: unknown category_id")
        bbox = ann.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox)):
            errors.append(f"annotation {aid}: bbox must be [x, y, w, h]")
            continue
        x, y, w, h = bbox
        im = images[ann["image_id"]]
        if w <= 0 or h <= 0:
            errors.append(f"annotation {aid}: non-positive bbox size")
        if x < -tol or y < -tol or x + w > im["width"] + tol or y + h > im["height"] + tol:
            errors.append(f"annotation {aid}: bbox outside image bounds")
        if not isinstance(ann.get("area"), (int, float)) or ann["area"] <= 0:
            errors.append(f"annotation {aid}: invalid area")
        if ann.get("iscrowd") not in (0, 1):
            errors.append(f"annotation {aid}: iscrowd must be 0/1")
        segm = ann.get("segmentation", [])
        if not isinstance(segm, list):
            errors.append(f"annotation {aid}: only polygon segmentation supported")
        else:
            for poly in segm:
                if len(poly) < 6 or len(poly) % 2:
                    errors.append(f"annotation {aid}: polygon needs >=3 (x,y) pairs")
    return errors


def validate_file(ann_file: Path, image_dir: Optional[Path]) -> bool:
    """Validate; log result; additionally try ``pycocotools`` if installed."""
    coco = json.loads(ann_file.read_text())
    errors = validate_coco(coco, image_dir)
    try:
        from pycocotools.coco import COCO  # optional second opinion
        COCO(str(ann_file))
        LOGGER.info("pycocotools loaded the file successfully")
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001 - surface any loader error
        errors.append(f"pycocotools failed: {exc}")
    if errors:
        for err in errors[:25]:
            LOGGER.error("schema: %s", err)
        LOGGER.error("COCO validation FAILED (%d problems)", len(errors))
        return False
    LOGGER.info("COCO validation PASSED: %d images, %d annotations, %d categories",
                len(coco["images"]), len(coco["annotations"]), len(coco["categories"]))
    return True


# --------------------------------------------------------------------------- #
# Orchestration / CLI
# --------------------------------------------------------------------------- #
def annotate_directory(args: argparse.Namespace) -> Path:
    import torch

    image_dir, out_file = Path(args.image_dir), Path(args.ann_out)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    annotator = ZeroShotAnnotator(args.categories, args.dino_model,
                                  args.sam_model if args.with_masks else None, device,
                                  args.box_threshold, args.text_threshold, args.nms_iou, args.max_dets)
    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    per_image: List[Tuple[Dict[str, Any], List[Detection]]] = []
    for i, path in enumerate(paths, start=1):
        bgr = cv2.imread(str(path))
        if bgr is None:
            LOGGER.warning("unreadable image skipped: %s", path.name)
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        detections = annotator.detect(rgb)
        per_image.append(({"file_name": path.name, "width": rgb.shape[1], "height": rgb.shape[0]},
                          detections))
        LOGGER.info("[%03d/%d] %s -> %d detections", i, len(paths), path.name, len(detections))

    coco = build_coco(per_image, args.categories, f"Auto-labelled by {args.dino_model}"
                      + (f" + {args.sam_model}" if args.with_masks else ""))
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(coco))
    if not validate_file(out_file, image_dir):
        raise SystemExit("COCO validation failed - fix before Phase 2.")
    return out_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["scrape", "annotate", "validate", "all"])
    parser.add_argument("--image-dir", default="data/images")
    parser.add_argument("--ann-out", default="data/annotations/instances.json")
    parser.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES)
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES,
                        help="text prompts for Grounding DINO (also the COCO categories)")
    parser.add_argument("--target", type=int, default=160, help="images to scrape (>=150 required)")
    parser.add_argument("--min-side", type=int, default=600)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--headed", action="store_true", help="show the browser window")
    parser.add_argument("--dino-model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--sam-model", default="facebook/sam-vit-base")
    parser.add_argument("--with-masks", action="store_true", help="add SAM segmentation masks")
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--max-dets", type=int, default=60)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    image_dir = Path(args.image_dir)
    if args.command in ("scrape", "all"):
        scrape_images(args.queries, image_dir, args.target, args.min_side, args.width,
                      not args.headed, args.delay)
    if args.command in ("annotate", "all"):
        annotate_directory(args)
    if args.command == "validate":
        return 0 if validate_file(Path(args.ann_out), image_dir) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
