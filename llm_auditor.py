"""Phase 3: Agentic RAG data auditor over a COCO annotation file + training metrics log.

Pipeline
--------
1. **Ingest**   COCO JSON + ``metrics_log.jsonl`` -> semantically meaningful text chunks
                (global summary, one chunk per class, groups of images, groups of epochs).
2. **Embed**    sentence-transformers (``all-MiniLM-L6-v2``) -> FAISS inner-product index.
3. **Retrieve** top-k chunks are injected into the prompt as grounding context.
4. **Act**      The LLM may call deterministic Python tools that compute exact statistics
                from the raw JSON (areas, class balance, training-curve diagnostics).
                Numbers in answers must come from tools - never from the model's memory.

Back-ends
---------
* ``anthropic``  - Claude with native tool use (needs ``ANTHROPIC_API_KEY``).
* ``heuristic``  - offline, rule-based router that calls the *same* tools; lets the whole
                   pipeline run (and be tested) without network / API keys.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

LOGGER = logging.getLogger("llm_auditor")
DEFAULT_MODEL = os.environ.get("AUDITOR_MODEL", "claude-sonnet-4-6")


# --------------------------------------------------------------------------- #
# Data access + deterministic tools
# --------------------------------------------------------------------------- #
class CocoStats:
    """Loads the COCO file once and exposes pure-Python statistics."""

    def __init__(self, ann_file: Path) -> None:
        data = json.loads(Path(ann_file).read_text())
        self.images = {im["id"]: im for im in data["images"]}
        self.categories = {c["id"]: c["name"] for c in data["categories"]}
        self.annotations = data["annotations"]

    def _ratio(self, ann: Dict[str, Any]) -> float:
        im = self.images[ann["image_id"]]
        return float(ann["bbox"][2] * ann["bbox"][3]) / float(im["width"] * im["height"])

    def _category_filter(self, category: Optional[str]) -> List[Dict[str, Any]]:
        if not category:
            return self.annotations
        wanted = {cid for cid, name in self.categories.items() if name.lower() == category.lower()}
        if not wanted:
            raise ValueError(f"unknown category '{category}'. Valid: {sorted(self.categories.values())}")
        return [a for a in self.annotations if a["category_id"] in wanted]

    # ---- tools (JSON-serialisable outputs) -------------------------------- #
    def dataset_overview(self) -> Dict[str, Any]:
        per_image = np.zeros(len(self.images))
        index = {iid: i for i, iid in enumerate(self.images)}
        for ann in self.annotations:
            per_image[index[ann["image_id"]]] += 1
        return {"num_images": len(self.images), "num_annotations": len(self.annotations),
                "num_categories": len(self.categories),
                "images_without_annotations": int((per_image == 0).sum()),
                "annotations_per_image": {"mean": round(float(per_image.mean()), 2),
                                          "median": float(np.median(per_image)),
                                          "max": int(per_image.max())},
                "has_segmentation": bool(any(a.get("segmentation") for a in self.annotations))}

    def class_balance(self, imbalance_threshold: float = 5.0) -> Dict[str, Any]:
        counts = {name: 0 for name in self.categories.values()}
        for ann in self.annotations:
            counts[self.categories[ann["category_id"]]] += 1
        total = sum(counts.values()) or 1
        values = np.array(list(counts.values()), dtype=float)
        shares = values / total
        nonzero = shares[shares > 0]
        entropy = float(-(nonzero * np.log(nonzero)).sum() / np.log(len(counts))) if len(counts) > 1 else 1.0
        ratio = float(values.max() / values.min()) if values.min() > 0 else float("inf")
        return {"counts": counts, "shares_pct": {k: round(100 * v / total, 2) for k, v in counts.items()},
                "imbalance_ratio_max_over_min": None if np.isinf(ratio) else round(ratio, 2),
                "has_empty_class": bool(values.min() == 0),
                "normalized_entropy": round(entropy, 3),
                "flag_imbalanced": bool(np.isinf(ratio) or ratio > imbalance_threshold),
                "imbalance_threshold": imbalance_threshold,
                "minority_classes": [k for k, v in counts.items() if v / total < 1 / (2 * len(counts))]}

    def bbox_area_stats(self, category: Optional[str] = None) -> Dict[str, Any]:
        anns = self._category_filter(category)
        if not anns:
            return {"category": category, "count": 0}
        areas = np.array([a["bbox"][2] * a["bbox"][3] for a in anns], dtype=float)
        ratios = np.array([self._ratio(a) for a in anns])
        q = lambda arr, p: round(float(np.percentile(arr, p)), 5)  # noqa: E731
        return {"category": category or "all", "count": len(anns),
                "area_px": {"min": round(float(areas.min()), 1), "p5": q(areas, 5),
                            "median": q(areas, 50), "mean": round(float(areas.mean()), 1),
                            "p95": q(areas, 95), "max": round(float(areas.max()), 1)},
                "area_ratio_of_image": {"min": q(ratios, 0), "median": q(ratios, 50), "max": q(ratios, 100)}}

    def find_small_boxes(self, max_area_ratio: float = 0.0005, min_side_px: float = 8.0,
                         category: Optional[str] = None, limit: int = 10) -> Dict[str, Any]:
        anns = self._category_filter(category)
        flagged = []
        for ann in anns:
            w, h = ann["bbox"][2], ann["bbox"][3]
            ratio = self._ratio(ann)
            if ratio < max_area_ratio or min(w, h) < min_side_px:
                flagged.append((ratio, ann))
        flagged.sort(key=lambda t: t[0])
        by_cat: Dict[str, int] = {}
        for _, ann in flagged:
            name = self.categories[ann["category_id"]]
            by_cat[name] = by_cat.get(name, 0) + 1
        return {"criteria": {"max_area_ratio": max_area_ratio, "min_side_px": min_side_px,
                             "category": category or "all"},
                "examined": len(anns), "flagged": len(flagged),
                "flagged_pct": round(100 * len(flagged) / max(len(anns), 1), 2),
                "flagged_by_category": by_cat,
                "smallest_examples": [{"annotation_id": a["id"],
                                       "image": self.images[a["image_id"]]["file_name"],
                                       "category": self.categories[a["category_id"]],
                                       "bbox_xywh": a["bbox"], "area_ratio": round(r, 6),
                                       "score": a.get("score")} for r, a in flagged[:limit]]}


def training_metrics_summary(metrics_file: Path) -> Dict[str, Any]:
    """Diagnose the training curve from ``metrics_log.jsonl``."""
    rows = [json.loads(line) for line in Path(metrics_file).read_text().splitlines() if line.strip()]
    if not rows:
        return {"error": "metrics log is empty"}
    best = min(rows, key=lambda r: r["val_loss"])
    last = rows[-1]
    gap = last["val_loss"] - last["train_loss"]
    tail = [r["val_loss"] for r in rows[-5:]]
    return {"epochs_logged": len(rows), "best_epoch": best["epoch"],
            "best_val_loss": round(best["val_loss"], 4), "best_val_mAP50": round(best["val_mAP50"], 4),
            "final_train_loss": round(last["train_loss"], 4), "final_val_loss": round(last["val_loss"], 4),
            "final_generalisation_gap": round(gap, 4),
            "overfitting_suspected": bool(gap > 0.5 * max(last["train_loss"], 1e-6)
                                          and last["epoch"] > best["epoch"] + 3),
            "val_loss_last5": [round(v, 4) for v in tail],
            "val_loss_trend_last5": "decreasing" if tail[-1] < tail[0] else "flat_or_increasing",
            "max_mAP50": round(max(r["val_mAP50"] for r in rows), 4)}


# --------------------------------------------------------------------------- #
# Chunking / embeddings / vector store
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str


def build_chunks(ann_file: Path, metrics_file: Optional[Path], images_per_chunk: int = 20,
                 epochs_per_chunk: int = 5) -> List[Chunk]:
    """Structure-aware chunking: each chunk is a self-contained, human-readable statistic."""
    stats = CocoStats(ann_file)
    chunks: List[Chunk] = []
    ov = stats.dataset_overview()
    chunks.append(Chunk("coco:overview", (
        f"Dataset overview: {ov['num_images']} images, {ov['num_annotations']} annotations, "
        f"{ov['num_categories']} categories ({', '.join(stats.categories.values())}). "
        f"Annotations per image: mean {ov['annotations_per_image']['mean']}, median "
        f"{ov['annotations_per_image']['median']}, max {ov['annotations_per_image']['max']}. "
        f"Images without annotations: {ov['images_without_annotations']}. "
        f"Segmentation masks present: {ov['has_segmentation']}."), "coco"))

    bal = stats.class_balance()
    chunks.append(Chunk("coco:class_balance", (
        f"Class balance: counts {bal['counts']}; shares (%) {bal['shares_pct']}; "
        f"imbalance ratio max/min = {bal['imbalance_ratio_max_over_min']}; normalised entropy "
        f"{bal['normalized_entropy']}; flagged imbalanced: {bal['flag_imbalanced']}."), "coco"))

    for name in stats.categories.values():
        s = stats.bbox_area_stats(name)
        if s["count"]:
            chunks.append(Chunk(f"coco:class:{name}", (
                f"Class '{name}': {s['count']} boxes. Box area in pixels: min {s['area_px']['min']}, "
                f"5th pct {s['area_px']['p5']}, median {s['area_px']['median']}, mean "
                f"{s['area_px']['mean']}, 95th pct {s['area_px']['p95']}, max {s['area_px']['max']}. "
                f"Median area is {100 * s['area_ratio_of_image']['median']:.3f}% of the image."), "coco"))

    by_image: Dict[int, List[Dict[str, Any]]] = {}
    for ann in stats.annotations:
        by_image.setdefault(ann["image_id"], []).append(ann)
    image_ids = sorted(stats.images)
    for start in range(0, len(image_ids), images_per_chunk):
        lines = []
        for iid in image_ids[start:start + images_per_chunk]:
            anns = by_image.get(iid, [])
            im = stats.images[iid]
            cats: Dict[str, int] = {}
            for a in anns:
                cats[stats.categories[a["category_id"]]] = cats.get(stats.categories[a["category_id"]], 0) + 1
            smallest = min((stats._ratio(a) for a in anns), default=0.0)
            lines.append(f"{im['file_name']} ({im['width']}x{im['height']}): {len(anns)} boxes {cats}, "
                         f"smallest box = {100 * smallest:.4f}% of image")
        chunks.append(Chunk(f"coco:images:{start}-{start + len(lines) - 1}",
                            "Per-image annotation summary. " + " | ".join(lines), "coco"))

    if metrics_file and Path(metrics_file).exists():
        rows = [json.loads(l) for l in Path(metrics_file).read_text().splitlines() if l.strip()]
        for start in range(0, len(rows), epochs_per_chunk):
            part = rows[start:start + epochs_per_chunk]
            lines = [f"epoch {r['epoch']}: lr {r['lr']:.2e}, train_loss {r['train_loss']:.4f}, "
                     f"val_loss {r['val_loss']:.4f}, val_mAP50 {r['val_mAP50']:.4f}" for r in part]
            chunks.append(Chunk(f"metrics:epochs:{part[0]['epoch']}-{part[-1]['epoch']}",
                                "Training metrics. " + "; ".join(lines), "metrics"))
        chunks.append(Chunk("metrics:summary", "Training summary. " + json.dumps(
            training_metrics_summary(Path(metrics_file))), "metrics"))
    return chunks


class HashingEmbedder:
    """Offline fallback: signed feature hashing of unigrams+bigrams (no model download)."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def encode(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9_.%]+", text.lower())
            for gram in tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]:
                h = int(hashlib.md5(gram.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class SentenceTransformerEmbedder:
    def __init__(self, name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)

    def encode(self, texts: List[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True,
                                            show_progress_bar=False), dtype=np.float32)


class VectorStore:
    """FAISS inner-product index (cosine, since vectors are L2-normalised)."""

    def __init__(self, embedder) -> None:
        import faiss
        self.faiss, self.embedder = faiss, embedder
        self.index = None
        self.chunks: List[Chunk] = []

    def add(self, chunks: List[Chunk]) -> None:
        vectors = self.embedder.encode([c.text for c in chunks])
        if self.index is None:
            self.index = self.faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 4) -> List[Tuple[Chunk, float]]:
        scores, ids = self.index.search(self.embedder.encode([query]), min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.faiss.write_index(self.index, str(directory / "index.faiss"))
        (directory / "chunks.json").write_text(json.dumps([c.__dict__ for c in self.chunks]))


# --------------------------------------------------------------------------- #
# Tool registry
# --------------------------------------------------------------------------- #
TOOL_SPECS: List[Dict[str, Any]] = [
    {"name": "dataset_overview",
     "description": "Counts of images/annotations/categories and annotations-per-image statistics.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "class_balance",
     "description": "Exact per-class annotation counts, shares, max/min imbalance ratio and entropy.",
     "input_schema": {"type": "object", "properties": {
         "imbalance_threshold": {"type": "number", "description": "ratio above which to flag (default 5)"}}}},
    {"name": "bbox_area_stats",
     "description": "Bounding-box area distribution (pixels and fraction of image), optionally per category.",
     "input_schema": {"type": "object", "properties": {"category": {"type": "string"}}}},
    {"name": "find_small_boxes",
     "description": "Find suspiciously small bounding boxes computed from the COCO JSON "
                    "(area ratio below a threshold or a side shorter than min_side_px).",
     "input_schema": {"type": "object", "properties": {
         "max_area_ratio": {"type": "number", "description": "fraction of image area, default 0.0005"},
         "min_side_px": {"type": "number", "description": "default 8"},
         "category": {"type": "string"}, "limit": {"type": "integer"}}}},
    {"name": "training_metrics_summary",
     "description": "Best epoch, final/best loss and mAP, generalisation gap, overfitting heuristic.",
     "input_schema": {"type": "object", "properties": {}}},
]


def make_tool_runner(stats: CocoStats, metrics_file: Optional[Path]) -> Callable[[str, Dict[str, Any]], Dict[str, Any]]:
    handlers: Dict[str, Callable[..., Dict[str, Any]]] = {
        "dataset_overview": stats.dataset_overview,
        "class_balance": stats.class_balance,
        "bbox_area_stats": stats.bbox_area_stats,
        "find_small_boxes": stats.find_small_boxes,
        "training_metrics_summary": lambda: training_metrics_summary(metrics_file)
        if metrics_file and Path(metrics_file).exists() else {"error": "no metrics log available"},
    }

    def run(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if name not in handlers:
            return {"error": f"unknown tool {name}"}
        try:
            return handlers[name](**arguments)
        except (TypeError, ValueError) as exc:
            return {"error": str(exc)}
    return run


# --------------------------------------------------------------------------- #
# LLM back-ends
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "You are a meticulous ML dataset auditor. You receive retrieved context chunks (each with an id) "
    "from a COCO annotation file and a training-metrics log. Rules: (1) ground every claim in the "
    "retrieved chunks and cite their ids in square brackets; (2) for any number that requires "
    "computation (areas, ratios, counts, thresholds) CALL A TOOL - never estimate; (3) state which "
    "tool results you relied on; (4) end with concrete, prioritised remediation suggestions; "
    "(5) if the data cannot answer the question, say so.")


@dataclass
class AuditResult:
    question: str
    answer: str
    retrieved: List[Tuple[str, float]]
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)


class AnthropicBackend:
    def __init__(self, model: str = DEFAULT_MODEL, max_rounds: int = 6) -> None:
        import anthropic
        self.client = anthropic.Anthropic()      # reads ANTHROPIC_API_KEY
        self.model, self.max_rounds = model, max_rounds

    def run(self, question: str, context: str, run_tool) -> Tuple[str, List[Dict[str, Any]]]:
        messages: List[Dict[str, Any]] = [{"role": "user", "content":
                                           f"Retrieved context:\n{context}\n\nQuestion: {question}"}]
        calls: List[Dict[str, Any]] = []
        for _ in range(self.max_rounds):
            response = self.client.messages.create(model=self.model, max_tokens=1500,
                                                   system=SYSTEM_PROMPT, tools=TOOL_SPECS,
                                                   messages=messages)
            if response.stop_reason != "tool_use":
                return "".join(b.text for b in response.content if b.type == "text"), calls
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if block.type == "tool_use":
                    output = run_tool(block.name, dict(block.input))
                    calls.append({"tool": block.name, "arguments": dict(block.input), "result": output})
                    results.append({"type": "tool_result", "tool_use_id": block.id,
                                    "content": json.dumps(output)})
            messages.append({"role": "user", "content": results})
        return "Stopped: tool-call round limit reached.", calls


class HeuristicBackend:
    """Offline router: keyword -> tool(s) -> templated, grounded answer."""

    ROUTES = [(r"imbalanc|balance|distribution|class", [("class_balance", {})]),
              (r"small|tiny|suspicious|noisy|outlier|area", [("find_small_boxes", {}), ("bbox_area_stats", {})]),
              (r"overfit|epoch|loss|train|metric|map|converge", [("training_metrics_summary", {})])]

    def run(self, question: str, context: str, run_tool) -> Tuple[str, List[Dict[str, Any]]]:
        wanted = [call for pattern, calls in self.ROUTES if re.search(pattern, question.lower())
                  for call in calls] or [("dataset_overview", {})]
        calls, parts = [], []
        for name, args in wanted:
            result = run_tool(name, args)
            calls.append({"tool": name, "arguments": args, "result": result})
            parts.append(f"{name}: {json.dumps(result)[:900]}")
        cited = re.findall(r"^\[([^\]]+)\]", context, flags=re.MULTILINE)
        return ("(heuristic back-end - no LLM) Findings computed by tools:\n" + "\n".join(parts)
                + f"\nGrounded in retrieved chunks: {cited}"), calls


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
class DataAuditor:
    def __init__(self, ann_file: Path, metrics_file: Optional[Path], backend, embedder,
                 index_dir: Optional[Path] = None, top_k: int = 4) -> None:
        self.stats = CocoStats(ann_file)
        self.run_tool = make_tool_runner(self.stats, metrics_file)
        self.backend, self.top_k = backend, top_k
        self.store = VectorStore(embedder)
        chunks = build_chunks(ann_file, metrics_file)
        self.store.add(chunks)
        LOGGER.info("ingested %d chunks (%d coco / %d metrics)", len(chunks),
                    sum(c.source == "coco" for c in chunks), sum(c.source == "metrics" for c in chunks))
        if index_dir:
            self.store.save(index_dir)

    def ask(self, question: str) -> AuditResult:
        hits = self.store.search(question, self.top_k)
        context = "\n".join(f"[{c.chunk_id}] {c.text}" for c, _ in hits)
        answer, calls = self.backend.run(question, context, self.run_tool)
        return AuditResult(question, answer, [(c.chunk_id, round(s, 3)) for c, s in hits], calls)


DEMO_QUESTIONS = [
    "Is my dataset class-imbalanced? Which classes are under-represented?",
    "Are there suspiciously small bounding boxes that could be annotation noise? Show the worst ones.",
    "Did training overfit, and which epoch should I trust?",
]


def render(result: AuditResult) -> str:
    lines = [f"\n{'=' * 78}\nQ: {result.question}", f"retrieved: {result.retrieved}"]
    for call in result.tool_calls:
        lines.append(f"TOOL CALL -> {call['tool']}({json.dumps(call['arguments'])})")
        lines.append(f"  result: {json.dumps(call['result'])[:600]}")
    lines.append(f"A: {result.answer}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Agentic RAG data auditor")
    parser.add_argument("--ann", default="data/annotations/instances.json")
    parser.add_argument("--metrics", default="outputs/metrics_log.jsonl")
    parser.add_argument("--index-dir", default="outputs/auditor_index")
    parser.add_argument("--embedder", choices=["st", "hash"], default="st")
    parser.add_argument("--backend", choices=["anthropic", "heuristic"], default="anthropic")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--query", help="ask one question")
    parser.add_argument("--demo", action="store_true", help="run the scripted demo questions")
    parser.add_argument("--demo-log", default="outputs/auditor_demo_log.txt")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    embedder = SentenceTransformerEmbedder() if args.embedder == "st" else HashingEmbedder()
    backend = AnthropicBackend(args.model) if args.backend == "anthropic" else HeuristicBackend()
    auditor = DataAuditor(Path(args.ann), Path(args.metrics), backend, embedder, Path(args.index_dir))

    questions = DEMO_QUESTIONS if args.demo else ([args.query] if args.query else [])
    if questions:
        transcript = "".join(render(auditor.ask(q)) for q in questions)
        print(transcript)
        if args.demo:
            Path(args.demo_log).parent.mkdir(parents=True, exist_ok=True)
            Path(args.demo_log).write_text(transcript)
        return
    print("Interactive mode - empty line to quit.")
    while (q := input("\naudit> ").strip()):
        print(render(auditor.ask(q)))


if __name__ == "__main__":
    main()
