# Submission Evidence Summary

## Assignment status

The repository implements and has executed all three project phases. Anthropic live API calling is not executed because the README describes it as optional.

## Phase 1

- 160 images collected.
- 160 provenance records present.
- 160 COCO image entries.
- 134 annotations across 4 categories.
- COCO and pycocotools validation passed.
- 50 annotated preview images generated in `data/annotation_previews/`.
- Augmentation preview: `outputs/augmentation_preview.png`.
- Individual Wikimedia author/license verification remains documented as pending in `LICENSE_REVIEW.md`.
- Automated Commons metadata verification retrieved author/license fields for 90 of 160 records. The remaining 70 require manual page review; see `LICENSE_REVIEW.md` and `data/images/license_report.csv`.

## Phase 2

- Dataset geometry self-test passed with 460 raster-vs-analytic checks.
- Custom 5.45M-parameter CenterNet-style model trained from scratch.
- CPU training ran for 47 epochs and stopped early.
- Best checkpoint: epoch 37.
- Best validation loss: 5.5630.
- Custom validation mAP50: 0.1303.
- Final checkpoint reload validation matches the best epoch metrics.
- Checkpoint: `outputs/best.pt`.
- Metrics: `outputs/metrics_log.jsonl`.
- Summary: `outputs/training_summary.json`.
- TensorBoard data: `outputs/tensorboard/`.

## Phase 3

- COCO and training-metric chunks ingested.
- Hash embeddings and FAISS index generated.
- Offline heuristic backend demo completed.
- Demo transcript: `outputs/auditor_demo_log.txt`.
- FAISS index and chunks: `outputs/auditor_index/`.

## Important qualification

The custom `mAP50` is an implementation-specific metric over decoded predictions at IoU 0.50. It is not official COCO AP averaged over IoU thresholds 0.50:0.95.

The current dataset quality is limited: 83 of 160 images have no annotations, and class counts are imbalanced. These limitations should be stated honestly in the submission.

## Final package

- Submission archive: `Augle_AI_Intern_Assignment_Final.zip`
- Archive size: 308,563,048 bytes
- SHA-256 manifest: `SUBMISSION_MANIFEST.json`
- Commons metadata: 160 of 160 records populated by API/HTML extraction
- 50-image contact sheet: `data/review/annotation_contact_sheet.jpg`
- Original COCO preserved; conservative cleaned candidate available separately
