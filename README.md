# Augle AI Intern Assignment

**Track:** AI / ML Engineering  
**Project:** Automated Curation, Vision Training & LLM Data Auditing

This repository implements the three phases specified in the Augle AI Intern Assignment:

1. Automated image collection and zero-shot annotation (Playwright, Grounding DINO, optional SAM, COCO JSON).
2. Custom PyTorch object detector training (custom Dataset/DataLoader, OpenCV geometry, CNN, manual training loop, scheduler, early stopping, TensorBoard/W&B).
3. RAG-based dataset auditor (COCO + training-log ingestion, embeddings, FAISS retrieval, Python tools, Anthropic tool calling or offline heuristic mode).

> **Important status note:** The source archive supplied for review contained the four Python modules only. This README and `requirements.txt` complete the two missing documentation/dependency deliverables. Actual image data, generated COCO annotations, trained weights, metric logs, API credentials, and a full end-to-end run were not included in that archive. Therefore, do not claim that model training or live LLM calls have succeeded until you run the commands below with your own data and save the resulting evidence.

## 1. Repository layout

```text
Augle_AI_Intern_Assignment/
├── collect_and_annotate.py
├── dataset.py
├── train.py
├── llm_auditor.py
├── requirements.txt
├── README.md
├── data/
│   ├── images/                  # downloaded source images
│   │   └── sources.json         # source/provenance records
│   └── annotations/
│       └── instances.json       # COCO annotations
└── outputs/
    ├── best.pt                 # best validation-loss checkpoint
    ├── metrics_log.jsonl        # one JSON object per epoch
    ├── training_summary.json
    ├── tensorboard/             # scalar and image event files
    ├── auditor_index/           # FAISS index + chunks
    └── auditor_demo_log.txt     # saved three-query demo transcript
```

Directories and generated files are created by the scripts when the corresponding phase runs. They are not included in the source-only ZIP.

## 2. Environment setup

Recommended: 64-bit Python 3.11 or 3.12 in a clean virtual environment. The exact pins are listed in `requirements.txt`.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
playwright install chromium
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
playwright install chromium
```

For CUDA training/inference, install a PyTorch + torchvision wheel pair matching the installed CUDA runtime from the official PyTorch installation selector. Keep the pair compatible and update the two pins in `requirements.txt` to match the environment you actually test. Do not mix CPU and CUDA wheels.

Some platforms may not provide a prebuilt wheel for every pinned package/Python combination. If installation fails, use Python 3.11 and consult the package's official installation instructions; update the pins only after testing the complete environment.

## 3. Phase 1 - collection, annotation and COCO validation

### 3.1 Collect at least 150 images

```bash
python collect_and_annotate.py scrape \
  --image-dir data/images \
  --target 160 \
  --min-side 600 \
  --width 1600
```

The default target subject is printed circuit boards / electronic circuit boards. The scraper searches Wikimedia Commons, downloads raster images, checks readability and minimum side length, and de-duplicates downloaded bytes. It writes `data/images/sources.json`.

The assignment requires **at least 150 valid, unique, high-resolution images**. The `all` command now stops if fewer than 150 files were collected. The `scrape` command reports the count; inspect the output and rerun with additional search queries if it is below 150.

Example with additional queries:

```bash
python collect_and_annotate.py scrape --target 160 --min-side 600 \
  --queries "printed circuit board" "PCB components macro" "motherboard electronics" \
            "electronic circuit board close up" "industrial circuit board"
```

**Before public or commercial reuse:** verify each source file's actual author, license, and attribution requirements on its Commons file page. `sources.json` currently records the source page and a reminder to inspect its license; it does not yet normalize the actual author/license fields into structured metadata. Replace the example contact address in the `USER_AGENT` constant with a real project contact before repeated scraping, and respect Wikimedia rate limits and terms.

### 3.2 Generate annotations

```bash
python collect_and_annotate.py annotate \
  --image-dir data/images \
  --ann-out data/annotations/instances.json \
  --categories "integrated circuit" capacitor resistor connector \
  --dino-model IDEA-Research/grounding-dino-tiny
```

Optional SAM masks:

```bash
python collect_and_annotate.py annotate --image-dir data/images \
  --ann-out data/annotations/instances.json --with-masks
```

Grounding DINO and SAM weights are downloaded by Hugging Face Transformers on first use. Check model-card licenses, terms, and hardware requirements. GPU is strongly recommended for practical annotation speed; CPU mode may be slow.

### 3.3 Validate the COCO file

```bash
python collect_and_annotate.py validate \
  --image-dir data/images \
  --ann-out data/annotations/instances.json
```

Validation checks top-level COCO structures, IDs, image/category references, bounding-box dimensions and bounds, finite numeric values, area, crowd flags, polygon shape, and referenced image-file existence. If `pycocotools` is installed, its COCO loader is also used as an additional check.

### 3.4 Inspect annotation quality

Automatic labels are pseudo-labels, not ground truth. Before training:

- Open random annotation overlays and inspect at least 30-50 images.
- Check false positives, missed objects, duplicate boxes and wrong categories.
- Check that each class is actually present and that the class names match the selected prompts.
- Check image count, dimensions, class distribution, empty images, and bounding-box area distribution.
- Correct poor labels manually or adjust prompts/thresholds and regenerate.

A structurally valid COCO file can still contain semantically incorrect annotations.

## 4. Phase 2 - preprocessing and custom CNN training

### 4.1 Geometry self-test

```bash
python dataset.py --self-test
```

This exercises identity transforms, letterboxing, random affine geometry and rasterized polygon/bounding-box agreement. It does not replace checking the actual dataset.

### 4.2 Create an augmentation preview

```bash
python dataset.py --ann data/annotations/instances.json \
  --images data/images --preview outputs/augmentation_preview.png
```

### 4.3 Train

```bash
python train.py \
  --ann data/annotations/instances.json \
  --images data/images \
  --out-dir outputs \
  --epochs 60 \
  --batch-size 16 \
  --img-size 320 \
  --tracker tensorboard
```

For a quick pipeline smoke test only (not a meaningful model evaluation):

```bash
python train.py --epochs 2 --batch-size 2 --num-workers 0 \
  --max-samples 8 --tracker none --out-dir outputs_smoke
```

The detector is a custom anchor-free CenterNet-style CNN. It uses convolution/BatchNorm/SiLU blocks, residual blocks, a top-down FPN-like feature fusion path, and heat-map / box-size / centre-offset heads. It does not load a pre-trained ResNet backbone.

Training includes a manual forward/loss/backpropagation/optimizer loop, focal-style heat-map loss, masked L1 box-size and offset losses, gradient clipping, warm-up plus cosine learning-rate scheduling, early stopping on validation loss, and TensorBoard or W&B logging. The best validation-loss checkpoint is saved to `outputs/best.pt` and reloaded for a final validation pass.

**Metric interpretation:** `mAP50` in this implementation is a custom IoU=0.50 metric over the model's decoded predictions. It is not the official COCO mAP averaged over IoU thresholds 0.50:0.95. For formal benchmark reporting, add `pycocotools` COCO evaluation and report its AP metrics separately. Do not compare the custom metric directly with published COCO mAP.

### 4.4 View TensorBoard

```bash
tensorboard --logdir outputs/tensorboard
```

Open the local URL printed by TensorBoard. Confirm that loss/metric curves and augmented/prediction sample images appear.

## 5. Phase 3 - RAG data auditor

The auditor ingests the COCO annotations and, when available, `outputs/metrics_log.jsonl`. It creates structured text chunks, embeds them, indexes them in FAISS, retrieves relevant chunks, and exposes deterministic Python tools for exact statistics.

### 5.1 Offline demo (no LLM API key)

```bash
python llm_auditor.py \
  --ann data/annotations/instances.json \
  --metrics outputs/metrics_log.jsonl \
  --embedder hash \
  --backend heuristic \
  --demo
```

The heuristic backend is an offline fallback for testing tool routing. It is **not an LLM** and must not be presented as proof of live LLM tool calling.

### 5.2 LLM + semantic embeddings

Set the API key securely as an environment variable; never commit it to Git.

PowerShell:

```powershell
$env:ANTHROPIC_API_KEY = "your_api_key"
```

macOS/Linux:

```bash
export ANTHROPIC_API_KEY="your_api_key"
```

Then run:

```bash
python llm_auditor.py \
  --ann data/annotations/instances.json \
  --metrics outputs/metrics_log.jsonl \
  --embedder st \
  --backend anthropic \
  --demo
```

The first semantic-embedding run downloads `sentence-transformers/all-MiniLM-L6-v2`. The Anthropic backend requires a valid API key, network access, and access to the selected model. Confirm the model name against the provider's current model availability before execution.

The scripted demo includes three separate audit scenarios:

1. Class imbalance and under-represented classes (`class_balance`).
2. Suspiciously small boxes (`find_small_boxes` and `bbox_area_stats`).
3. Training convergence / overfitting (`training_metrics_summary`).

The output transcript is written to `outputs/auditor_demo_log.txt` when `--demo` is used. Save screenshots showing the question, retrieved chunks, tool name/arguments, tool result, and final answer for the submission evidence.

### 5.3 Ask one question

```bash
python llm_auditor.py --query "Is my dataset class-imbalanced?" \
  --embedder st --backend anthropic
```

## 6. End-to-end run order

Run each step and verify its output before moving to the next phase:

```bash
# Phase 1
python collect_and_annotate.py scrape --target 160
python collect_and_annotate.py annotate
python collect_and_annotate.py validate

# Phase 2
python dataset.py --self-test
python dataset.py --ann data/annotations/instances.json --images data/images \
  --preview outputs/augmentation_preview.png
python train.py --tracker tensorboard

# Phase 3: first offline smoke/demo, then live LLM demo if credentials are configured
python llm_auditor.py --embedder hash --backend heuristic --demo
python llm_auditor.py --embedder st --backend anthropic --demo
```

The default arguments are designed for the folder layout above. If you change a path, pass the same path consistently to every phase.

## 7. Expected outputs and acceptance checklist

### Phase 1

- [ ] At least 150 readable, unique images, each meeting the required minimum side length.
- [ ] Source/provenance record for every downloaded image; actual author/license attribution verified.
- [ ] Grounding DINO annotations generated; optional SAM masks generated if enabled.
- [ ] COCO JSON passes the script validator and, where installed, `pycocotools` loading.
- [ ] Visual spot-check confirms boxes/masks and categories are meaningful.
- [ ] OpenCV augmentation preview confirms image and box alignment.

### Phase 2

- [ ] Custom Dataset/DataLoader reads the real COCO file.
- [ ] Train and validation sets are non-empty and deterministic for the same seed.
- [ ] Custom CNN is initialized from scratch; no off-the-shelf backbone is loaded.
- [ ] Loss decreases or its behavior is explained; no NaN/Inf loss.
- [ ] Scheduler and early stopping operate; best checkpoint exists and reloads.
- [ ] TensorBoard/W&B contains scalar curves and sample images.
- [ ] Final validation metrics and model checkpoint are saved.
- [ ] State clearly that custom mAP50 is not official COCO mAP.

### Phase 3

- [ ] COCO chunks and training metric chunks are ingested.
- [ ] Embeddings and FAISS retrieval execute successfully.
- [ ] Answers cite retrieved chunk IDs and use tool results for computed statistics.
- [ ] At least two distinct tool-call scenarios are demonstrated; this project scripts three.
- [ ] Demo log/screenshots show retrieval, calls, arguments, results, and answer.
- [ ] Live Anthropic tool calling is demonstrated if claiming LLM-based agentic execution; otherwise label the heuristic run as offline fallback.

### Submission / reproducibility

- [ ] `requirements.txt` has exact versions for the environment actually tested.
- [ ] README setup commands work on a clean environment.
- [ ] No API keys, personal credentials, or private tokens are committed.
- [ ] Private GitHub repository is created and reviewer access is granted as requested by the assignment.
- [ ] At least one real end-to-end run with logged outputs is included.

## 8. Known limitations to disclose

1. Scraper source metadata currently includes a source page and a license reminder, but does not automatically capture normalized author/license identifiers. Verify and record those before redistribution.
2. Grounding DINO/SAM pseudo-label quality requires human review. Model confidence is not a guarantee of correctness.
3. The detector's reported `mAP50` is a custom metric at IoU 0.50, not the official COCO AP@[.50:.95] metric.
4. The offline heuristic auditor is a testing fallback, not an LLM. A live Anthropic run requires a valid API key and supported model access.
5. The FAISS index is generated from the current COCO/metrics content. Rebuild it after changing those inputs so that retrieved chunks do not become stale.
6. A successful syntax check or synthetic smoke test does not prove that the full assignment succeeds on the final 150+ image dataset.

## 9. Reproducibility details

- Training seed defaults to `42`.
- Training logs one JSON record per epoch in `outputs/metrics_log.jsonl`.
- The best checkpoint stores model weights, class names, epoch, input size and training configuration.
- TensorBoard logs are stored under `outputs/tensorboard/`.
- Keep a copy of the exact Python version, OS, PyTorch build, device, dependency pins, dataset source list, and command lines used for the final run.

## 10. Assignment alignment

| Assignment requirement | Implementation / evidence |
|---|---|
| Playwright scrape 150+ high-resolution images | `collect_and_annotate.py scrape`; verify final count |
| Grounding DINO / SAM zero-shot annotation | `ZeroShotAnnotator`; generated COCO JSON |
| Strict COCO JSON + validation | `build_coco`, `validate_coco`, `validate_file` |
| OpenCV resize / normalize / affine transforms | `dataset.py`, `--self-test`, augmentation preview |
| Custom PyTorch Dataset/DataLoader | `CocoIndex`, `COCODetectionDataset`, `build_dataloaders` |
| CNN from scratch | `CenterDetector`, `ResidualBlock`, custom heads |
| Manual training, custom loss, scheduler, early stopping | `train.py` training loop, `CenterNetLoss`, `warmup_cosine`, `EarlyStopping` |
| W&B or TensorBoard metrics and sample images | `Tracker` |
| RAG over COCO + training metrics | `build_chunks`, embedder, `VectorStore`, `DataAuditor` |
| Python tool calling and at least two scenarios | `TOOL_SPECS`, tool runner, three `DEMO_QUESTIONS` |
| Strict dependency versions + professional docs | `requirements.txt`, this README |

---

**Final reminder:** Only mark a checklist item complete after its command has run successfully on the final dataset and its output has been saved. The code is a strong implementation base, but correctness of the actual dataset, model quality, and live RAG behavior must be established by the final run evidence.
