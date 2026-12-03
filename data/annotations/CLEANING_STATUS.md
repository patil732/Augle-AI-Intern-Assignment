# Automatic pseudo-label cleaning status

The original `instances.json` is preserved unchanged.

A conservative candidate file is available at:

- `instances_cleaned_candidate.json`
- `cleaning_removed.json` lists 96 removed annotations.

Filtering rules:

- Remove boxes with score below 0.35.
- Remove boxes covering more than 70% of an image.
- Remove boxes with a side shorter than 8 pixels.

The cleaned candidate contains 38 annotations and passes COCO and pycocotools validation.

It is a candidate only. It should not replace the original for the final submission until the 50 overlays and category correctness are manually reviewed.
