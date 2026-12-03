# Automated Annotation and Review Checklist

- High priority: 103 images
- Medium priority: 44 images
- Standard review: 13 images
- License pages still needing manual review: 0

## Review instruction

Open `data/annotation_previews/`. For every preview:
1. Confirm the image is a real circuit board or electronic component photograph.
2. Confirm every box encloses the named component correctly.
3. Remove false-positive boxes.
4. Correct wrong categories or add missing obvious components.
5. Mark the image reviewed in `data/review/annotation_review.csv`.

## High-priority examples
- [img_0001.jpg](../annotation_previews/img_0001.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0002.jpg](../annotation_previews/img_0002.jpg): 1 low-confidence box(es) below 0.35; 1 box(es) cover more than 70% of the image
- [img_0003.jpg](../annotation_previews/img_0003.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0004.jpg](../annotation_previews/img_0004.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0005.jpg](../annotation_previews/img_0005.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0006.jpg](../annotation_previews/img_0006.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0007.jpg](../annotation_previews/img_0007.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0009.jpg](../annotation_previews/img_0009.jpg): 1 low-confidence box(es) below 0.35; 2 box(es) cover more than 70% of the image
- [img_0011.jpg](../annotation_previews/img_0011.jpg): 2 low-confidence box(es) below 0.35; 2 box(es) cover more than 70% of the image
- [img_0012.jpg](../annotation_previews/img_0012.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0013.jpg](../annotation_previews/img_0013.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0014.jpg](../annotation_previews/img_0014.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0015.jpg](../annotation_previews/img_0015.jpg): 2 box(es) cover more than 70% of the image
- [img_0016.jpg](../annotation_previews/img_0016.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0017.jpg](../annotation_previews/img_0017.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0018.jpg](../annotation_previews/img_0018.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0021.jpg](../annotation_previews/img_0021.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0022.jpg](../annotation_previews/img_0022.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0026.jpg](../annotation_previews/img_0026.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0028.jpg](../annotation_previews/img_0028.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0029.jpg](../annotation_previews/img_0029.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0030.jpg](../annotation_previews/img_0030.jpg): 2 low-confidence box(es) below 0.35; 1 box(es) cover more than 70% of the image
- [img_0032.jpg](../annotation_previews/img_0032.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0034.jpg](../annotation_previews/img_0034.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0035.jpg](../annotation_previews/img_0035.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0036.jpg](../annotation_previews/img_0036.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0037.jpg](../annotation_previews/img_0037.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0038.jpg](../annotation_previews/img_0038.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0039.jpg](../annotation_previews/img_0039.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0040.jpg](../annotation_previews/img_0040.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0041.jpg](../annotation_previews/img_0041.jpg): 1 box(es) cover more than 70% of the image
- [img_0042.jpg](../annotation_previews/img_0042.jpg): 1 low-confidence box(es) below 0.35; 1 box(es) cover more than 70% of the image
- [img_0043.jpg](../annotation_previews/img_0043.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0045.jpg](../annotation_previews/img_0045.jpg): 3 low-confidence box(es) below 0.35; 1 box(es) cover more than 70% of the image
- [img_0047.jpg](../annotation_previews/img_0047.jpg): 1 box(es) cover more than 70% of the image
- [img_0048.jpg](../annotation_previews/img_0048.jpg): 1 box(es) cover more than 70% of the image
- [img_0049.jpg](../annotation_previews/img_0049.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0050.jpg](../annotation_previews/img_0050.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0051.jpg](../annotation_previews/img_0051.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0052.jpg](../annotation_previews/img_0052.jpg): 3 low-confidence box(es) below 0.35; 2 box(es) cover more than 70% of the image
- [img_0053.jpg](../annotation_previews/img_0053.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0055.jpg](../annotation_previews/img_0055.jpg): 1 low-confidence box(es) below 0.35; 1 box(es) cover more than 70% of the image
- [img_0057.jpg](../annotation_previews/img_0057.jpg): 2 low-confidence box(es) below 0.35; 2 box(es) cover more than 70% of the image
- [img_0058.jpg](../annotation_previews/img_0058.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0062.jpg](../annotation_previews/img_0062.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0063.jpg](../annotation_previews/img_0063.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0067.jpg](../annotation_previews/img_0067.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0068.jpg](../annotation_previews/img_0068.jpg): No automatic annotations; verify that the image actually contains a PCB/component
- [img_0070.jpg](../annotation_previews/img_0070.jpg): 1 box(es) cover more than 70% of the image
- [img_0071.jpg](../annotation_previews/img_0071.jpg): No automatic annotations; verify that the image actually contains a PCB/component

## License review

Open `data/review/unverified_license_pages.csv` and verify every Commons page.
Record author, exact license, attribution text, and reuse permission.