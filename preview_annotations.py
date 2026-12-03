import json
from pathlib import Path
from PIL import Image, ImageDraw

image_dir = Path("data/images")
json_path = Path("data/annotations/instances.json")
output_dir = Path("data/annotation_previews")
output_dir.mkdir(parents=True, exist_ok=True)

with open(json_path, "r", encoding="utf-8") as f:
    coco = json.load(f)

categories = {c["id"]: c["name"] for c in coco["categories"]}
annotations = {}

for ann in coco["annotations"]:
    annotations.setdefault(ann["image_id"], []).append(ann)

images = [img for img in coco["images"] if img["id"] in annotations]
images = images[:50]

for img_info in images:
    path = image_dir / img_info["file_name"]
    if not path.exists():
        continue

    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)

    for ann in annotations[img_info["id"]]:
        x, y, w, h = ann["bbox"]
        label = categories.get(ann["category_id"], "unknown")
        draw.rectangle([x, y, x + w, y + h], outline="red", width=4)
        draw.text((x, max(0, y - 18)), label, fill="yellow")

    image.save(output_dir / img_info["file_name"])

print(f"Created {len(images)} annotated previews in: {output_dir}")
