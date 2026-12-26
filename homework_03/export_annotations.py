import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image

from dataset import list_samples


def export_split(dataset, split, output):
    samples = list_samples(dataset, split)
    voc = output / split / "voc"
    voc.mkdir(parents=True, exist_ok=True)
    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "crater"}]}

    for image_id, (path, boxes) in enumerate(samples, 1):
        with Image.open(path) as image:
            width, height = image.size
            channels = len(image.getbands())
        coco["images"].append({"id": image_id, "file_name": path.name, "width": width, "height": height})

        annotation = ET.Element("annotation")
        ET.SubElement(annotation, "folder").text = split
        ET.SubElement(annotation, "filename").text = path.name
        size = ET.SubElement(annotation, "size")
        for key, value in (("width", width), ("height", height), ("depth", channels)):
            ET.SubElement(size, key).text = str(value)
        ET.SubElement(annotation, "segmented").text = "0"

        for center_x, center_y, box_width, box_height in boxes.tolist():
            left = max(0, (center_x - box_width / 2) * width)
            right = min(width, (center_x + box_width / 2) * width)
            top = max(0, (center_y - box_height / 2) * height)
            bottom = min(height, (center_y + box_height / 2) * height)
            box_w, box_h = right - left, bottom - top
            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [left, top, box_w, box_h],
                "area": box_w * box_h,
                "iscrowd": 0,
            })

            obj = ET.SubElement(annotation, "object")
            for key, value in (("name", "crater"), ("pose", "Unspecified"), ("truncated", "0"), ("difficult", "0")):
                ET.SubElement(obj, key).text = value
            bounds = ET.SubElement(obj, "bndbox")
            # VOC corners are one-based and inclusive.
            corners = (
                ("xmin", math.floor(left) + 1), ("ymin", math.floor(top) + 1),
                ("xmax", math.ceil(right)), ("ymax", math.ceil(bottom)),
            )
            for key, value in corners:
                ET.SubElement(bounds, key).text = str(value)

        ET.indent(annotation)
        ET.ElementTree(annotation).write(voc / f"{path.stem}.xml", encoding="utf-8", xml_declaration=True)

    (output / split / "coco.json").write_text(json.dumps(coco, indent=2) + "\n")
    return len(coco["images"]), len(coco["annotations"])


def main():
    parser = argparse.ArgumentParser(description="Export crater annotations to COCO JSON and Pascal VOC XML")
    parser.add_argument("--data", type=Path, default=Path("data/craters"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/hw03/annotations"))
    args = parser.parse_args()
    for split in ("train", "valid", "test"):
        images, boxes = export_split(args.data, split, args.output)
        print(f"{split}: {images} images, {boxes} boxes")


if __name__ == "__main__":
    main()
