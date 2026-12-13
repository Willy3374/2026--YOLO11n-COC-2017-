"""Prepare COCO 2017 and score YOLO11n detections."""

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets" / "coco"
DOWNLOADS = ROOT / "datasets" / "downloads"
ANNOTATIONS = DATASET / "annotations" / "instances_val2017.json"
WEIGHTS = ROOT / "weights" / "yolo11n.pt"
WEIGHTS_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
IMAGE_COUNTS = {"train2017": 118_287, "val2017": 5_000}
REFERENCE_AP = 39.5
AP_TOLERANCE = 0.3
METRIC_NAMES = ("AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L")


def verify_weights():
    with WEIGHTS.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"Unexpected SHA-256 for {WEIGHTS}: {digest}")
    return digest


def coco_images(metadata, split):
    count = IMAGE_COUNTS[split]
    images = {image["id"]: image for image in metadata["images"]}
    if len(images) != count or len(metadata["images"]) != count:
        raise ValueError(f"Expected {count:,} unique {split} image IDs")
    for image_id, image in images.items():
        if image["file_name"] != f"{image_id:012d}.jpg":
            raise ValueError(f"Unexpected {split} filename for image ID {image_id}")
    return images


def extract_images(split):
    manifest = DATASET / f"{split}.txt"
    filenames = [Path(line).name for line in manifest.read_text(encoding="utf-8").splitlines()]
    count = IMAGE_COUNTS[split]
    if len(filenames) != count or len(set(filenames)) != count:
        raise ValueError(f"Expected {count:,} unique file names in {manifest}")
    images_directory = DATASET / "images" / split
    images_directory.mkdir(parents=True, exist_ok=True)
    expected_members = {f"{split}/{filename}" for filename in filenames}
    with ZipFile(DOWNLOADS / f"{split}.zip") as archive:
        jpeg_members = {name for name in archive.namelist() if name.lower().endswith(".jpg")}
        if jpeg_members != expected_members:
            raise ValueError(f"Image IDs in the {split} archive do not match the manifest")
        for index, filename in enumerate(filenames, start=1):
            member = archive.getinfo(f"{split}/{filename}")
            destination = images_directory / filename
            if not destination.is_file() or destination.stat().st_size != member.file_size:
                with archive.open(member) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)
            if index % 20_000 == 0 or index == count:
                print(f"{split}: {index:,}/{count:,} images on disk", flush=True)


def prepare(split="val2017", labels_only=False):
    import ultralytics
    import yaml
    from ultralytics.data.converter import coco80_to_coco91_class

    if split == "val2017":
        print(f"Verified checkpoint SHA-256: {verify_weights()}", flush=True)
    annotation_file = DATASET / "annotations" / f"instances_{split}.json"
    annotation_file.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(DOWNLOADS / "annotations_trainval2017.zip") as archive:
        annotation_bytes = archive.read(f"annotations/{annotation_file.name}")
    metadata = json.loads(annotation_bytes)
    images = coco_images(metadata, split)
    category_indexes = {
        category_id: index for index, category_id in enumerate(coco80_to_coco91_class())
    }
    if category_indexes.keys() != {category["id"] for category in metadata["categories"]}:
        raise ValueError("COCO annotation categories differ from the Ultralytics mapping")

    filenames = sorted(image["file_name"] for image in images.values())
    labels = defaultdict(list)
    for box in metadata["annotations"]:
        image_id = box["image_id"]
        image = images[image_id]
        if box["iscrowd"]:
            continue
        left, top, width, height = box["bbox"]
        if width <= 0 or height <= 0:
            continue
        image_width, image_height = image["width"], image["height"]
        yolo_box = (
            (left + width / 2) / image_width,
            (top + height / 2) / image_height,
            width / image_width,
            height / image_height,
        )
        label = " ".join(f"{value:.9g}" for value in yolo_box)
        labels[image_id].append(f"{category_indexes[box['category_id']]} {label}\n")

    labels_directory = DATASET / "labels" / split
    labels_directory.mkdir(parents=True, exist_ok=True)
    for index, (image_id, image) in enumerate(images.items(), start=1):
        label_file = labels_directory / Path(image["file_name"]).with_suffix(".txt").name
        label_file.write_text("".join(labels[image_id]), encoding="utf-8")
        if index % 20_000 == 0:
            print(f"{split}: {index:,}/{len(images):,} label files", flush=True)

    annotation_file.write_bytes(annotation_bytes)
    (DATASET / f"{split}.txt").write_text(
        "".join(f"./images/{split}/{filename}\n" for filename in filenames), encoding="utf-8"
    )
    stock_config = Path(ultralytics.__file__).parent / "cfg" / "datasets" / "coco.yaml"
    names = yaml.safe_load(stock_config.read_text(encoding="utf-8"))["names"]
    data_config = {
        "path": DATASET.as_posix(),
        "train": "train2017.txt" if split == "train2017" else "images/train2017",
        "val": "val2017.txt",
        "names": names,
    }
    config_name = "coco_train2017.yaml" if split == "train2017" else "coco_val2017.yaml"
    (DATASET / config_name).write_text(
        yaml.safe_dump(data_config, sort_keys=False), encoding="utf-8"
    )
    print(f"{split}: prepared {len(images):,} label files and {len(category_indexes)} categories", flush=True)
    if not labels_only:
        extract_images(split)


def score(run_directory, checkpoint=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if checkpoint is None:
        digest = verify_weights()
    else:
        with checkpoint.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
    ground_truth = COCO(str(ANNOTATIONS))
    images = coco_images(ground_truth.dataset, "val2017")
    predictions_file = run_directory / "predictions.json"
    predictions = json.loads(predictions_file.read_text(encoding="utf-8"))
    predicted_ids = {prediction["image_id"] for prediction in predictions}
    predicted_categories = {prediction["category_id"] for prediction in predictions}
    if not predicted_ids or predicted_ids - images.keys():
        raise ValueError("Prediction image IDs are empty or outside val2017")
    if predicted_categories - set(ground_truth.getCatIds()):
        raise ValueError("Predictions contain category IDs outside COCO's official mapping")

    detections = ground_truth.loadRes(predictions)
    evaluator = COCOeval(ground_truth, detections, "bbox")
    evaluator.params.imgIds = sorted(images)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    metrics = {
        name: round(float(value) * 100, 6)
        for name, value in zip(METRIC_NAMES, evaluator.stats[: len(METRIC_NAMES)], strict=True)
    }
    difference = round(metrics["AP"] - REFERENCE_AP, 6)
    result = {
        "model": "YOLO11n",
        "split": "COCO 2017 val",
        "image_count": len(images),
        "images_with_detections": len(predicted_ids),
        "weights_sha256": digest,
        "metrics_percent": metrics,
        "official_AP_percent": REFERENCE_AP,
        "AP_difference_percentage_points": difference,
    }
    if checkpoint is None:
        result["AP_tolerance_percentage_points"] = AP_TOLERANCE
        result["within_tolerance"] = abs(difference) <= AP_TOLERANCE
    else:
        result["checkpoint"] = str(checkpoint)
    output = json.dumps(result, indent=2) + "\n"
    (run_directory / "metrics.json").write_text(output, encoding="utf-8")
    print(output, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-weights", help="Check the official checkpoint's SHA-256")
    preparation = commands.add_parser("prepare", help="Prepare a split from the official ZIPs")
    preparation.add_argument("--split", choices=IMAGE_COUNTS, default="val2017")
    preparation.add_argument("--labels-only", action="store_true")
    extraction = commands.add_parser("extract-images", help="Extract images matching a prepared manifest")
    extraction.add_argument("split", choices=IMAGE_COUNTS)
    scoring = commands.add_parser("score", help="Score a run's predictions.json with COCOeval")
    scoring.add_argument("run_directory", type=Path)
    scoring.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.command == "verify-weights":
        print(f"{verify_weights()}  {WEIGHTS}")
    elif args.command == "prepare":
        prepare(args.split, args.labels_only)
    elif args.command == "extract-images":
        extract_images(args.split)
    else:
        score(args.run_directory, args.checkpoint)


if __name__ == "__main__":
    main()
