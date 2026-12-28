"""Measure the trained polyp model on the validation and held-out internal test data.

Run from the repository root:
    python polyp/evaluate.py [--clip VIDEO]

Writes metrics.json, report.txt and the worst cases to polyp/outputs/evaluation/.
It refuses to run (and writes nothing) if the model or the data is not complete, or if
the model was not trained on the local train and validation files.
The confidence threshold comes from model_info.json and cannot be changed here:
nothing is chosen or tuned on test data.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import config
import pipeline
from data.scope_box import CLEAN_HEIGHT, CLEAN_WIDTH, FRAME_MASK, clean_frame
from errors import AnalysisError

# ---------------------------------------------------------------- data layout
# Everything that depends on how data/prepare.py lays files out is here and in load_data().
DATA_DIR = config.BASE_DIR / "data"
TEST_FOLDER = Path("processed") / "local_test"
TEST_YAML = "internal_test.yaml"
DATASET_FOLDER = Path("processed") / "dataset"  # train and validation
DATASET_YAML = "polyp.yaml"
SPLIT_FOLDER = Path("splits")  # STATUS.txt, manifest.csv, <split>.txt
STATUS_COMPLETE = "complete"
POLYP_SPLIT = "test"
NORMAL_SPLIT = "test_negatives"
VAL_SPLIT = "val"
DATASET_SPLITS = ("train", VAL_SPLIT)  # each holds polyp and normal images
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# ---------------------------------------------------------------- settings
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MATCH_IOU = 0.5
VAL_DICE_TARGET = 0.80
WORST_CASES = 5
WARMUP_RUNS = 3
TIMING_IMAGES_PER_SPLIT = 25  # the first ids of each split, so the set is always the same
CLEANING_FRAMES = 50  # clip frames used to time clean_frame
OUTSIDE_FRAME_MEAN = 3.0  # a cleaned JPEG is black outside the frame, up to compression noise
BOOTSTRAP_SAMPLES = 2000
SEED = 2026
SIZE_BINS = (  # share of the picture the polyp fills; same as training/train.ipynb
    ("small (under 5%)", 0.0, 0.05),
    ("medium (5-20%)", 0.05, 0.20),
    ("large (over 20%)", 0.20, 1.01),
)
VAL_LABEL = "optimistic: the confidence threshold was chosen on these images."
INTERNAL_LABEL = "internal test, same source as training. NOT external validation."
NO_PATIENTS = (
    "The datasets have no patient IDs, so the splits are not by patient. Images of one "
    "patient may be in training and test, and results are probably optimistic."
)


class Refusal(Exception):
    """A reason not to evaluate at all."""


# ---------------------------------------------------------------- data
def read_polygons(label_path: Path) -> list[np.ndarray]:
    """Polygons of one YOLO label file as (x, y) arrays in 0..1. Empty file: no polyp."""
    polygons = []
    for line in label_path.read_text(encoding="ascii").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        try:
            values = [float(v) for v in parts[1:]]
        except ValueError:
            raise Refusal(f"Unreadable label line in {label_path.name}.")
        if (parts[0] != "0" or len(values) < 6 or len(values) % 2
                or not all(0 <= v <= 1 for v in values)):
            raise Refusal(f"Bad polygon in {label_path.name}.")
        polygons.append(np.array(values).reshape(-1, 2))
    return polygons


def polygons_to_mask(polygons, shape) -> np.ndarray:
    """Same as training/train.ipynb."""
    height, width = shape
    mask = np.zeros(shape, np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.round(polygon * [width, height]).astype(np.int32)], 1)
    return mask.astype(bool)


def load_data(data_dir: Path) -> dict[str, list[dict]]:
    """Check all splits against what prepare.py recorded. Opens no image.

    Returns {split: [{id, class, path, polygons}]} in id order.
    """
    test_dir = data_dir / TEST_FOLDER
    dataset_dir = data_dir / DATASET_FOLDER
    split_dir = data_dir / SPLIT_FOLDER
    for folder in (test_dir, dataset_dir):
        incomplete = folder.with_name(folder.name + "_INCOMPLETE")
        if incomplete.exists() or (folder / "INCOMPLETE.txt").exists():
            raise Refusal(f"The data is INCOMPLETE ({folder}). Rebuild it with all "
                          "downloads using data/prepare.py.")
    status_file = split_dir / "STATUS.txt"
    yaml_files = (test_dir / TEST_YAML, dataset_dir / DATASET_YAML)
    manifest_file = split_dir / "manifest.csv"
    for needed in (test_dir, dataset_dir, status_file, *yaml_files, manifest_file):
        if not needed.exists():
            raise Refusal(f"Data is missing: {needed} not found.")
    status = status_file.read_text(encoding="utf-8").strip()
    if status != STATUS_COMPLETE:
        raise Refusal(f"The data is not complete. {status_file} says: {status}")
    for yaml_file in yaml_files:
        if "INCOMPLETE" in yaml_file.read_text(encoding="utf-8"):
            raise Refusal(f"{yaml_file} marks the data as INCOMPLETE.")

    with manifest_file.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))

    data = {split: _load_split(test_dir, split_dir, manifest, split)
            for split in (POLYP_SPLIT, NORMAL_SPLIT)}
    for split in DATASET_SPLITS:
        data[split] = _load_split(dataset_dir, split_dir, manifest, split)
    return data


def _load_split(folder: Path, split_dir: Path, manifest, split: str) -> list[dict]:
    list_file = split_dir / f"{split}.txt"
    ids = list_file.read_text(encoding="utf-8").split() if list_file.is_file() else []
    if not ids:
        kind = {POLYP_SPLIT: "polyp ", NORMAL_SPLIT: "normal "}.get(split, "")
        raise Refusal(f"Empty split '{split}': there are no {kind}images.")
    rows = {row["id"]: row for row in manifest if row["split"] == split}
    if sorted(ids) != sorted(rows):
        raise Refusal(f"{list_file.name} and manifest.csv disagree.")

    images = _files_by_stem(folder / "images" / split, IMAGE_SUFFIXES)
    labels = _files_by_stem(folder / "labels" / split, {".txt"})
    for name, found in (("images", images), ("labels", labels)):
        missing, extra = set(rows) - set(found), set(found) - set(rows)
        if missing or extra:
            raise Refusal(f"{split} {name}: {len(missing)} missing and {len(extra)} "
                          f"unexpected files compared with {list_file.name}.")

    records = []
    for image_id in sorted(ids):
        row, polygons = rows[image_id], read_polygons(labels[image_id])
        is_polyp = row["class"] == "polyp"
        expected = {POLYP_SPLIT: True, NORMAL_SPLIT: False}.get(split, is_polyp)
        if is_polyp != expected or bool(polygons) != is_polyp:
            raise Refusal(f"Label or class does not fit split '{split}': {image_id}")
        if str(len(polygons)) != row["polygons"]:
            raise Refusal(f"Label differs from manifest.csv: {image_id}")
        records.append({"id": image_id, "class": row["class"],
                        "path": images[image_id], "polygons": polygons})
    if split in DATASET_SPLITS and len({r["class"] == "polyp" for r in records}) != 2:
        raise Refusal(f"Split '{split}' needs both polyp images and normal images.")
    return records


def fingerprint(data) -> str:
    """Same value as fingerprint() in training/train.ipynb for the train and val files.

    The notebook sorts paths on Linux, which is case-sensitive, so sort by name here:
    sorting Windows paths would ignore case.
    """
    lines = []
    for split in sorted(DATASET_SPLITS):
        for record in sorted(data[split], key=lambda r: r["path"].name):
            md5 = hashlib.md5(record["path"].read_bytes()).hexdigest()
            lines.append(f"{split}:{record['path'].name}:{md5}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def check_same_data(model, data) -> str:
    """Refuse unless the model records that it was trained on the local train/val files."""
    dataset = model.info.get("dataset")
    recorded = dataset.get("fingerprint") if isinstance(dataset, dict) else None
    if not recorded:
        raise Refusal(f"{config.MODEL_INFO_NAME} has no dataset fingerprint, so it cannot "
                      "be checked that the test images were not used in training.")
    if recorded != fingerprint(data):
        raise Refusal("The model was trained on other data than the local train and "
                      "validation files (dataset fingerprint differs), so test images may "
                      "have been in its training data.")
    return recorded


def _files_by_stem(folder: Path, suffixes) -> dict[str, Path]:
    if not folder.is_dir():
        raise Refusal(f"Data is missing: {folder} not found.")
    files = [p for p in folder.iterdir() if p.suffix.lower() in suffixes]
    by_stem = {p.stem: p for p in files}
    if len(by_stem) != len(files):
        raise Refusal(f"Two files with the same name in {folder}.")
    return by_stem


def read_cleaned_image(path: Path) -> np.ndarray:
    """A dataset image. prepare.py already cleaned it, so it is NOT cleaned again here.

    Refuses anything that does not look like clean_frame's output.
    """
    image = read_image(path)
    if (image.shape[:2] != (CLEAN_HEIGHT, CLEAN_WIDTH)
            or image[~FRAME_MASK].mean() > OUTSIDE_FRAME_MEAN):
        raise Refusal(f"Image is not a cleaned picture: {path.name}. Rebuild the data with "
                      "data/prepare.py.")
    return image


def read_image(path: Path) -> np.ndarray:
    # np.fromfile also works with non-ASCII Windows paths.
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise Refusal(f"Cannot read image: {path.name}")
    return image


# ---------------------------------------------------------------- model
def load_model():
    """(detector, threshold); refuses anything that should not be evaluated."""
    try:
        import detector as detector_module

        model = detector_module.load_detector()
    except ImportError as error:
        raise Refusal(f"The model code cannot be imported: {error}")
    except AnalysisError as error:
        raise Refusal(str(error))
    info = model.info
    if not info:
        raise Refusal(f"{config.MODEL_INFO_NAME} is missing beside the model.")
    if info.get("smoke_test") is not False:
        raise Refusal("This is a smoke test model, or model_info.json does not say it is "
                      "not one. Its numbers would mean nothing.")
    threshold = info.get("confidence_threshold")
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not 0 < threshold < 1):
        raise Refusal(f"{config.MODEL_INFO_NAME} has no usable confidence_threshold.")
    return model, float(threshold)


def sha256(path: Path) -> str:
    """Hash of a file, or of all files (with their names) in a folder."""
    digest = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for file in files:
        if path.is_dir():
            digest.update(file.relative_to(path).as_posix().encode())
        with file.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def predict(model, image, threshold):
    """(union mask, [mask], [confidence]) for one image."""
    detections = model.predict(image, threshold)
    masks = [np.asarray(d.mask, dtype=bool) for d in detections]
    union = np.zeros(image.shape[:2], bool)
    for mask in masks:
        if mask.shape != union.shape:
            raise Refusal(f"The model returned a mask of size {mask.shape} "
                          f"for an image of size {union.shape}.")
        union |= mask
    return union, masks, [float(d.conf) for d in detections]


# ---------------------------------------------------------------- metrics
def dice(a, b) -> float:
    total = int(a.sum()) + int(b.sum())
    return 1.0 if total == 0 else 2.0 * int((a & b).sum()) / total


def iou(a, b) -> float:
    union = int((a | b).sum())
    return 0.0 if union == 0 else int((a & b).sum()) / union


def match_regions(truths, predictions, threshold=MATCH_IOU) -> dict[int, int]:
    """One-to-one matching with as many pairs as possible: {prediction: truth region}."""
    allowed = [[p for p, pred in enumerate(predictions) if iou(truth, pred) >= threshold]
               for truth in truths]
    owner: dict[int, int] = {}

    def assign(truth, seen):
        for p in allowed[truth]:
            if p in seen:
                continue
            seen.add(p)
            if p not in owner or assign(owner[p], seen):
                owner[p] = truth
                return True
        return False

    for truth in range(len(truths)):
        assign(truth, set())
    return owner


def wilson(hits: int, n: int):
    """95% Wilson interval of a proportion, or None without data."""
    if n == 0:
        return None
    z = 1.959964
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def bootstrap_ci(values):
    """95% percentile bootstrap interval of a mean, resampling images."""
    if len(values) < 2:
        return None
    values = np.asarray(values, float)
    rng = np.random.default_rng(SEED)
    means = [values[rng.integers(0, len(values), len(values))].mean()
             for _ in range(BOOTSTRAP_SAMPLES)]
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def proportion(hits: int, n: int) -> dict:
    return {"count": hits, "n": n, "value": hits / n if n else None, "ci95": wilson(hits, n)}


def mean_of(values) -> dict:
    return {"n": len(values), "value": float(np.mean(values)) if values else None,
            "ci95": bootstrap_ci(values)}


def calibration(detections) -> dict:
    """Reliability of [(confidence, correct)] in bins 0.1 wide, and the expected error."""
    bins, error = [], 0.0
    for low in range(10):
        chosen = [(c, ok) for c, ok in detections if min(int(c * 10), 9) == low]
        if not chosen:
            continue
        confidence = float(np.mean([c for c, _ in chosen]))
        correct = sum(ok for _, ok in chosen)
        bins.append({"from": low / 10, "to": (low + 1) / 10, "detections": len(chosen),
                     "mean_confidence": confidence,
                     "share_correct": proportion(correct, len(chosen))})
        error += len(chosen) / len(detections) * abs(correct / len(chosen) - confidence)
    return {"detections": len(detections), "bins": bins,
            "expected_calibration_error": error if detections else None}


# ---------------------------------------------------------------- worst cases
def _outline(picture, mask, colour, width, dashed):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_NONE)
    dash = width * 5
    for contour in contours:
        points = contour.reshape(-1, 2)
        closed = np.vstack([points, points[:1]])
        step = dash * 2 if dashed else len(closed)
        for start in range(0, len(closed), step):
            piece = closed[start : start + (dash + 1 if dashed else step)]
            for colour_, extra in (((0, 0, 0), 2), (colour, 0)):
                cv2.polylines(picture, [piece], False, colour_, width + extra, cv2.LINE_AA)


def draw_case(image, truth, predicted, score) -> bytes:
    """JPEG with solid ground truth and dashed prediction outlines, and a legend below."""
    scale = max(1.0, 480 / image.shape[1])
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    picture = cv2.resize(image, size)
    truth, predicted = (cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
                        for m in (truth, predicted))
    width = max(2, size[0] // 300)
    green, magenta = (0, 255, 0), (255, 0, 255)
    _outline(picture, truth, green, width, dashed=False)
    _outline(picture, predicted, magenta, width, dashed=True)

    legend = np.zeros((100, size[0], 3), np.uint8)
    cv2.line(legend, (10, 20), (90, 20), green, 3)
    for x in range(10, 90, 24):
        cv2.line(legend, (x, 50), (x + 12, 50), magenta, 3)
    none = "" if predicted.any() else " (none: nothing detected)"
    for text, at in (("Ground truth: solid line", (100, 26)),
                     (f"Prediction: dashed line{none}", (100, 56)),
                     (f"Dice {score:.3f}", (10, 88))):
        cv2.putText(legend, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", np.vstack([picture, legend]))
    if not ok:
        raise RuntimeError("Could not encode a worst-case image.")
    return encoded.tobytes()


# ---------------------------------------------------------------- the two test splits
def evaluate_polyps(model, records, threshold):
    images, worst, detections = [], [], []
    for record in records:
        image = read_cleaned_image(record["path"])
        shape = image.shape[:2]
        regions = [polygons_to_mask([p], shape) for p in record["polygons"]]
        truth = polygons_to_mask(record["polygons"], shape)
        union, masks, confidences = predict(model, image, threshold)
        matches = match_regions(regions, masks)
        score = dice(union, truth)
        detections += [(c, p in matches) for p, c in enumerate(confidences)]
        images.append({"id": record["id"], "dice": score, "regions": len(regions),
                       "matched": len(matches), "detections": len(masks),
                       "area": float(truth.mean())})
        key = (score, record["id"])
        if len(worst) < WORST_CASES or key < worst[-1][0]:
            worst.append((key, draw_case(image, truth, union, score)))
            worst.sort(key=lambda case: case[0])
            del worst[WORST_CASES:]
    return images, worst, detections


def summarise_polyps(images) -> dict:
    def summary(chosen):
        return {
            "images": len(chosen),
            "mean_dice": mean_of([i["dice"] for i in chosen]),
            "polyp_sensitivity": proportion(sum(i["matched"] for i in chosen),
                                            sum(i["regions"] for i in chosen)),
        }

    result = summary(images)
    result["by_polyp_size"] = {
        name: summary([i for i in images if low <= i["area"] < high])
        for name, low, high in SIZE_BINS
    }
    result["failures"] = {
        "polyp images with no detection": sum(i["detections"] == 0 for i in images),
        "polyp images with detections but a region not matched":
            sum(i["detections"] > 0 and i["matched"] < i["regions"] for i in images),
        "detections on polyp images that match no region":
            sum(i["detections"] - i["matched"] for i in images),
    }
    return result


def evaluate_normals(model, records, threshold):
    """[(class, number of detections)] and [(confidence, False)] for calibration."""
    counts, detections = [], []
    for record in records:
        _, _, confidences = predict(model, read_cleaned_image(record["path"]), threshold)
        counts.append((record["class"], len(confidences)))
        detections += [(c, False) for c in confidences]
    return counts, detections


def summarise_normals(counts) -> dict:
    def summary(chosen):
        n = len(chosen)
        alarms = sum(c > 0 for c in chosen)
        interval = wilson(alarms, n)
        per_image = mean_of([100.0 * c for c in chosen])
        return {
            "images": n,
            "images_with_a_detection": alarms,
            "false_alarms_per_100_images": 100.0 * alarms / n,
            "false_alarms_ci95": [100.0 * v for v in interval],
            "specificity": proportion(n - alarms, n),
            "detections": sum(chosen),
            "detections_per_100_images": per_image["value"],
            "detections_ci95": per_image["ci95"],
        }

    result = summary([c for _, c in counts])
    result["by_class"] = {
        name: summary([c for kind, c in counts if kind == name])
        for name in sorted({kind for kind, _ in counts})
    }
    return result


def evaluate_validation(model, records, threshold) -> dict:
    """Mean Dice and false alarms of the exported model on the validation images."""
    scores, counts = [], []
    for record in records:
        image = read_cleaned_image(record["path"])
        union, _, confidences = predict(model, image, threshold)
        if record["class"] == "polyp":
            truth = polygons_to_mask(record["polygons"], image.shape[:2])
            scores.append(dice(union, truth))
        else:
            counts.append((record["class"], len(confidences)))
    normal = summarise_normals(counts)
    return {"mean_dice": mean_of(scores),
            "false_alarms_per_100": normal["false_alarms_per_100_images"],
            "normal": normal}


# ---------------------------------------------------------------- speed
def time_model(model, records, threshold) -> dict:
    """Time predict() only; images are read one at a time outside the timed part."""
    first = read_cleaned_image(records[0]["path"])
    for _ in range(WARMUP_RUNS):
        model.predict(first, threshold)
    seconds = []
    for record in records:
        image = read_cleaned_image(record["path"])
        started = time.perf_counter()
        model.predict(image, threshold)
        seconds.append(time.perf_counter() - started)
    return {"images": len(seconds), "warmup_runs": WARMUP_RUNS,
            "fps": len(seconds) / max(sum(seconds), 1e-9),
            "median_ms": 1000 * float(np.median(seconds))}


def default_clip() -> Path | None:
    folder = config.OUTPUTS_DIR / "demo_clips"
    if not folder.is_dir():
        return None
    clips = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
    return clips[0] if clips else None


def time_pipeline(clip: Path | None, threshold: float) -> dict:
    """Full overlay pipeline on one clip. Its run folder goes to a temp folder we delete."""
    if clip is None:
        return {"fps": None, "not_measured": "no clip given and none in outputs/demo_clips"}
    real_outputs = config.OUTPUTS_DIR
    temporary = Path(tempfile.mkdtemp(prefix="polyp-evaluate-"))
    try:
        config.OUTPUTS_DIR = temporary
        result = pipeline.analyse(clip, conf=threshold)
        return {"fps": float(result.stats["processing_fps"]),
                "frames": result.stats.get("frames"), "clip_sha256": sha256(clip),
                "frame_stride": config.FRAME_STRIDE}
    except Exception as error:  # the accuracy results must not be lost over a timing run
        return {"fps": None, "not_measured": f"{type(error).__name__}: {error}"}
    finally:
        config.OUTPUTS_DIR = real_outputs
        shutil.rmtree(temporary, ignore_errors=True)


def time_cleaning(clip: Path | None) -> dict:
    """Time clean_frame on frames of the clip (the dataset images are already cleaned)."""
    seconds = []
    if clip is not None:
        capture = cv2.VideoCapture(str(clip))
        while len(seconds) < CLEANING_FRAMES:
            ok, frame = capture.read()
            if not ok:
                break
            started = time.perf_counter()
            clean_frame(frame)
            seconds.append(time.perf_counter() - started)
        capture.release()
    if not seconds:
        return {"median_ms": None, "frames": 0}
    return {"median_ms": 1000 * float(np.median(seconds)), "frames": len(seconds)}


# ---------------------------------------------------------------- report
def _number(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _interval(ci, digits=3):
    return "CI n/a" if ci is None else f"95% CI {ci[0]:.{digits}f}-{ci[1]:.{digits}f}"


def _metric(item):
    return f"{_number(item['value'])} ({_interval(item['ci95'])}, n={item['n']})"


def readable(m: dict) -> str:
    test, normal = m["test_polyp"], m["test_normal"]
    val, speed = m["validation"], m["speed"]
    lines = [
        "POLYP MODEL EVALUATION",
        m["disclaimer"],
        "",
        f"Date            {m['date']}",
        f"Model           {m['model']['file']}  backend {m['model']['backend']}  "
        f"imgsz {m['model']['imgsz']}",
        f"Model SHA-256   {m['model']['sha256']}",
        f"Threshold       {m['threshold']} (from model_info.json, chosen on validation)",
        f"Images          {m['image_counts']['polyp']} polyp test, "
        f"{m['image_counts']['normal']} normal test",
        "",
        "VALIDATION",
        f"Both are {VAL_LABEL}",
    ]
    local, notebook = val["local"], val["notebook"]
    verdict = "met" if local["mean_dice"]["value"] >= VAL_DICE_TARGET else "NOT MET"
    ci = local["normal"]["false_alarms_ci95"]
    lines += [
        "Exported model, recomputed here (checked against the target):",
        f"  mean Dice {_metric(local['mean_dice'])}, target >= {VAL_DICE_TARGET:.2f}: {verdict}",
        f"  false alarms per 100 normal images {local['false_alarms_per_100']:.1f} "
        f"(95% CI {ci[0]:.1f}-{ci[1]:.1f}, n={local['normal']['images']})",
        "Training notebook (model before export, from model_info.json):",
        f"  mean Dice {_number(notebook['mean_dice'])}, false alarms per 100 normal images "
        f"{_number(notebook['false_alarms_per_100'], 1)}",
    ]
    lines += [
        "",
        f"HELD-OUT TEST: {INTERNAL_LABEL}",
        f"Mean Dice per polyp image      {_metric(test['mean_dice'])}",
        f"Polyp sensitivity (IoU >= 0.5) {_metric(test['polyp_sensitivity'])}",
        "",
        "By polyp size (share of the picture filled by all polyps in the image)",
    ]
    for name, group in test["by_polyp_size"].items():
        lines.append(f"  {name:18s} images {group['images']:4d}  Dice "
                     f"{_metric(group['mean_dice'])}  sensitivity "
                     f"{_metric(group['polyp_sensitivity'])}")
    lines += ["", "HELD-OUT NORMAL IMAGES (same internal test)",
              "  group              images  false alarms /100 (95% CI)   "
              "detections /100  specificity"]
    for name, g in [("all", normal), *normal["by_class"].items()]:
        ci = g["false_alarms_ci95"]
        lines.append(f"  {name:18s} {g['images']:6d}  {g['false_alarms_per_100_images']:6.1f} "
                     f"({ci[0]:.1f}-{ci[1]:.1f})          {g['detections_per_100_images']:8.1f}"
                     f"         {g['specificity']['value']:.3f}")
    cal = m["calibration"]
    lines += ["", "CALIBRATION of detections above the threshold (correct = matched at IoU 0.5)",
              f"  detections {cal['detections']}, expected calibration error "
              f"{_number(cal['expected_calibration_error'])}"]
    for b in cal["bins"]:
        lines.append(f"  confidence {b['from']:.1f}-{b['to']:.1f}: n={b['detections']}, mean "
                     f"{b['mean_confidence']:.3f}, correct {_number(b['share_correct']['value'])}")
    lines += ["", "FAILURES"]
    lines += [f"  {name}: {count}" for name, count in test["failures"].items()]
    lines.append("  Worst cases (lowest Dice): "
                 + ", ".join(f"{c['file']} {c['dice']:.3f}" for c in m["worst_cases"]))
    model_speed, full = speed["model_only"], speed["full_pipeline"]
    cleaning = speed["cleaning"]
    lines += ["", f"SPEED on this CPU ({speed['processor']}), input {m['model']['imgsz']} px, "
                  f"backend {m['model']['backend']}",
              f"  Model alone    {model_speed['fps']:.1f} FPS (median "
              f"{model_speed['median_ms']:.0f} ms, {model_speed['images']} images, "
              "already cleaned: cleaning not included)"]
    if cleaning["median_ms"] is not None:
        lines.append(f"  Frame cleaning median {cleaning['median_ms']:.0f} ms per frame "
                     f"({cleaning['frames']} clip frames)")
    if full["fps"] is None:
        lines.append(f"  Full pipeline  not measured: {full['not_measured']}")
    else:
        lines.append(f"  Full pipeline  {full['fps']:.1f} FPS over {full['frames']} frames "
                     f"(one clip, cleaning included, model on every {full['frame_stride']} frame(s))")
    lines += ["", "LIMITS"] + [f"  {text}" for text in m["limits"]]
    return "\n".join(lines) + "\n"


def evaluate(clip: Path | None = None) -> Path:
    """Run everything, then write the results. Raises Refusal before writing anything."""
    if clip is not None and not clip.is_file():
        raise Refusal(f"Clip not found: {clip}")
    data = load_data(DATA_DIR)
    model, threshold = load_model()
    data_fingerprint = check_same_data(model, data)
    out_dir = config.OUTPUTS_DIR / "evaluation"
    model_path = Path(model.path)

    local_validation = evaluate_validation(model, data[VAL_SPLIT], threshold)
    images, worst, detections = evaluate_polyps(model, data[POLYP_SPLIT], threshold)
    counts, normal_detections = evaluate_normals(model, data[NORMAL_SPLIT], threshold)
    timing_set = (data[POLYP_SPLIT][:TIMING_IMAGES_PER_SPLIT]
                  + data[NORMAL_SPLIT][:TIMING_IMAGES_PER_SPLIT])
    clip = clip or default_clip()
    speed = {
        "cleaning": time_cleaning(clip),
        "processor": platform.processor() or platform.machine(),
        "model_only": time_model(model, timing_set, threshold),
        "full_pipeline": time_pipeline(clip, threshold),
    }
    validation = model.info.get("sizes", {}).get(str(model.imgsz), {}).get("validation", {})

    metrics = {
        "disclaimer": config.DISCLAIMER,
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "model": {"file": model_path.name, "sha256": sha256(model_path),
                  "backend": model.backend, "imgsz": model.imgsz},
        "threshold": threshold,
        "image_counts": {"polyp": len(data[POLYP_SPLIT]), "normal": len(data[NORMAL_SPLIT])},
        "dataset_fingerprint": data_fingerprint,
        "validation": {
            "label": VAL_LABEL,
            "dice_target": VAL_DICE_TARGET,
            "local": local_validation,
            "notebook": {"mean_dice": validation.get("mean_dice"),
                         "false_alarms_per_100": validation.get("false_alarms_per_100")},
        },
        "test_label": INTERNAL_LABEL,
        "test_polyp": summarise_polyps(images),
        "test_normal": summarise_normals(counts),
        "calibration": calibration(detections + normal_detections),
        "speed": speed,
        "worst_cases": [{"file": f"worst_{n}.jpg", "id": key[1], "dice": key[0]}
                        for n, (key, _) in enumerate(worst, start=1)],
        "per_image_polyp": images,
        "limits": [
            NO_PATIENTS,
            "Still images from the training sources; not measured on video or on other "
            "hospitals' data. Not clinically validated.",
            "Confidence intervals treat images and polyp regions as independent, so they "
            "are probably too narrow.",
            "Subgroups are only normal-image class and polyp size; the data holds nothing "
            "about patients, equipment or centres.",
        ],
    }
    table = readable(metrics)

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("worst_*.jpg"):
        old.unlink()
    for number, (_, picture) in enumerate(worst, start=1):
        (out_dir / f"worst_{number}.jpg").write_bytes(picture)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "report.txt").write_text(table, encoding="utf-8")
    print(table)
    return out_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clip", type=Path,
                        help="video for timing the full pipeline (default: first demo clip)")
    args = parser.parse_args(argv)
    try:
        out_dir = evaluate(args.clip)
    except (Refusal, AnalysisError) as refusal:  # AnalysisError: the model failed while running
        print(f"NOT EVALUATED: {refusal}", file=sys.stderr)
        return 1
    print(f"Written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
