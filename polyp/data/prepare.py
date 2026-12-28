"""Turn Kvasir-SEG and HyperKvasir normals into a YOLO segmentation dataset.

Run from anywhere (paths default to folders next to this file):
    python prepare.py --clips DEMO_CLIPS_FOLDER  # also (re)checks the demo clips
    python prepare.py                     # uses the saved list of demo exclusions
    python prepare.py --allow-incomplete  # build what is possible, marked INCOMPLETE

Output under processed/:
    dataset/     train and validation only; this folder (or its zip) goes to Kaggle
    local_test/  held-out test images; never uploaded, never used for tuning
and kaggle/polyp-dataset.zip next to it: the one file to upload (dataset/, zipped).

Neither Kvasir set has patient IDs, so splits CANNOT be made by patient. Images of one
patient may sit in train, validation and test; perceptual hashing only removes
near-duplicate pictures and many images of the same scene (scenes.py). The test split is therefore an INTERNAL test (same source as
training), not an external one. CVC-ClinicDB is not approved for use and is refused.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Matching runs in many threads; one maths thread each is far faster. Must precede numpy.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA_DIR))  # so "python -I prepare.py" still finds scope_box

import demo_check  # noqa: E402
import scenes  # noqa: E402
import scope_box  # noqa: E402
from scope_box import box_slices, clean_frame, mask_to_clean  # noqa: E402

# ---------------------------------------------------------------- data settings
SEED = 2026
VAL_FRACTION = 0.15  # of Kvasir-SEG
TEST_FRACTION = 0.15  # internal test, stays local
# Negatives: at most this many images per class, so the large classes do not dominate
# (ileum has 9 images and is used whole). Normals do not have to number as many as polyp
# images; the counts are printed by each build.
NEGATIVE_CLASS_CAP = 330
NEGATIVE_SPLIT = {"train": 0.48, "val": 0.10, "test_negatives": 0.42}

MASK_THRESHOLD = 127  # a mask pixel is polyp if above this
MIN_REGION_FRACTION = 0.0005  # smaller regions (share of image area) are specks
POLYGON_EPSILON_PX = 1.0  # polygon simplification
JPEG_QUALITY = 95

# Near-duplicate grouping, on the central area of the picture (frame shape, text and
# boxes dominate a whole-frame hash). Two images match when the perceptual hashes are
# close AND the pixels correlate. Chosen by viewing pairs: real duplicates reached
# distance 10 and correlated >= 0.94; the hash alone chained 52 unrelated images.
PHASH_MAX_DISTANCE = 10  # out of 64 bits
MIN_CORRELATION = 0.92
# Inside the cleaned frame and clear of the box: black areas that every picture shares
# would otherwise make unrelated images correlate.
PHASH_CROP = (0.36, 0.20, 0.88, 0.80)  # left, top, right, bottom of the lit area

# Black box. Every picture goes through scope_box.clean_frame, which gives all of them
# the same size, frame and box position. Training and validation images of both classes
# are then given that box until the same share has it.
LIT_LEVEL = 30  # rows and columns brighter than this belong to the picture
FINAL_BOXED_SHARE = 0.70  # at least this share of polyp and of normal images
MAX_POLYP_HIDDEN = 0.15  # an added box may hide at most this share of any region

# HyperKvasir labelled-image classes, matched by folder name at any depth.
# Chosen by viewing samples of every candidate class; needs sign-off. Each entry lists
# the accepted folder spellings. Must match NEGATIVE_CLASSES in training/train.ipynb.
NEGATIVE_CLASSES = {
    "cecum": ("cecum", "normal-cecum"),  # normal colon landmark
    "ileum": ("ileum",),  # normal, seen at the end of a colonoscopy (only 9 images)
    "retroflex-rectum": ("retroflex-rectum",),  # normal landmark, scope visible
    "bbps-2-3": ("bbps-2-3",),  # clean bowel
    "bbps-0-1": ("bbps-0-1",),  # poor preparation: stool is a likely false alarm
    "impacted-stool": ("impacted-stool",),  # lumps that resemble polyps
}
EXCLUDED_CLASSES = {
    "polyps": "polyps; same images as Kvasir-SEG",
    "dyed-lifted-polyps": "contains polyps",
    "dyed-resection-margins": "adjoins removed polyps; residual tissue possible",
    "ulcerative-colitis-*": "higher grades show many polyp-like protrusions",
    "hemorrhoids": "protrusions, ambiguous; only 6 images",
    "upper GI (pylorus, z-line, retroflex-stomach, barretts, oesophagitis)":
        "not seen in colonoscopy; an easy shortcut for the model",
}
POLYP_FOLDER_NAMES = ("polyp", "polyps")
# Looks like a few long recordings, so it cannot be split cleanly: written to no split.
# Its images still take part in scene grouping, so scenes it shares stay together.
DROPPED_CLASSES = ("impacted-stool",)
MAX_NEGATIVE_MATCH_SHARE = 0.05  # more negatives than this matching polyps is an error

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
OUTPUT_MARKER = ".made_by_prepare_py"
SPLIT_NAMES = ("train", "val", "test", "test_negatives")
UPLOAD_SPLITS = ("train", "val")
DEMO_LIST = DATA_DIR / "demo_excluded.txt"
SCENE_CACHE = DATA_DIR / "scene_pairs.txt"
EXCLUDED_LIST = DATA_DIR / "excluded_images.txt"  # left out by eye, with reasons
# Found on the finished files: scene repeats across splits and banner text. Applied after splitting,
# so that no other image moves.
REPEATS_LIST = DATA_DIR / "dropped_repeats.txt"
DEMO_SIFT_EVERY = 12  # about 2 frames per second; hash and correlation use every frame


class PrepareError(Exception):
    pass


# ---------------------------------------------------------------- image helpers
def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, np.uint8), flags)
    if image is None:
        raise PrepareError(f"Cannot read image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    options = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY] if path.suffix == ".jpg" else []
    ok, encoded = cv2.imencode(path.suffix, image, options)
    if not ok:
        raise PrepareError(f"Cannot encode image: {path}")
    encoded.tofile(path)


def lit_area(image: np.ndarray) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the picture inside its black margins."""
    lit = image.max(axis=2) > LIT_LEVEL
    columns = np.flatnonzero(lit.mean(axis=0) > 0.05)
    rows = np.flatnonzero(lit.mean(axis=1) > 0.05)
    if len(columns) == 0 or len(rows) == 0:
        return 0, 0, image.shape[1], image.shape[0]
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def signature(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(64-bit perceptual hash, normalised grey thumbnail) of the central area."""
    left, top, right, bottom = lit_area(image)
    width, height = right - left, bottom - top
    x0, y0, x1, y1 = PHASH_CROP
    crop = image[top + int(y0 * height) : top + int(y1 * height),
                 left + int(x0 * width) : left + int(x1 * width)]
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    thumb = cv2.resize(grey, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    thumb = thumb.ravel() - thumb.mean()
    return low > np.median(low[1:]), thumb / max(float(np.linalg.norm(thumb)), 1e-6)


def regions(mask: np.ndarray) -> list[np.ndarray]:
    """Outlines of the connected regions of a boolean mask, specks removed."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    minimum = MIN_REGION_FRACTION * mask.size
    return [c for c in contours if cv2.contourArea(c) >= minimum]


def mask_to_polygons(mask: np.ndarray) -> list[str]:
    """YOLO segmentation lines (class 0) from a boolean mask, one per region."""
    height, width = mask.shape
    lines = []
    for contour in regions(mask):
        points = cv2.approxPolyDP(contour, POLYGON_EPSILON_PX, True).reshape(-1, 2)
        if len(points) < 3:
            points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue
        coords = points / [width, height]
        lines.append("0 " + " ".join(f"{value:.6f}" for value in coords.ravel()))
    return lines


def hidden_share(mask: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Largest share of any mask region that the box would cover."""
    x, y, w, h = box
    count, labels = cv2.connectedComponents(mask.astype(np.uint8))
    worst = 0.0
    for label in range(1, count):
        region = labels == label
        worst = max(worst, region[y : y + h, x : x + w].sum() / region.sum())
    return float(worst)


def standard_box() -> tuple[int, int, int, int]:
    """(x, y, width, height) of the lower-left box in a cleaned picture."""
    rows, columns = box_slices()
    return (columns.start, rows.start, columns.stop - columns.start, rows.stop - rows.start)


# ---------------------------------------------------------------- finding files
def images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def find_kvasir(root: Path) -> list[dict]:
    images = next((p for p in [root, *sorted(root.rglob("*"))]
                   if (p / "images").is_dir() and (p / "masks").is_dir()), None) \
        if root.is_dir() else None
    if images is None:
        return []
    items = []
    for path in images_in(images / "images"):
        mask = images / "masks" / path.name
        if not mask.is_file():
            raise PrepareError(f"No mask for {path.name}")
        items.append({"id": f"kvasir_{path.stem}", "source": "kvasir", "class": "polyp",
                      "path": path, "mask": mask, "sequence": ""})
    return items


def refuse_cvc(folder: Path) -> None:
    """CVC-ClinicDB is not approved: stop if a folder looks like it. Reads names only.

    Kvasir's random IDs can contain "cvc", so only names that START like CVC count.
    """
    if not folder.exists():
        return
    names = [*folder.resolve().parts, *(p.name for p in folder.rglob("*"))]
    for name in names:
        low = name.lower()
        if low == "cvc" or low.startswith(("cvc-", "cvc_")) or "clinicdb" in low \
                or low == "ground truth":
            raise PrepareError(f"CVC-ClinicDB is not approved for use; refusing {folder} "
                               f"(found '{name}').")


def check_negative_classes(classes: dict) -> None:
    for name, folders in classes.items():
        if any(f.lower() in POLYP_FOLDER_NAMES for f in (name, *folders)):
            raise PrepareError(
                "HyperKvasir's polyp folder must never be used as negatives: "
                "it holds the same images as Kvasir-SEG.")


def find_negatives(root: Path, classes: dict = NEGATIVE_CLASSES) -> list[dict]:
    check_negative_classes(classes)
    # Only the folder itself: the project folder above it is also called "polyp".
    if root.resolve().name.lower() in POLYP_FOLDER_NAMES:
        raise PrepareError(f"Negatives folder is a polyp folder: {root}")
    if not root.is_dir():
        return []
    folders = [p for p in sorted(root.rglob("*")) if p.is_dir()]
    items, missing = [], []
    for name, spellings in classes.items():
        found = [path for folder in folders if folder.name.lower() in spellings
                 for path in images_in(folder)]
        if not found:
            missing.append(name)
        items += [{"id": f"hyper_{name}_{path.stem}", "source": "hyperkvasir",
                   "class": name, "path": path, "mask": None, "sequence": ""}
                  for path in found]
    if items and missing:
        raise PrepareError(f"HyperKvasir class folders not found: {', '.join(missing)}")
    return items


# ---------------------------------------------------------------- grouping, split
def clean_mask(item: dict, geometry, boxed: bool) -> np.ndarray:
    """The polyp mask cropped and resized like its cleaned picture; boxes removed."""
    mask = mask_to_clean(load_mask(item), geometry)
    if boxed:
        mask[box_slices()] = False
    return mask


def scan(items: list[dict]) -> None:
    """Add hash, checksum, box and polyp-area figures to every item, one at a time."""
    for item in items:
        original = read_image(item["path"])
        picture, geometry = clean_frame(original)
        item["hash"], item["thumb"] = signature(picture)
        item["md5"] = hashlib.md5(item["path"].read_bytes()).hexdigest()
        item["scope_box"] = scope_box.find_scope_box(original)
        item["boxed"] = not picture[box_slices()].any()
        item["box_shape"] = oversized_box(picture) if item["boxed"] else None
        item.update(random_boxes=[], split="", group="", polyp_lost="")
        if item["mask"]:
            before = load_mask(item).sum() * (picture.shape[0] * picture.shape[1]
                                              / (geometry.width * geometry.height))
            after = clean_mask(item, geometry, item["boxed"])
            item["polyp_lost"] = round(max(0.0, 1 - after.sum() / max(before, 1)), 4)
            if not mask_to_polygons(after):
                item["split"] = "excluded_polyp_not_visible"


def oversized_box(picture: np.ndarray) -> tuple[int, int, int, int] | None:
    """(x, y, w, h) of a lower-left black area reaching clearly past the standard box.

    Some source images carry their own, larger black rectangle there.
    """
    height, width = picture.shape[:2]
    rows, columns = box_slices()
    black = (picture.max(axis=2) <= 6) | ~scope_box.FRAME_MASK
    across = black[int(0.80 * height) : int(0.90 * height)].mean(axis=0) > 0.9
    up = black[:, int(0.20 * width) : int(0.28 * width)].mean(axis=1) > 0.9
    right = width if across.all() else int(np.argmin(across))
    top = 0 if up.all() else height - int(np.argmin(up[::-1]))
    if right <= columns.stop + 8 and top >= rows.start - 8:
        return None
    right, top = max(right, columns.stop), min(top, rows.start)
    return 0, top, right, height - top


def stack(items: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    return (np.array([i["hash"] for i in items]), np.array([i["thumb"] for i in items]))


def near(others: tuple[np.ndarray, np.ndarray], item: dict) -> np.ndarray:
    """Which of the stacked images are near-duplicates of this item."""
    hashes, thumbs = others
    close = (hashes != item["hash"]).sum(axis=1) <= PHASH_MAX_DISTANCE
    return close & (thumbs @ item["thumb"] >= MIN_CORRELATION)


def group_items(items: list[dict], prefix: str, links=()) -> list[list[dict]]:
    """Connected groups of near-duplicates (and linked IDs), ordered by first member."""
    if not items:
        return []
    hashes, thumbs = stack(items)
    parent = list(range(len(items)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(items)):
        for j in np.flatnonzero(near((hashes[i + 1 :], thumbs[i + 1 :]), items[i])) + i + 1:
            parent[root(int(j))] = root(i)
    position = {item["id"]: i for i, item in enumerate(items)}
    for a, b in links:
        if a in position and b in position:
            parent[root(position[a])] = root(position[b])
    groups: dict[int, list[dict]] = {}
    for i, item in enumerate(items):
        groups.setdefault(root(i), []).append(item)
    result = list(groups.values())
    for number, group in enumerate(result):
        for item in group:
            item["group"] = f"{prefix}{number:05d}"
    return result


def split_polyps(kvasir: list[dict], scene_cache: Path = SCENE_CACHE) -> None:
    """Depends only on Kvasir-SEG, so adding negatives never reshuffles it."""
    groups = group_items(kvasir, "k", scenes.links(kvasir, scene_cache))
    wanted = {"test": round(TEST_FRACTION * len(kvasir)),
              "val": round(VAL_FRACTION * len(kvasir))}
    for index in np.random.default_rng(SEED).permutation(len(groups)):
        split = next((name for name, left in wanted.items() if left > 0), "train")
        if split in wanted:
            wanted[split] -= len(groups[index])
        for item in groups[index]:
            item["split"] = split


def split_negatives(negatives: list[dict], polyps: list[dict],
                    scene_cache: Path = SCENE_CACHE) -> None:
    """Drop negatives that look like any polyp image, cap each class, split by group.

    Under the cap, one image is taken from every near-duplicate group before a second
    one is taken from any. The rest are marked "unused_over_cap": listed in the
    manifest, written nowhere.
    """
    if not negatives:
        return
    others = stack(polyps)
    md5 = {item["md5"] for item in polyps}
    matched = [n for n in negatives if n["md5"] in md5 or near(others, n).any()]
    if len(matched) > MAX_NEGATIVE_MATCH_SHARE * len(negatives):
        raise PrepareError(
            f"{len(matched)} of {len(negatives)} negatives match polyp images. "
            "Is the polyp folder among them? Look before changing the limit.")
    matched_ids = {item["id"] for item in matched}
    rng = np.random.default_rng(SEED + 1)
    by_class: dict[str, list[list[dict]]] = {}
    for group in group_items(negatives, "n"):
        if any(item["id"] in matched_ids for item in group):
            for item in group:
                item["split"] = "excluded_matches_polyp"
        else:
            for name in sorted({item["class"] for item in group}):
                members = [item for item in group if item["class"] == name]
                by_class.setdefault(name, []).append(members)
    for name in sorted(by_class):
        groups = [by_class[name][i] for i in rng.permutation(len(by_class[name]))]
        chosen: list[list[dict]] = [[] for _ in groups]
        total = 0
        for turn in range(max(len(g) for g in groups)):
            for position, group in enumerate(groups):
                if turn < len(group) and total < NEGATIVE_CLASS_CAP:
                    chosen[position].append(group[turn])
                    total += 1
        for group in groups:
            for item in group:
                item["split"] = "unused_over_cap"
        by_class[name] = [item for members in chosen for item in members]

    # The kept images are now grouped by scene as well, and whole groups are split.
    kept = [item for name in sorted(by_class) for item in by_class[name]]
    scene_groups = group_items(kept, "s", scenes.links(kept, scene_cache))
    # Largest scenes first, each to the split its classes are furthest below their share
    # in, so that one long sequence does not leave validation almost without a class.
    short = {name: {split: share * len(members) for split, share in NEGATIVE_SPLIT.items()}
             for name, members in by_class.items()}
    order = [scene_groups[i] for i in rng.permutation(len(scene_groups))]
    for group in sorted(order, key=len, reverse=True):
        used = [i for i in group if i["class"] not in DROPPED_CLASSES]
        for item in group:
            item["split"] = "dropped_class"
        if not used:
            continue
        split = max(NEGATIVE_SPLIT, key=lambda s: sum(short[i["class"]][s] for i in used))
        for item in used:
            short[item["class"]][split] -= 1
            item["split"] = split


# ---------------------------------------------------------------- demo clips
def match_clips(items: list[dict], clip_dir: Path) -> tuple[dict, dict]:
    """Compare every clip frame with every image. Returns (matches, per-clip figures).

    An image matches when a frame is its near-duplicate (hash and correlation), or
    when enough local features agree (same scene, shifted, turned or zoomed).
    """
    clips = demo_check.clips_in(clip_dir)
    if not clips:
        raise PrepareError(f"No demo clips found in {clip_dir}")
    others = stack(items)
    features = [scenes.features(clean_frame(read_image(i["path"]))[0]) for i in items]
    pool = ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 4))
    matches: dict[str, set] = {}
    figures = {}
    for clip in clips:
        seen = {"frames": 0, "feature_frames": 0, "closest_hash": 64,
                "best_correlation": 0.0, "most_features": 0, "matches": set()}
        for index, frame in demo_check.frames_of(clip):
            picture, _ = clean_frame(frame)
            one = dict(zip(("hash", "thumb"), signature(picture)))
            hits = near(others, one)
            seen["frames"] += 1
            seen["closest_hash"] = min(seen["closest_hash"],
                                       int((others[0] != one["hash"]).sum(axis=1).min()))
            seen["best_correlation"] = max(seen["best_correlation"],
                                           float((others[1] @ one["thumb"]).max()))
            found = {items[i]["id"]: "hash" for i in np.flatnonzero(hits)}
            if index % DEMO_SIFT_EVERY == 0:
                seen["feature_frames"] += 1
                mine = scenes.features(picture)
                scores = pool.map(lambda theirs: scenes.agreeing(mine, theirs),
                                  features)
                for item, agree in zip(items, scores):
                    seen["most_features"] = max(seen["most_features"], agree)
                    if agree >= scenes.MIN_AGREE:
                        found[item["id"]] = "features"
            for image_id, method in found.items():
                matches.setdefault(image_id, set()).add(f"{clip.stem}:{method}")
                seen["matches"].add(image_id)
        if not seen["frames"]:
            raise PrepareError(f"No frames could be read from {clip.name}")
        figures[clip.stem] = seen
    return matches, figures


def apply_demo_check(items: list[dict], clip_dir: Path | None, list_path: Path):
    """Exclude matched images (with their groups). Returns (unchecked sources, figures).

    With clips the list is rewritten; without them the saved list is used, and a source
    counts as checked only if it holds exactly the images that were compared.
    """
    items = [i for i in items if i["split"] in SPLIT_NAMES]  # compare what will be used
    sources = sorted({i["source"] for i in items})
    prints = {s: demo_check.fingerprint([scenes.METHOD, *(i["md5"] for i in items
                                                        if i["source"] == s)])
              for s in sources}
    figures = {}
    if clip_dir is not None:
        matches, figures = match_clips(items, clip_dir)
        demo_check.save_list(list_path, prints, matches)
    checked, excluded = demo_check.load_list(list_path)
    unchecked = [s for s in sources if checked.get(s) != prints[s]]
    groups = {i["group"] for i in items if i["id"] in excluded}
    for item in items:
        if item["group"] in groups:
            item["split"] = "excluded_matches_demo_clip"
    return unchecked, figures


# ---------------------------------------------------------------- random boxes
def plan_random_boxes(items: list[dict]) -> float:
    """Give the standard box to images until polyp and normal, train and validation, all
    have it at the same rate. Test images are left as cleaned."""
    cells = [[i for i in items if i["split"] == split and (i["source"] == "kvasir") == polyp]
             for split in UPLOAD_SPLITS for polyp in (True, False)]
    cells = [c for c in cells if c]
    if not cells:
        return 0.0
    target = max([FINAL_BOXED_SHARE] + [np.mean([i["boxed"] for i in c]) for c in cells])
    rng = np.random.default_rng(SEED + 2)
    box = standard_box()
    for members in cells:
        needed = round(target * len(members)) - sum(i["boxed"] for i in members)
        candidates = [i for i in members if not i["boxed"]]
        for index in rng.permutation(len(candidates)):
            if needed <= 0:
                break
            item = candidates[index]
            if item["mask"]:
                image = read_image(item["path"])
                mask = clean_mask(item, clean_frame(image)[1], item["boxed"])
                if hidden_share(mask, box) > MAX_POLYP_HIDDEN:
                    continue
            item["random_boxes"].append(box)
            item["boxed"] = True
            needed -= 1
        if needed > 0:
            raise PrepareError(f"Could not place {needed} boxes without hiding polyps.")
    match_box_shapes(cells, rng)
    return float(target)


def match_box_shapes(cells: list[list[dict]], rng) -> None:
    """Give normal images oversized boxes as often, and as shaped, as polyp images."""
    for split in UPLOAD_SPLITS:
        polyps = [i for c in cells for i in c if i["split"] == split and i["source"] == "kvasir"]
        normals = [i for c in cells for i in c
                   if i["split"] == split and i["source"] != "kvasir"]
        shapes = [i["box_shape"] for i in polyps if i["box_shape"]]
        if not shapes or not normals:
            continue
        needed = (round(len(shapes) / len(polyps) * len(normals))
                  - sum(i["box_shape"] is not None for i in normals))
        free = [i for i in normals if not i["box_shape"]]
        free = [free[k] for k in rng.permutation(len(free))]
        free.sort(key=lambda i: not i["boxed"])  # keeps the share of boxed images
        picks = rng.permutation(len(shapes))
        for number, item in enumerate(free[: max(0, needed)]):
            item["box_shape"] = shapes[picks[number % len(shapes)]]
            item["random_boxes"].append(item["box_shape"])
            item["boxed"] = True


# ---------------------------------------------------------------- output
def load_mask(item: dict) -> np.ndarray:
    mask = read_image(item["mask"], cv2.IMREAD_GRAYSCALE) > MASK_THRESHOLD
    if item["scope_box"]:
        x, y, w, h = item["scope_box"]
        mask[y : y + h, x : x + w] = False
    return mask


def clean_output(out_dir: Path) -> None:
    """Remove earlier builds; refuse to touch a folder this script did not make."""
    if out_dir.exists() and any(out_dir.iterdir()) and not (out_dir / OUTPUT_MARKER).is_file():
        raise PrepareError(f"{out_dir} is not empty and was not made by this script.")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / OUTPUT_MARKER).touch()  # outside the upload folder
    for name in ("dataset", "local_test"):
        for tag in ("", "_INCOMPLETE"):
            shutil.rmtree(out_dir / f"{name}{tag}", ignore_errors=True)
            (out_dir / f"{name}{tag}.zip").unlink(missing_ok=True)
    for tag in ("", "_INCOMPLETE"):
        upload_zip(out_dir, tag).unlink(missing_ok=True)


def upload_zip(out_dir: Path, tag: str = "") -> Path:
    """The one file to upload: data/kaggle/polyp-dataset.zip for the default folders."""
    return out_dir.parent / "kaggle" / f"polyp-dataset{tag}.zip"


def write_item(item: dict, folder: Path) -> None:
    image_dir = folder / "images" / item["split"]
    label_dir = folder / "labels" / item["split"]
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    original = read_image(item["path"])
    if item["mask"] and original.shape[:2] != read_image(item["mask"]).shape[:2]:
        raise PrepareError(f"Image and mask sizes differ: {item['id']}")
    image, geometry = clean_frame(original)
    mask = clean_mask(item, geometry, not image[box_slices()].any()) if item["mask"] else None
    for x, y, w, h in item["random_boxes"]:
        image[y : y + h, x : x + w] = 0
        if mask is not None:
            mask[y : y + h, x : x + w] = False
    write_image(image_dir / f"{item['id']}.jpg", image)  # same settings for every image
    lines = mask_to_polygons(mask) if mask is not None else []
    if mask is not None and not lines:
        raise PrepareError(f"Polyp image ended up with no polygon: {item['id']}")
    (label_dir / f"{item['id']}.txt").write_text(
        "".join(line + "\n" for line in lines), encoding="ascii")
    item["polygons"] = len(lines)


def write_yaml(path: Path, name: str, entries: dict, missing: list[str]) -> None:
    """No 'path:' key: Ultralytics then resolves entries from the YAML's own folder."""
    lines = [f"# {name}"]
    if missing:
        lines.append(f"# INCOMPLETE DATASET. Missing: {', '.join(missing)}. "
                     "Do not report results from it.")
    lines += [f"{key}: {value}" for key, value in entries.items()]
    lines += ["names:", "  0: polyp"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_splits(items: list[dict], split_dir: Path, missing: list[str]) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_NAMES:
        ids = sorted(i["id"] for i in items if i["split"] == name)
        target = split_dir / f"{name}.txt"
        target.unlink(missing_ok=True)
        if ids:
            target.write_text("\n".join(ids) + "\n", encoding="utf-8")
    fields = ["id", "source", "class", "split", "group", "md5", "phash",
              "boxed", "scope_box", "random_boxes", "polygons", "polyp_lost"]
    with (split_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for item in sorted(items, key=lambda i: i["id"]):
            row = dict(item, phash=np.packbits(item["hash"]).tobytes().hex(),
                       boxed=int(item["boxed"]),
                       scope_box=json.dumps(item["scope_box"]),
                       random_boxes=json.dumps([[int(v) for v in b]
                                                for b in item["random_boxes"]]))
            writer.writerow(row)
    status = (f"INCOMPLETE. Missing: {', '.join(missing)}" if missing else "complete")
    (split_dir / "STATUS.txt").write_text(status + "\n", encoding="utf-8")


def check_splits(split_dir: Path, folders: list[Path], items: list[dict]) -> dict:
    """Re-read what was written; raise on any overlap. Returns the evidence."""
    with (split_dir / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        manifest = {row["id"]: row for row in csv.DictReader(handle)}
    splits = {p.stem: p.read_text(encoding="utf-8").split()
              for p in sorted(split_dir.glob("*.txt")) if p.name != "STATUS.txt"}
    on_disk: dict[str, list[str]] = {}
    for folder in folders:
        for split_folder in sorted((folder / "images").iterdir()):
            on_disk[split_folder.name] = sorted(p.stem for p in split_folder.iterdir())
    for name, ids in splits.items():
        if sorted(ids) != on_disk.get(name, []):
            raise PrepareError(f"Split list and image folder differ: {name}")
    if set(on_disk) != set(splits):
        raise PrepareError("Image folders without a split list.")

    names = list(splits)
    by_id = {item["id"]: item for item in items}
    results = {"files": {}, "counts": {}}
    for position, a in enumerate(names):
        for b in names[position + 1 :]:
            same_file = set(splits[a]) & set(splits[b])
            same_md5 = ({manifest[i]["md5"] for i in splits[a]}
                        & {manifest[i]["md5"] for i in splits[b]})
            same_group = ({manifest[i]["group"] for i in splits[a]}
                          & {manifest[i]["group"] for i in splits[b]})
            other = stack([by_id[i] for i in splits[b]])
            duplicates = sum(int(near(other, by_id[i]).sum()) for i in splits[a])
            closest = min(int((other[0] != by_id[i]["hash"]).sum(axis=1).min())
                          for i in splits[a])
            results["files"][f"{a} / {b}"] = {
                "shared_ids": len(same_file), "shared_md5": len(same_md5),
                "shared_groups": len(same_group), "near_duplicate_pairs": duplicates,
                "closest_hash_distance": closest}
            if same_file or same_md5 or same_group or duplicates:
                raise PrepareError(f"Overlap between {a} and {b}: {results['files']}")
    for name, ids in splits.items():
        counts: dict[str, int] = {}
        for i in ids:
            counts[manifest[i]["class"]] = counts.get(manifest[i]["class"], 0) + 1
        results["counts"][name] = counts
    return results


def check_upload(dataset: Path, archive: Path, local_test: Path, items: list[dict]) -> None:
    """Stop if the upload folder or zip holds anything but train and validation data."""
    allowed = {i["id"]: i for i in items if i["split"] in UPLOAD_SPLITS}
    held = [i for i in items if i["split"] not in UPLOAD_SPLITS]
    held_ids = {i["id"] for i in held}
    held_md5 = {i["md5"] for i in held if i["split"].startswith("test")}
    held_md5 |= {hashlib.md5(p.read_bytes()).hexdigest()
                 for p in local_test.rglob("images/*/*")}
    files = sorted(p.relative_to(dataset).as_posix() for p in dataset.rglob("*") if p.is_file())
    for name in files:
        parts = name.split("/")
        stem = Path(name).stem
        if stem.lower().startswith(("cvc_", "cvc-")):
            raise PrepareError(f"CVC file in the upload: {name}")
        if stem in held_ids:
            raise PrepareError(f"Test or excluded file in the upload: {name}")
        if name in ("polyp.yaml", "polyp_INCOMPLETE.yaml", "INCOMPLETE.txt", "CITATIONS.txt"):
            if "test" in (dataset / name).read_text(encoding="utf-8") and name.endswith("yaml"):
                raise PrepareError(f"{name} refers to test data.")
            continue
        item = allowed.get(stem)
        if (len(parts) != 3 or parts[0] not in ("images", "labels") or item is None
                or parts[1] != item["split"]
                or not stem.startswith(("kvasir_", "hyper_"))):
            raise PrepareError(f"Unexpected file in the upload: {name}")
        if parts[0] == "images":
            data = (dataset / name).read_bytes()
            if item["md5"] in held_md5 or hashlib.md5(data).hexdigest() in held_md5:
                raise PrepareError(f"A held-out image is in the upload: {name}")
    with zipfile.ZipFile(archive) as packed:
        if sorted(n for n in packed.namelist() if not n.endswith("/")) != files:
            raise PrepareError(f"{archive.name} differs from the checked folder.")


# ---------------------------------------------------------------- main
def read_excluded(path: Path) -> set[str]:
    """Image IDs listed as "ID<tab>reason"; lines starting with # are comments."""
    if not path.is_file():
        return set()
    return {line.split()[0] for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")}


def prepare(kvasir_dir: Path, hyper_dir: Path, out_dir: Path, split_dir: Path,
            allow_incomplete: bool = False, clip_dir: Path | None = None,
            demo_list: Path = DEMO_LIST, scene_cache: Path = SCENE_CACHE,
            excluded_list: Path = EXCLUDED_LIST) -> dict:
    for folder in (kvasir_dir, hyper_dir, clip_dir):
        if folder is not None:
            refuse_cvc(folder)
    negatives = find_negatives(hyper_dir)
    kvasir = find_kvasir(kvasir_dir)
    if not kvasir:
        raise PrepareError(f"Kvasir-SEG not found in {kvasir_dir}. Nothing can be built.")
    if clip_dir is not None and not demo_check.clips_in(clip_dir):
        raise PrepareError(f"No demo clips found in {clip_dir}")
    # Names only in the output files (they go to Kaggle); folders only in the error.
    missing = [] if negatives else ["HyperKvasir negatives"]
    if missing and not allow_incomplete:
        raise PrepareError(f"MISSING DATASET: HyperKvasir negatives ({hyper_dir}). Nothing "
                           "was written. Use --allow-incomplete for a marked partial build.")

    items = kvasir + negatives
    scan(items)
    by_eye = read_excluded(excluded_list)
    for item in items:
        if item["id"] in by_eye:
            item["split"] = "excluded_by_eye"
    split_polyps([i for i in kvasir if not i["split"]], scene_cache)
    split_negatives([i for i in negatives if not i["split"]], kvasir, scene_cache)
    unchecked, figures = apply_demo_check(items, clip_dir, demo_list)
    missing += [f"demo clip check of {name}" for name in unchecked]
    repeats = read_excluded(REPEATS_LIST)
    for item in items:
        if item["id"] in repeats and item["split"] in SPLIT_NAMES:
            item["split"] = "dropped_repeat"
    if missing and not allow_incomplete:
        raise PrepareError("MISSING: " + ", ".join(missing) + ". Run with --clips, or use "
                           "--allow-incomplete for a marked partial build.")
    target = plan_random_boxes(items)

    clean_output(out_dir)
    tag = "_INCOMPLETE" if missing else ""
    dataset = out_dir / f"dataset{tag}"  # the Kaggle upload
    local_test = out_dir / f"local_test{tag}"  # stays on this machine
    dataset.mkdir()
    local_test.mkdir()
    for item in items:
        if item["split"] in SPLIT_NAMES:
            write_item(item, dataset if item["split"] in UPLOAD_SPLITS else local_test)

    write_yaml(dataset / f"polyp{tag}.yaml", f"polyp{tag}",
               {"train": "images/train", "val": "images/val"}, missing)
    write_yaml(local_test / f"internal_test{tag}.yaml",
               f"INTERNAL test (same source as training){tag}",
               {"train": "images/test", "val": "images/test"}, missing)
    if missing:
        (dataset / "INCOMPLETE.txt").write_text("Missing: " + "; ".join(missing) + "\n",
                                                encoding="utf-8")
    for folder in (dataset, local_test):
        shutil.copyfile(DATA_DIR / "CITATIONS.txt", folder / "CITATIONS.txt")
    write_splits(items, split_dir, missing)
    evidence = check_splits(split_dir, [dataset, local_test], items)
    archive = upload_zip(out_dir, tag)
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.make_archive(str(archive.with_suffix("")), "zip", dataset)
    check_upload(dataset, archive, local_test, items)
    evidence.update(missing=missing, dataset=str(dataset), boxed_target=target,
                    items=items, clips=figures, zip=str(archive))
    return evidence


def report(result: dict) -> None:
    items = result["items"]
    if result["missing"]:
        print("\n*** INCOMPLETE DATASET. Missing: " + "; ".join(result["missing"]) + " ***")
    print(f"Upload folder {result['dataset']}\nUpload zip    {result['zip']}\n\nImages per split and class (from the files):")
    for name, counts in result["counts"].items():
        print(f"  {name:15s} {sum(counts.values()):5d}  {counts}")
    for reason in ("excluded_matches_demo_clip", "excluded_matches_polyp",
                   "unused_over_cap", "dropped_class", "dropped_repeat", "excluded_by_eye", "excluded_polyp_not_visible"):
        print(f"{reason}: {sum(i['split'] == reason for i in items)}")
    for name, seen in result["clips"].items():
        print(f"  clip {name}: {seen['frames']} frames ({seen['feature_frames']} with "
              f"features), closest hash {seen['closest_hash']}, best correlation "
              f"{seen['best_correlation']:.2f}, most agreeing features "
              f"{seen['most_features']}, matched images {len(seen['matches'])}")
    groups: dict[str, int] = {}
    for item in items:
        groups[item["group"]] = groups.get(item["group"], 0) + 1
    repeated = [n for n in groups.values() if n > 1]
    print(f"Near-duplicate groups: {len(repeated)} holding {sum(repeated)} images, "
          f"largest {max(groups.values())}")
    print("\nOverlap check (shared and near-duplicate counts must be 0):")
    for pair, values in result["files"].items():
        print(f"  {pair:30s} {values}")
    lost = sorted((i for i in items if i["polyp_lost"] != ""), key=lambda i: -i["polyp_lost"])
    print(f"Polyp area lost to cleaning: mean {np.mean([i['polyp_lost'] for i in lost]):.1%}, "
          f"over 10%: {sum(i['polyp_lost'] > 0.1 for i in lost)}, over 50%: "
          f"{sum(i['polyp_lost'] > 0.5 for i in lost)} of {len(lost)}")
    print(f"\nScope boxes found and blacked out: "
          f"{sum(i['scope_box'] is not None for i in items)}")
    print(f"Lower-left box target for training images: {result['boxed_target']:.0%}")
    for label, polyp in (("polyp", True), ("negative", False)):
        for split in ("train", "val"):
            group = [i for i in items
                     if i["split"] == split and (i["source"] == "kvasir") == polyp]
            if not group:
                print(f"  {label:8s} {split:5s}: no images")
                continue
            added = [b for i in group for b in i["random_boxes"]]
            print(f"  {label:8s} {split:5s}: lower-left boxed "
                  f"{np.mean([i['boxed'] for i in group]):.1%}, "
                  f"boxes added {len(added)}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kvasir", type=Path, default=DATA_DIR / "raw" / "kvasir-seg")
    parser.add_argument("--hyperkvasir", type=Path,
                        default=DATA_DIR / "raw" / "hyper-kvasir")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "processed")
    parser.add_argument("--splits", type=Path, default=DATA_DIR / "splits")
    parser.add_argument("--clips", type=Path, help="demo clips folder; rechecks them")
    parser.add_argument("--demo-list", type=Path, default=DEMO_LIST)
    parser.add_argument("--scene-cache", type=Path, default=SCENE_CACHE)
    parser.add_argument("--excluded", type=Path, default=EXCLUDED_LIST)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(argv)
    try:
        report(prepare(args.kvasir, args.hyperkvasir, args.out, args.splits,
                       args.allow_incomplete, args.clips, args.demo_list,
                       args.scene_cache, args.excluded))
    except (PrepareError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
