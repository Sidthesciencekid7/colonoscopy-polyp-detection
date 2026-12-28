"""Find dataset images that show the same pictures or scenes as the demo clips.

Three measures: perceptual hash, pixel correlation (both as used between images) and
local features that agree on one shift, rotation and zoom (SIFT). Frames are cropped to
the field of view first. No check of pixels can rule out the same patient seen from
another view.
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np

VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv", ".mpg"}
SIFT_WIDTH = 480
SIFT_FEATURES = 600
SIFT_RATIO = 0.75
# This many agreeing features counts as the same scene. On Kvasir-SEG, resized, rotated
# and zoomed copies gave 35 or more and unrelated images at most 12. It does NOT reliably
# find another moment of the same scene: frames 1 s apart in one clip often fall below it.
SIFT_MIN_AGREE = 15
# Features are taken only here (fractions of the field of view): the burned-in text on
# the left and the frame edge would otherwise "match" between unrelated images.
SIFT_ZONE = (0.24, 0.03, 0.97, 0.97)  # left, top, right, bottom


def field_of_view(frame: np.ndarray) -> np.ndarray:
    """Crop to the largest lit region, ignoring text in the black margin."""
    lit = (frame.max(axis=2) > 30).astype(np.uint8)
    lit = cv2.morphologyEx(lit, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(lit)
    if count < 2:
        return frame
    x, y, w, h = stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])][:4]
    return frame[y : y + h, x : x + w]


def local_features(image: np.ndarray, zone_of=SIFT_ZONE):
    """(keypoint positions, descriptors) of an image already cut to its picture."""
    scale = SIFT_WIDTH / image.shape[1]
    grey = cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    height, width = grey.shape
    lit = cv2.erode((grey > 20).astype(np.uint8), np.ones((15, 15), np.uint8))
    zone = np.zeros_like(lit)
    x0, y0, x1, y1 = zone_of
    zone[int(y0 * height) : int(y1 * height), int(x0 * width) : int(x1 * width)] = 1
    grey = cv2.createCLAHE(2.0, (8, 8)).apply(grey)
    points, descriptors = cv2.SIFT_create(SIFT_FEATURES).detectAndCompute(grey, lit * zone * 255)
    return np.float32([p.pt for p in points]).reshape(-1, 2), descriptors


def agreeing_features(a, b) -> int:
    """How many feature matches fit one shift, rotation and zoom between two images."""
    if a[1] is None or b[1] is None or len(a[0]) < 4 or len(b[0]) < 4:
        return 0
    # Nearest and second nearest by matrix product: several times faster than BFMatcher.
    left, right = a[1].astype(np.float32), b[1].astype(np.float32)
    squared = ((left * left).sum(axis=1)[:, None] + (right * right).sum(axis=1)[None]
               - 2 * left @ right.T)
    best = squared.argmin(axis=1)
    rows = np.arange(len(left))
    first = squared[rows, best].copy()
    squared[rows, best] = np.inf
    good = first < SIFT_RATIO**2 * squared.min(axis=1)
    if good.sum() < 4:
        return 0
    source = a[0][good]
    target = b[0][best[good]]
    cv2.setRNGSeed(0)
    model, inliers = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=4)
    if model is None or not 0.5 <= float(np.hypot(*model[0, :2])) <= 2.0:
        return 0
    return int(len({tuple(p) for p in target[inliers.ravel() == 1]}))


def frames_of(clip: Path):
    video = cv2.VideoCapture(str(clip))
    if not video.isOpened():
        raise OSError(f"Cannot open clip: {clip.name}")
    index = 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        yield index, frame
        index += 1
    video.release()


def packed_features(image: np.ndarray, zone_of=SIFT_ZONE):
    """local_features with the descriptors stored as bytes (a quarter of the memory)."""
    points, descriptors = local_features(image, zone_of)
    return points, None if descriptors is None else descriptors.astype(np.uint8)


def clips_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)


def fingerprint(checksums) -> str:
    return hashlib.sha256("".join(sorted(checksums)).encode()).hexdigest()


def save_list(path: Path, checked: dict, matches: dict) -> None:
    """Image IDs only: no frames, no text from the pictures."""
    lines = ["# Images matching a demo clip, left out of every split.",
             "# Written by prepare.py --clips. Format: image ID, then clip:measure."]
    lines += [f"# checked {source} {digest}" for source, digest in sorted(checked.items())]
    lines += [f"{image} {','.join(sorted(why))}" for image, why in sorted(matches.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def load_list(path: Path) -> tuple[dict, set]:
    """({source: fingerprint of the images compared}, {excluded image IDs})."""
    checked, excluded = {}, set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts[:2] == ["#", "checked"] and len(parts) == 4:
                checked[parts[2]] = parts[3]
            elif parts and not line.startswith("#"):
                excluded.add(parts[0])
    return checked, excluded
