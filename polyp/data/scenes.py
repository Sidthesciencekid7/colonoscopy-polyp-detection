"""Find dataset images of the same scene, so they can be kept in the same split.

Neither dataset has patient or video IDs, but many images are moments of one recording
seen from a slightly different position, which the perceptual hash misses. Two SIFT
settings are tried on every pair of cleaned pictures, and either one can link a pair: each
finds repeats the other misses.

MIN_AGREE was set on 2026-12-27: of 283,200 pairs that cannot share a scene (Kvasir polyp
against HyperKvasir normal), neither setting scored 7 or more on any, and sampled normal
pairs scoring exactly 7 were the same scene by eye.

It does not find two views of one patient that share no visible detail.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import demo_check
from scope_box import clean_frame

METHOD = "cleaned-two-setting-3"  # change it when the matching changes: saved lists expire
ZONE = (0.20, 0.02, 0.98, 0.98)  # of the cleaned picture; leaves out painted-over text
MIN_AGREE = 7
WIDE_SCALE = 0.625  # second setting: smaller picture, weaker features, wider zone
WIDE_FEATURES = 500


def _wide_features(picture: np.ndarray):
    small = cv2.resize(picture, None, fx=WIDE_SCALE, fy=WIDE_SCALE,
                       interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = cv2.erode((grey > 15).astype(np.uint8), np.ones((11, 11), np.uint8)) * 255
    height, width = grey.shape
    mask[: int(0.80 * height), : int(0.20 * width)] = 0  # where text was painted over
    detector = cv2.SIFT_create(nfeatures=WIDE_FEATURES, contrastThreshold=0.02)
    points, descriptors = detector.detectAndCompute(grey, mask)
    return (np.float32([p.pt for p in points]).reshape(-1, 2),
            None if descriptors is None else descriptors.astype(np.uint8))


def features(picture: np.ndarray):
    """Both feature sets of a cleaned picture."""
    return demo_check.packed_features(picture, ZONE), _wide_features(picture)


def agreeing(a, b) -> int:
    """The better score of the two settings (the second is skipped if the first links)."""
    first = demo_check.agreeing_features(a[0], b[0])
    if first >= MIN_AGREE:
        return first
    return max(first, demo_check.agreeing_features(a[1], b[1]))


def _features(path: Path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    return features(clean_frame(image)[0])


def find_pairs(paths: list[Path]) -> list[tuple[int, int, int]]:
    """(i, j, agreeing features) for every same-scene pair; every pair is compared."""
    workers = max(1, (os.cpu_count() or 2) - 4)
    threads = cv2.getNumThreads()
    with ThreadPoolExecutor(workers) as pool:
        found_in = list(pool.map(_features, paths))
        cv2.setNumThreads(1)  # the threads here are the parallelism
        try:
            def row(i):
                found = []
                for j in range(i + 1, len(found_in)):
                    agree = agreeing(found_in[i], found_in[j])
                    if agree >= MIN_AGREE:
                        found.append((i, j, agree))
                return found
            return [pair for pairs in pool.map(row, range(len(found_in))) for pair in pairs]
        finally:
            cv2.setNumThreads(threads)


def links(items: list[dict], cache: Path) -> list[tuple[str, str]]:
    """Same-scene pairs of image IDs, reusing the saved list if the images are the same.

    The cache holds one block per source: IDs and counts only, nothing from the pictures.
    """
    if not items:
        return []
    source = items[0]["source"]
    items = sorted(items, key=lambda i: i["id"])
    stamp = demo_check.fingerprint([METHOD, *(i["md5"] for i in items)])
    saved: dict[str, tuple[str, list[str]]] = {}
    if cache.is_file():
        current = None
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.startswith("# block "):
                current, digest = line.split()[2:4]
                saved[current] = (digest, [])
            elif current and line and not line.startswith("#"):
                saved[current][1].append(line)
    if source not in saved or saved[source][0] != stamp:
        found = find_pairs([i["path"] for i in items])
        saved[source] = (stamp, [f"{items[i]['id']} {items[j]['id']} {n}" for i, j, n in found])
        text = ["# Images showing the same scene (kept in one split). Written by prepare.py."]
        for name, (digest, rows) in sorted(saved.items()):
            text += [f"# block {name} {digest}", *rows]
        cache.write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    return [tuple(row.split()[:2]) for row in saved[source][1]]
