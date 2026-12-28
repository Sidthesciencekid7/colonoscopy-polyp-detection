"""Draw the labels of 20 random prepared images, with a fixed seed.

    python preview.py                      # newest dataset under processed/
    python preview.py --dataset DIR

Green: polyp polygon from the label file. Yellow: a black box added by prepare.py.
Negatives are included when the dataset has any; none are ever made up.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

DATA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA_DIR))

from prepare import SEED, read_image, write_image  # noqa: E402

COUNT = 20
NEGATIVES_SHOWN = 6  # when the dataset has negatives
BOXED_SHOWN = 6  # images with an added box, when there are any
TILE = (480, 400)


def choose(images: list[Path], manifest: dict) -> list[Path]:
    """A random sample that is sure to include negatives and added boxes."""
    order = [images[i] for i in np.random.default_rng(SEED).permutation(len(images))]
    chosen: list[Path] = []
    for wanted, test in (
        (NEGATIVES_SHOWN, lambda row: row["source"] == "hyperkvasir"),
        (BOXED_SHOWN, lambda row: row["random_boxes"] != "[]"),
    ):
        chosen += [p for p in order if p not in chosen and test(manifest[p.stem])][:wanted]
    chosen += [p for p in order if p not in chosen][: COUNT - len(chosen)]
    return chosen[:COUNT]


def draw(path: Path, label: Path, row: dict) -> np.ndarray:
    image = read_image(path)
    height, width = image.shape[:2]
    thickness = max(2, width // 250)
    lines = label.read_text(encoding="ascii").splitlines()
    for line in lines:
        points = np.array(line.split()[1:], float).reshape(-1, 2) * [width, height]
        cv2.polylines(image, [points.round().astype(np.int32)], True, (0, 255, 0), thickness)
    for x, y, w, h in json.loads(row["random_boxes"]):
        cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), (0, 255, 255), thickness)
    scale = min(TILE[0] / width, TILE[1] / height)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    tile = np.full((TILE[1] + 28, TILE[0], 3), 255, np.uint8)
    tile[28 : 28 + small.shape[0], : small.shape[1]] = small
    kind = f"{len(lines)} polygon(s)" if lines else f"NEGATIVE {row['class']}"
    cv2.putText(tile, f"{path.stem[:26]}  {row['split']}  {kind}", (4, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return tile


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    processed = DATA_DIR / "processed"
    found = sorted((p for p in processed.glob("dataset*") if p.is_dir()),
                   key=lambda p: p.stat().st_mtime)
    parser.add_argument("--dataset", type=Path, default=found[-1] if found else None)
    parser.add_argument("--splits", type=Path, default=DATA_DIR / "splits")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "previews")
    args = parser.parse_args(argv)
    if args.dataset is None or not (args.dataset / "images").is_dir():
        raise SystemExit("No prepared dataset found. Run prepare.py first.")
    with (args.splits / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        manifest = {row["id"]: row for row in csv.DictReader(handle)}
    images = sorted((args.dataset / "images").glob("*/*"))
    chosen = choose(images, manifest)

    tiles = []
    for path in chosen:
        label = args.dataset / "labels" / path.parent.name / f"{path.stem}.txt"
        tiles.append(draw(path, label, manifest[path.stem]))
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 255))
    gap = np.full((tiles[0].shape[0], 8, 3), 128, np.uint8)
    rows = [np.hstack([x for tile in tiles[i : i + 4] for x in (tile, gap)])
            for i in range(0, len(tiles), 4)]
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"preview_{args.dataset.name}.jpg"  # says INCOMPLETE when the dataset is
    write_image(args.out / name, np.vstack(rows))

    negatives = sum(manifest[p.stem]["source"] == "hyperkvasir" for p in chosen)
    boxed = sum(manifest[p.stem]["random_boxes"] != "[]" for p in chosen)
    print(f"{len(chosen)} images ({negatives} negatives, {boxed} with added boxes) "
          f"-> {args.out / name}")
    if not negatives:
        print("NOTE: this dataset has NO negative images, so none are shown.")


if __name__ == "__main__":
    main()
