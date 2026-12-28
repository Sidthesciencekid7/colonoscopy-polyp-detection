"""Data preparation, on tiny synthetic images only (no medical data)."""

import csv
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

import prepare  # noqa: E402
import preview  # noqa: E402
import scope_box  # noqa: E402
from scope_box import black_out_scope_box, find_scope_box  # noqa: E402

WIDTH, HEIGHT = 240, 200
TEAL = (136, 163, 20)  # BGR colour of the scope box in the HyperKvasir paper's figure


def picture(seed: int) -> np.ndarray:
    """A smooth reddish random pattern, different for every seed."""
    rng = np.random.default_rng(seed)
    low = rng.integers(40, 120, (12, 12)).astype(np.float32)
    grey = cv2.resize(low, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC).clip(35, 130)
    return np.dstack([grey, grey + 20, grey + 100]).astype(np.uint8)


def save(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), image)


def polyp_mask() -> np.ndarray:
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.circle(mask, (150, 80), 30, 255, -1)
    return mask


def write_clip(path: Path, image: np.ndarray, frames: int = 3) -> None:
    """A tiny clip showing one image inside black margins, like a video frame."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = cv2.copyMakeBorder(image, 20, 20, 40, 40, cv2.BORDER_CONSTANT)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10,
                             (frame.shape[1], frame.shape[0]))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(frame)
    writer.release()


def make_data(root: Path, negatives: bool = True) -> dict:
    for i in range(20):
        # "cvc" inside a name, as some real Kvasir IDs have, must not trip the guard
        save(root / "kvasir/images" / f"k{i}cvc.jpg", picture(i))
        save(root / "kvasir/masks" / f"k{i}cvc.jpg", polyp_mask())
    save(root / "kvasir/images/copy.jpg", picture(0))  # a near-duplicate of k0cvc
    save(root / "kvasir/masks/copy.jpg", polyp_mask())
    write_clip(root / "clips/one.avi", picture(5))  # k5cvc appears in a demo clip
    if negatives:
        for number, name in enumerate(prepare.NEGATIVE_CLASSES):
            for i in range(10):
                image = picture(1000 + 100 * number + i)
                image[130:195, 10:80] = TEAL
                save(root / "hyper/lower-gi-tract" / name / f"n{i}.jpg", image)
    return {"kvasir_dir": root / "kvasir", "hyper_dir": root / "hyper",
            "out_dir": root / "out", "split_dir": root / "splits",
            "clip_dir": root / "clips", "demo_list": root / "demo_excluded.txt",
            "scene_cache": root / "scene_pairs.txt",
            "excluded_list": root / "excluded.txt"}


def read_split(folders: dict, name: str) -> list[str]:
    return (folders["split_dir"] / f"{name}.txt").read_text(encoding="utf-8").split()


def test_mask_to_polygons_one_per_region_without_specks():
    mask = np.zeros((100, 200), bool)
    mask[10:30, 20:60] = True
    mask[50:90, 100:180] = True
    mask[2, 2] = True  # speck
    lines = prepare.mask_to_polygons(mask)
    assert len(lines) == 2
    for line in lines:
        values = line.split()
        assert values[0] == "0" and len(values) >= 7
        assert all(0 <= float(v) <= 1 for v in values[1:])
    xs = [float(v) for v in lines[0].split()[1::2]] + [float(v) for v in lines[1].split()[1::2]]
    assert min(xs) == pytest.approx(0.1) and max(xs) == pytest.approx(179 / 200)


def test_scope_box_is_blacked_out_and_tissue_is_left_alone():
    image = picture(1)
    assert find_scope_box(image) is None
    image[130:195, 10:80] = TEAL
    cv2.line(image, (30, 140), (50, 190), (30, 30, 30), 2)  # the scope drawing
    cleaned, box = black_out_scope_box(image)
    assert box and cleaned[130:195, 10:80].max() == 0
    assert np.array_equal(cleaned[:100], image[:100])
    assert scope_box.has_black_box(cleaned)


def test_full_build_splits_do_not_overlap_and_only_train_val_are_packaged(tmp_path):
    partial = make_data(tmp_path / "a", negatives=False)
    prepare.prepare(**partial, allow_incomplete=True)
    full = make_data(tmp_path / "b")
    result = prepare.prepare(**full)

    for name in ("train", "val", "test"):
        polyps = [i for i in read_split(full, name) if not i.startswith("hyper_")]
        assert read_split(partial, name) == polyps  # adding negatives reshuffles nothing
    splits = [set(read_split(full, n)) for n in prepare.SPLIT_NAMES]
    everything = set().union(*splits)
    assert sum(len(s) for s in splits) == len(everything)
    for values in result["files"].values():
        assert not any(v for k, v in values.items() if k != "closest_hash_distance")
    assert "kvasir_k5cvc" not in everything  # it is in a demo clip
    for names in splits[:3]:
        assert ("kvasir_k0cvc" in names) == ("kvasir_copy" in names)

    dataset = Path(result["dataset"])
    assert sorted(p.name for p in dataset.iterdir()) == [
        "CITATIONS.txt", "images", "labels", "polyp.yaml"]
    assert sorted(p.name for p in (dataset / "images").iterdir()) == ["train", "val"]
    assert "test" not in (dataset / "polyp.yaml").read_text()
    packaged = {p.stem for p in dataset.glob("images/*/*")}
    assert packaged == splits[0] | splits[1]
    with zipfile.ZipFile(result["zip"]) as archive:
        files = [n for n in archive.namelist() if not n.endswith("/")]
    assert {Path(n).stem for n in files} == packaged | {"polyp", "CITATIONS"}
    held = {p.stem for p in (dataset.parent / "local_test").glob("images/*/*")}
    assert held == splits[2] | splits[3]

    assert Path(result["zip"]) == tmp_path / "b" / "kaggle" / "polyp-dataset.zip"
    negatives = list((dataset / "labels/train").glob("hyper_*.txt"))
    assert negatives and all(p.read_text() == "" for p in negatives)
    with (full["split_dir"] / "manifest.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for polyp in (True, False):
        boxed = [int(r["boxed"]) for r in rows
                 if r["split"] == "train" and (r["source"] == "kvasir") == polyp]
        assert np.mean(boxed) == 1.0  # every synthetic negative already has a scope box

    preview.main(["--dataset", str(dataset), "--splits", str(full["split_dir"]),
                  "--out", str(tmp_path / "previews")])
    assert (tmp_path / "previews/preview_dataset.jpg").is_file()

    # Without the clips the saved list gives the same result.
    before = {n: read_split(full, n) for n in prepare.SPLIT_NAMES}
    prepare.prepare(**dict(full, clip_dir=None))
    assert before == {n: read_split(full, n) for n in prepare.SPLIT_NAMES}


@pytest.mark.parametrize("planted", ["test", "test_negatives", "cvc"])
def test_upload_with_held_out_or_cvc_file_is_refused(tmp_path, planted):
    folders = make_data(tmp_path)
    result = prepare.prepare(**folders)
    dataset = Path(result["dataset"])
    local_test = dataset.parent / "local_test"
    if planted == "cvc":
        save(dataset / "images/train/cvc_1.png", picture(1))
    else:  # a held-out picture under an innocent training name
        source = next((local_test / "images" / planted).iterdir())
        target = next((dataset / "images/train").iterdir())
        target.write_bytes(source.read_bytes())
    with pytest.raises(prepare.PrepareError, match="upload"):
        prepare.check_upload(dataset, Path(result["zip"]), local_test, result["items"])


@pytest.mark.parametrize("layout", ["CVC-ClinicDB/a.png", "data/PNG/Ground Truth/1.png",
                                    "data/cvc_1.png"])
def test_cvc_folder_is_refused_as_input(tmp_path, layout):
    folders = make_data(tmp_path)
    save(tmp_path / "given" / layout, picture(1))
    for key in ("kvasir_dir", "hyper_dir", "clip_dir"):
        with pytest.raises(prepare.PrepareError, match="not approved"):
            prepare.prepare(**dict(folders, **{key: tmp_path / "given"}))
    assert not folders["out_dir"].exists()


def test_missing_data_or_clips_fails_and_partial_build_is_marked(tmp_path):
    folders = make_data(tmp_path, negatives=False)
    with pytest.raises(prepare.PrepareError, match="MISSING DATASET"):
        prepare.prepare(**folders)
    assert not folders["out_dir"].exists() and not folders["split_dir"].exists()

    result = prepare.prepare(**dict(folders, clip_dir=None), allow_incomplete=True)
    dataset = Path(result["dataset"])
    assert dataset.name == "dataset_INCOMPLETE"
    assert "demo clip check" in (dataset / "INCOMPLETE.txt").read_text()
    assert "INCOMPLETE DATASET" in (dataset / "polyp_INCOMPLETE.yaml").read_text()
    assert not (folders["out_dir"] / "dataset").exists()
    assert (folders["split_dir"] / "STATUS.txt").read_text().startswith("INCOMPLETE")

    full = make_data(tmp_path / "full")
    with pytest.raises(prepare.PrepareError, match="demo clip check"):
        prepare.prepare(**dict(full, clip_dir=None))
    with pytest.raises(prepare.PrepareError, match="No demo clips"):
        prepare.prepare(**dict(full, clip_dir=tmp_path / "nowhere"))


def test_polyp_folder_is_refused_as_negatives(tmp_path):
    with pytest.raises(prepare.PrepareError, match="polyp"):
        prepare.check_negative_classes({"extra": ("polyps",)})
    folder = tmp_path / "polyps"
    save(folder / "a.jpg", picture(1))
    with pytest.raises(prepare.PrepareError, match="polyp"):
        prepare.find_negatives(folder)


def test_polyp_images_renamed_into_a_negative_folder_are_refused(tmp_path):
    folders = make_data(tmp_path)
    for i in range(10):
        save(folders["hyper_dir"] / "lower-gi-tract/cecum" / f"n{i}.jpg", picture(i))
    with pytest.raises(prepare.PrepareError, match="match polyp images"):
        prepare.prepare(**folders)


def test_negative_classes_are_capped_and_the_rest_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "NEGATIVE_CLASS_CAP", 4)
    folders = make_data(tmp_path)
    result = prepare.prepare(**folders)
    used = [i for i in result["items"]
            if i["source"] == "hyperkvasir" and i["split"] in prepare.SPLIT_NAMES]
    for name in prepare.NEGATIVE_CLASSES:
        expected = 0 if name in prepare.DROPPED_CLASSES else 4
        assert sum(i["class"] == name for i in used) == expected
    unused = {i["id"] for i in result["items"] if i["split"] == "unused_over_cap"}
    assert len(unused) == 6 * len(prepare.NEGATIVE_CLASSES)
    written = {p.stem for p in folders["out_dir"].glob("*/images/*/*")}
    assert not written & unused


def textured(seed: int) -> np.ndarray:
    """Many small shapes, so there are local features to recognise a scene by."""
    rng = np.random.default_rng(seed)
    image = np.full((400, 480, 3), (60, 80, 170), np.uint8)
    for _ in range(350):
        centre = (int(rng.integers(0, 480)), int(rng.integers(0, 400)))
        colour = tuple(int(v) for v in rng.integers(30, 230, 3))
        cv2.circle(image, centre, int(rng.integers(3, 14)), colour, -1)
    return image


def test_two_views_of_one_scene_are_linked(tmp_path):
    scene = textured(1)
    for name, image in (("a", scene), ("b", cv2.resize(scene[40:360, 60:440], (480, 400))),
                        ("c", textured(2))):
        save(tmp_path / f"{name}.png", image)
    items = [{"id": n, "source": "kvasir", "md5": n, "path": tmp_path / f"{n}.png"}
             for n in "abc"]
    cache = tmp_path / "pairs.txt"
    assert prepare.scenes.links(items, cache) == [("a", "b")]
    (tmp_path / "b.png").unlink()  # the saved list is used: no image is read again
    assert prepare.scenes.links(items, cache) == [("a", "b")]


def test_cap_counts_each_image_in_its_own_class(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "NEGATIVE_CLASS_CAP", 8)
    folders = make_data(tmp_path)
    lower = folders["hyper_dir"] / "lower-gi-tract"
    for i in range(10):  # the same pictures filed under two classes
        (lower / "ileum" / f"n{i}.jpg").write_bytes((lower / "cecum" / f"n{i}.jpg").read_bytes())
    result = prepare.prepare(**folders)
    used = [i for i in result["items"]
            if i["source"] == "hyperkvasir" and i["split"] in prepare.SPLIT_NAMES]
    for name in prepare.NEGATIVE_CLASSES:
        expected = 0 if name in prepare.DROPPED_CLASSES else 8
        assert sum(i["class"] == name for i in used) == expected


def test_cleaned_frames_share_size_and_frame_and_map_back_to_the_original():
    frame = np.zeros((300, 420, 3), np.uint8)
    frame[20:280, 90:400] = textured(3)[:260, :310]
    cv2.putText(frame, "Drop", (2, 14), cv2.FONT_HERSHEY_PLAIN, 1.0, (255, 255, 255), 1)
    frame[200:270, 95:175] = TEAL
    before = frame.copy()
    cleaned, geometry = scope_box.clean_frame(frame)
    assert np.array_equal(frame, before)
    assert cleaned.shape == (scope_box.CLEAN_HEIGHT, scope_box.CLEAN_WIDTH, 3)
    assert cleaned[~scope_box.FRAME_MASK].max() == 0
    assert cleaned[scope_box.box_slices()].max() == 0
    assert (geometry.x, geometry.y, geometry.width, geometry.height) == (90, 20, 310, 260)
    assert np.array_equal(cleaned, scope_box.clean_frame(frame)[0])

    mask = np.zeros(frame.shape[:2], bool)
    mask[80:140, 220:300] = True  # inside the frame, away from the box
    back = scope_box.mask_to_source(scope_box.mask_to_clean(mask, geometry), geometry)
    assert back.shape == mask.shape
    assert (back & mask).sum() / (back | mask).sum() > 0.97
    ys, xs = np.nonzero(scope_box.mask_to_clean(mask, geometry))
    points = scope_box.points_to_source(np.c_[xs, ys], geometry)
    assert np.allclose(points.min(axis=0), (220, 80), atol=1)
    assert np.allclose(points.max(axis=0), (299, 139), atol=1)


def test_images_listed_as_excluded_and_dropped_classes(tmp_path):
    folders = make_data(tmp_path)
    folders["excluded_list"].write_text("# why\nhyper_cecum_n0\traised lesion\n")
    result = prepare.prepare(**folders)
    splits = {i["id"]: i["split"] for i in result["items"]}
    assert splits["hyper_cecum_n0"] == "excluded_by_eye"
    for name in prepare.SPLIT_NAMES:
        assert "hyper_cecum_n0" not in read_split(folders, name)
        assert not any("impacted-stool" in i for i in read_split(folders, name))
    assert {s for i, s in splits.items() if "impacted-stool" in i} == {"dropped_class"}


def test_text_in_the_processor_rows_is_painted_over_and_elsewhere_is_left():
    picture = np.full((scope_box.CLEAN_HEIGHT, scope_box.CLEAN_WIDTH, 3), (60, 80, 170), np.uint8)
    cv2.putText(picture, "01/02/2003", (8, 208), cv2.FONT_HERSHEY_PLAIN, 1.0, (255, 255, 255), 1)
    cv2.circle(picture, (400, 200), 4, (255, 255, 255), -1)  # a shine spot outside the rows
    mask = scope_box.text_pixels(picture)
    assert mask[190:215, 5:100].any()
    assert not mask[:, 200:].any()


def test_normals_get_oversized_boxes_as_often_as_polyps():
    shape = (0, 280, 300, 264)
    cells = [[{"split": split, "source": source, "boxed": True, "random_boxes": [],
               "box_shape": shape if source == "kvasir" and n < 2 else None}
              for n in range(10)]
             for split in prepare.UPLOAD_SPLITS for source in ("kvasir", "hyperkvasir")]
    prepare.match_box_shapes(cells, np.random.default_rng(0))
    for members in cells:
        assert sum(i["box_shape"] == shape for i in members) == 2
