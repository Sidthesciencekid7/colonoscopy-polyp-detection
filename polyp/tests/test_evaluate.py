"""Tests for evaluate.py on tiny synthetic data with a stub model. No medical data."""

import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import config
import evaluate
from conftest import write_clip
import pipeline
from errors import InvalidModelError, MissingModelError

SIZE = 100
# Square (20,20)-(60,60) as a YOLO label line.
SQUARE = "0 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\n"


def box(x0, y0, x1, y1):
    mask = np.zeros((SIZE, SIZE), bool)
    mask[y0:y1, x0:x1] = True
    return mask


# ---------------------------------------------------------------- metric maths
def test_dice_and_iou():
    a, b = box(0, 0, 10, 10), box(5, 0, 15, 10)  # 100 px each, 50 shared
    assert evaluate.dice(a, b) == 0.5
    assert evaluate.iou(a, b) == pytest.approx(50 / 150)
    assert evaluate.dice(a, box(0, 0, 0, 0)) == 0.0


def test_matching_is_one_to_one():
    truth = box(0, 0, 10, 10)
    assert len(evaluate.match_regions([truth], [truth, truth])) == 1
    assert evaluate.match_regions([truth], [box(0, 0, 10, 5)]) == {0: 0}  # IoU exactly 0.5
    assert evaluate.match_regions([truth], [box(0, 0, 10, 4)]) == {}


def test_matching_finds_the_most_pairs():
    first, second = box(0, 0, 10, 10), box(0, 10, 10, 20)
    both, only_first = box(0, 0, 10, 20), box(0, 0, 10, 10)  # both: IoU 0.5 with each
    assert len(evaluate.match_regions([first, second], [both, only_first])) == 2


def test_intervals():
    assert evaluate.wilson(8, 10) == pytest.approx([0.4902, 0.9433], abs=1e-4)
    assert evaluate.wilson(0, 0) is None
    assert evaluate.bootstrap_ci([0.7, 0.7, 0.7]) == pytest.approx([0.7, 0.7])


def test_calibration():
    result = evaluate.calibration([(0.95, True), (0.95, False), (0.55, True)])
    assert result["expected_calibration_error"] == pytest.approx((2 * 0.45 + 0.45) / 3)


def test_false_alarms():
    result = evaluate.summarise_normals([("cecum", 0), ("cecum", 3), ("ileum", 0)])
    assert result["false_alarms_per_100_images"] == pytest.approx(100 / 3)
    assert result["detections_per_100_images"] == pytest.approx(100)
    assert result["by_class"]["cecum"]["false_alarms_per_100_images"] == 50
    assert result["by_class"]["ileum"]["specificity"]["value"] == 1


def test_dataset_images_are_checked_not_cleaned_again(tmp_path, monkeypatch):
    """prepare.py writes cleaned pictures; evaluate must use them as they are."""
    monkeypatch.setattr(evaluate, "clean_frame", lambda frame: pytest.fail("cleaned twice"))
    cleaned = np.where(evaluate.FRAME_MASK[..., None], 120, 0).astype(np.uint8).repeat(3, axis=2)
    cv2.imwrite(str(tmp_path / "ok.jpg"), cleaned)
    assert evaluate.read_cleaned_image(tmp_path / "ok.jpg").shape == cleaned.shape
    for name, image in (("size", np.zeros((576, 720, 3), np.uint8)),
                        ("margins", np.full(cleaned.shape, 120, np.uint8))):
        cv2.imwrite(str(tmp_path / f"{name}.jpg"), image)
        with pytest.raises(evaluate.Refusal, match="not a cleaned picture"):
            evaluate.read_cleaned_image(tmp_path / f"{name}.jpg")


def test_cleaning_is_timed_on_clip_frames(tmp_path):
    assert evaluate.time_cleaning(None) == {"median_ms": None, "frames": 0}
    timed = evaluate.time_cleaning(write_clip(tmp_path / "c.avi", 5))
    assert timed["frames"] == 5 and timed["median_ms"] > 0


# ---------------------------------------------------------------- synthetic data and model
def make_data(root: Path) -> Path:
    test_dir = root / "processed" / "local_test"
    dataset_dir = root / "processed" / "dataset"
    splits = root / "splits"
    splits.mkdir(parents=True)
    rows = ["id,class,split,polygons"]
    # The stub model reads the grey level to decide what to return.
    items = {
        "test": [("kvasir_hit", "polyp", 10, SQUARE), ("kvasir_miss", "polyp", 20, SQUARE)],
        "test_negatives": [("hyper_cecum_a", "cecum", 30, ""),
                           ("hyper_ileum_b", "ileum", 40, "")],
        "train": [("kvasir_t", "polyp", 50, SQUARE), ("hyper_cecum_t", "cecum", 60, "")],
        "val": [("kvasir_v", "polyp", 10, SQUARE), ("hyper_cecum_v", "cecum", 30, ""),
                ("hyper_cecum_w", "cecum", 70, "")],
    }
    for split, members in items.items():
        folder = dataset_dir if split in ("train", "val") else test_dir
        images, labels = folder / "images" / split, folder / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for name, kind, grey, label in members:
            cv2.imwrite(str(images / f"{name}.png"), np.full((SIZE, SIZE, 3), grey, np.uint8))
            (labels / f"{name}.txt").write_text(label, encoding="ascii")
            rows.append(f"{name},{kind},{split},{len(label.splitlines())}")
        (splits / f"{split}.txt").write_text(
            "".join(f"{m[0]}\n" for m in members), encoding="utf-8")
    (splits / "manifest.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (splits / "STATUS.txt").write_text("complete\n", encoding="utf-8")
    (test_dir / "internal_test.yaml").write_text("train: images/test\n", encoding="utf-8")
    (dataset_dir / "polyp.yaml").write_text("train: images/train\n", encoding="utf-8")
    return root


class StubDetector:
    imgsz = 640
    backend = "stub"

    def __init__(self, path: Path):
        path.write_bytes(b"not a real model")
        self.path = path
        self.info = {"confidence_threshold": 0.35, "smoke_test": False,
                     "sizes": {"640": {"validation": {"mean_dice": 0.75}}}}
        self.thresholds = set()

    def predict(self, image_bgr, conf):
        self.thresholds.add(conf)
        grey = int(image_bgr[0, 0, 0])
        if grey == 10:  # exactly the labelled square (fillPoly includes the far edge)
            return [SimpleNamespace(box=None, conf=0.9, mask=box(20, 20, 61, 61))]
        if grey == 30:  # one false alarm
            return [SimpleNamespace(box=None, conf=0.6, mask=box(0, 0, 10, 10))]
        return []


def use_model(monkeypatch, load):
    monkeypatch.setitem(sys.modules, "detector", SimpleNamespace(load_detector=load))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Complete synthetic data and a good stub model; OUTPUTS_DIR is in tmp_path."""
    data = make_data(tmp_path / "data")
    monkeypatch.setattr(evaluate, "DATA_DIR", data)
    # The synthetic images are tiny; the cleaned-picture check has its own test.
    monkeypatch.setattr(evaluate, "read_cleaned_image", evaluate.read_image)
    model = StubDetector(tmp_path / "best.onnx")
    model.info["dataset"] = {"fingerprint": evaluate.fingerprint(evaluate.load_data(data))}
    use_model(monkeypatch, lambda: model)
    return SimpleNamespace(data=data, model=model, out=config.OUTPUTS_DIR / "evaluation")


# ---------------------------------------------------------------- end to end
def test_end_to_end(setup, tmp_path, monkeypatch, capsys):
    clips = config.OUTPUTS_DIR / "demo_clips"
    clips.mkdir(parents=True)
    (clips / "a.mp4").write_bytes(b"clip")
    other_run = config.OUTPUTS_DIR / "someone_elses_run"
    other_run.mkdir()
    outputs, run_dirs = config.OUTPUTS_DIR, []

    def fake_analyse(path, conf):
        run = config.OUTPUTS_DIR / "run"
        run.mkdir()
        run_dirs.append(run)
        return SimpleNamespace(stats={"processing_fps": 12.5, "frames": 50})

    monkeypatch.setattr(pipeline, "analyse", fake_analyse)
    assert evaluate.main([]) == 0

    assert config.OUTPUTS_DIR == outputs and other_run.is_dir()
    assert run_dirs[0].parent != outputs and not run_dirs[0].exists()
    metrics = json.loads((setup.out / "metrics.json").read_text(encoding="utf-8"))
    assert setup.model.thresholds == {0.35}
    assert metrics["test_polyp"]["mean_dice"]["value"] == pytest.approx(0.5)
    sensitivity = metrics["test_polyp"]["polyp_sensitivity"]
    assert (sensitivity["count"], sensitivity["n"]) == (1, 2)
    assert metrics["test_normal"]["false_alarms_per_100_images"] == 50
    assert metrics["test_normal"]["by_class"]["ileum"]["images_with_a_detection"] == 0
    validation = metrics["validation"]
    assert validation["local"]["mean_dice"]["value"] == 1.0
    assert validation["local"]["false_alarms_per_100"] == 50
    assert validation["notebook"]["mean_dice"] == 0.75
    assert metrics["image_counts"] == {"polyp": 2, "normal": 2}
    assert metrics["speed"]["full_pipeline"]["fps"] == 12.5
    assert metrics["speed"]["model_only"]["images"] == 4
    assert metrics["disclaimer"] == config.DISCLAIMER
    assert metrics["model"]["sha256"] == evaluate.sha256(setup.model.path)
    assert metrics["worst_cases"][0]["id"] == "kvasir_miss"
    assert (setup.out / "worst_1.jpg").is_file() and (setup.out / "worst_2.jpg").is_file()
    report = (setup.out / "report.txt").read_text(encoding="utf-8")
    assert "NOT external validation" in report and "not by patient" in report
    assert "target >= 0.80: met" in report and "mean Dice 0.750" in report


def test_pipeline_failure_is_reported_not_invented(setup, tmp_path, monkeypatch):
    def broken(path, conf):
        raise NotImplementedError("not built")

    monkeypatch.setattr(pipeline, "analyse", broken)
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"clip")
    assert evaluate.main(["--clip", str(clip)]) == 0
    metrics = json.loads((setup.out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["speed"]["full_pipeline"]["fps"] is None


def test_no_clip_means_not_measured(setup):
    assert evaluate.main([]) == 0
    assert "not measured" in (setup.out / "report.txt").read_text(encoding="utf-8")


# ---------------------------------------------------------------- refusals
def refused(setup, capsys, words):
    assert evaluate.main([]) == 1
    assert words in capsys.readouterr().err
    assert not config.OUTPUTS_DIR.exists()


@pytest.mark.parametrize("error", [MissingModelError("No model found."),
                                   InvalidModelError("Broken model.")])
def test_refuses_model_errors(setup, capsys, monkeypatch, error):
    def load():
        raise error

    use_model(monkeypatch, load)
    refused(setup, capsys, str(error))


@pytest.mark.parametrize("info, words", [
    ({}, "model_info.json is missing"),
    ({"smoke_test": False}, "confidence_threshold"),
    ({"smoke_test": False, "confidence_threshold": "0.4"}, "confidence_threshold"),
    ({"smoke_test": True, "confidence_threshold": 0.4}, "smoke"),
    ({"confidence_threshold": 0.4}, "smoke"),
])
def test_refuses_model_info(setup, capsys, info, words):
    setup.model.info = info
    refused(setup, capsys, words)


def edit(relative, text):
    return lambda data: (data / relative).write_text(text, encoding="utf-8")


def remove(relative):
    return lambda data: (data / relative).unlink()


@pytest.mark.parametrize("damage, words", [
    (edit("splits/STATUS.txt", "INCOMPLETE. Missing: x\n"), "not complete"),
    (edit("processed/local_test/internal_test.yaml", "# INCOMPLETE\n"), "INCOMPLETE"),
    (lambda data: (data / "processed/local_test_INCOMPLETE").mkdir(), "INCOMPLETE"),
    (lambda data: (data / "processed/local_test").rename(data / "gone"), "missing"),
    (remove("splits/manifest.csv"), "missing"),
    (remove("processed/local_test/images/test/kvasir_hit.png"), "1 missing"),
    (remove("processed/local_test/labels/test/kvasir_hit.txt"), "1 missing"),
    (edit("processed/local_test/labels/test/stray.txt", ""), "1 unexpected"),
    (edit("splits/test.txt", ""), "no polyp images"),
    (edit("splits/val.txt", ""), "Empty split 'val'"),
    (remove("processed/dataset/images/train/kvasir_t.png"), "1 missing"),
    (remove("processed/dataset/labels/val/kvasir_v.txt"), "1 missing"),
    (remove("processed/dataset/polyp.yaml"), "missing"),
    (edit("processed/dataset/INCOMPLETE.txt", "Missing: x"), "INCOMPLETE"),
    (edit("splits/test_negatives.txt", ""), "no normal images"),
    (edit("splits/test.txt", "kvasir_hit\n"), "disagree"),
    (edit("processed/local_test/labels/test/kvasir_hit.txt", ""), "does not fit"),
])
def test_refuses_bad_data(setup, capsys, damage, words):
    damage(setup.data)
    refused(setup, capsys, words)


@pytest.mark.parametrize("dataset, words", [
    (None, "no dataset fingerprint"),
    ({}, "no dataset fingerprint"),
    ({"fingerprint": "0" * 64}, "fingerprint differs"),
])
def test_refuses_other_training_data(setup, capsys, dataset, words):
    setup.model.info["dataset"] = dataset
    refused(setup, capsys, words)


def test_refuses_changed_training_image(setup, capsys):
    image = setup.data / "processed/dataset/images/train/kvasir_t.png"
    cv2.imwrite(str(image), np.zeros((SIZE, SIZE, 3), np.uint8))
    refused(setup, capsys, "fingerprint differs")


def test_fingerprint_matches_the_notebook(tmp_path):
    notebook = Path(__file__).resolve().parents[1] / "training" / "train.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = next("".join(c["source"]) for c in cells
                  if "def fingerprint(splits)" in "".join(c["source"]))
    function = next(n for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name == "fingerprint")
    namespace = {"hashlib": hashlib}
    exec(compile(ast.Module([function], []), "notebook", "exec"), namespace)

    records = {}
    for split in ("train", "val"):
        records[split] = []
        for name in ("a.jpg", "B.jpg", "a-b.jpg"):
            path = tmp_path / f"{split}_{name}"
            path.write_bytes(path.name.encode())
            records[split].append({"path": path, "md5": hashlib.md5(path.read_bytes()).hexdigest()})
    # The notebook's order, on Linux: by file name, capitals first.
    linux = {split: sorted(r, key=lambda x: x["path"].name) for split, r in records.items()}
    assert [r["path"].name for r in linux["val"]] == ["val_B.jpg", "val_a-b.jpg", "val_a.jpg"]
    assert evaluate.fingerprint(records) == namespace["fingerprint"](linux)


def test_refuses_missing_clip(setup, capsys, tmp_path):
    assert evaluate.main(["--clip", str(tmp_path / "none.mp4")]) == 1
    assert not config.OUTPUTS_DIR.exists()
