"""Model loading rules. No real model: the export metadata and Ultralytics are stubbed."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import config
import detector
from errors import InvalidModelError, MissingModelError

INFO = {
    "confidence_threshold": 0.35, "imgsz": 416, "class_names": ["polyp"],
    "nms_iou": 0.6, "max_det": 7, "smoke_test": False,
}
METADATA = {"task": "segment", "names": {0: "polyp"}, "imgsz": [416, 416]}


class Array:
    """Just enough of a torch tensor."""

    def __init__(self, data):
        self.data = np.asarray(data)

    def cpu(self):
        return self

    def numpy(self):
        return self.data


class StubYOLO:
    """Returns one polyp and one other object for every frame."""

    calls: list = []

    def __init__(self, path, task):
        pass

    def predict(self, image, **settings):
        StubYOLO.calls.append(settings)
        result = type("Result", (), {})()
        result.names = {0: "polyp", 1: "other"}
        result.masks = type("Masks", (), {})()
        result.masks.data = Array(np.ones((2, *image.shape[:2])))
        result.boxes = type("Boxes", (), {})()
        result.boxes.xyxy = Array([[1, 2, 3, 4], [5, 6, 7, 8]])
        result.boxes.conf = Array([0.9, 0.8])
        result.boxes.cls = Array([0, 1])
        return [result]


@pytest.fixture
def models(tmp_path, monkeypatch):
    """An empty models folder that config points at."""
    folder = tmp_path / "models"
    folder.mkdir()
    monkeypatch.setattr(config, "MODEL_PATHS", (folder / "best_openvino_model", folder / "best.onnx"))
    return folder


@pytest.fixture
def stub_model(models, monkeypatch):
    """A placeholder ONNX file whose metadata and predictions are stubbed."""
    (models / "best.onnx").write_bytes(b"placeholder")
    metadata = dict(METADATA)
    StubYOLO.calls = []
    monkeypatch.setattr(detector, "_read_export_metadata", lambda path: metadata)
    monkeypatch.setattr(detector, "_import_yolo", lambda: StubYOLO)
    monkeypatch.setitem(sys.modules, "onnxruntime", type("Ort", (), {"disable_telemetry_events": staticmethod(lambda: None)}))
    return metadata


def write_info(folder: Path, **changes):
    (folder / "model_info.json").write_text(json.dumps({**INFO, **changes}), encoding="utf-8")


def test_missing_model(models):
    with pytest.raises(MissingModelError, match="polyp/models.*best_openvino_model or best.onnx"):
        detector.load_detector()


def test_model_info_reading(models):
    assert detector.read_model_info() is None
    write_info(models)
    assert detector.read_model_info() == INFO
    assert detector.read_model_info(models) == INFO


@pytest.mark.parametrize("changes", [
    {"confidence_threshold": "0.4"}, {"confidence_threshold": 1.5}, {"imgsz": 0}, {"imgsz": 640.0},
    {"class_names": "polyp"}, {"nms_iou": 0}, {"max_det": True}, {"smoke_test": "no"},
])
def test_model_info_bad_values(models, changes):
    write_info(models, **changes)
    with pytest.raises(InvalidModelError, match=next(iter(changes))):
        detector.read_model_info()


@pytest.mark.parametrize("text", ["{not json", "[1, 2]"])
def test_model_info_unreadable(models, text):
    (models / "model_info.json").write_text(text, encoding="utf-8")
    with pytest.raises(InvalidModelError):
        detector.read_model_info()


@pytest.mark.parametrize("name", ["best.onnx", "best_openvino_model"])
def test_incomplete_files(models, name):
    if name.endswith(".onnx"):
        (models / name).write_bytes(b"")
    else:
        (models / name).mkdir()
    write_info(models)
    with pytest.raises(InvalidModelError, match="empty|incomplete"):
        detector.load_detector()


@pytest.mark.parametrize("change", [
    {"task": "detect"}, {"names": {0: "person"}}, {"names": {0: "polyp", 1: "other"}},
    {"names": None}, {"imgsz": [640, 640]},
])
def test_wrong_model_refused(models, stub_model, change):
    write_info(models)
    stub_model.update(change)
    with pytest.raises(InvalidModelError):
        detector.load_detector()


def test_model_info_class_names_refused(models, stub_model):
    write_info(models, class_names=["person"])
    with pytest.raises(InvalidModelError, match="polyp"):
        detector.load_detector()


def test_smoke_model(models, stub_model, monkeypatch):
    write_info(models, smoke_test=True)
    with pytest.raises(InvalidModelError, match="smoke"):
        detector.load_detector()
    monkeypatch.setattr(config, "ALLOW_SMOKE_MODEL", True)
    assert detector.load_detector().info["smoke_test"]


def test_load_and_predict(models, stub_model):
    write_info(models)
    loaded = detector.load_detector()
    assert (loaded.imgsz, loaded.backend, loaded.path) == (416, "onnxruntime", models / "best.onnx")

    found = loaded.predict(np.zeros((30, 40, 3), np.uint8), 0.35)
    assert len(found) == 1  # the other class is dropped
    assert found[0].box.tolist() == [1, 2, 3, 4]
    assert found[0].conf == 0.9
    assert found[0].mask.shape == (30, 40) and found[0].mask.dtype == bool
    assert StubYOLO.calls[-1] == {
        "imgsz": 416, "conf": 0.35, "iou": 0.6, "max_det": 7, "rect": False,
        "retina_masks": True, "device": "cpu", "verbose": False,
    }
    assert detector.load_detector()._model is not loaded._model


def test_model_without_model_info_is_refused(stub_model):
    with pytest.raises(InvalidModelError, match="model_info.json is missing.*Unzip the whole model"):
        detector.load_detector()
    assert not StubYOLO.calls


def test_defaults_for_values_model_info_leaves_out(models, stub_model):
    (models / "model_info.json").write_text("{}", encoding="utf-8")
    stub_model["imgsz"] = [320, 320]
    assert detector.load_detector().imgsz == 320
    assert StubYOLO.calls[-1]["iou"] == config.NMS_IOU
    assert StubYOLO.calls[-1]["max_det"] == config.MAX_DET


def test_failed_warm_up(models, stub_model, monkeypatch):
    write_info(models)
    def fail(self, image, **settings):
        raise RuntimeError("broken graph")

    monkeypatch.setattr(StubYOLO, "predict", fail)
    with pytest.raises(InvalidModelError, match="broken graph"):
        detector.load_detector()


def test_import_is_light():
    code = (
        "import sys, detector; detector.read_model_info(); "
        "assert not {'torch', 'ultralytics'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], cwd=Path(detector.__file__).parent, check=True)
