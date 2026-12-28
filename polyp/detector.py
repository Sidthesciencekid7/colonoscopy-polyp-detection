"""Load the exported polyp model and run it on one frame, on the CPU.

torch and ultralytics are imported only when a model is loaded.
"""

import ast
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config
from errors import InvalidModelError, MissingModelError

DEFAULT_IMGSZ = 640  # used only if neither model_info.json nor the export gives a size


@dataclass
class Detection:
    box: np.ndarray  # float xyxy in pixels of the input image, shape (4,)
    conf: float
    mask: np.ndarray  # bool, same height and width as the input image


def polyp_class_ids(names: dict) -> set[int]:
    """Ids of the classes that may be reported."""
    return {index for index, name in names.items() if name == config.CLASS_NAME}


def check_class_names(names) -> None:
    """Refuse any model whose classes are not exactly the polyp class."""
    values = list(names.values()) if isinstance(names, dict) else names
    if values != [config.CLASS_NAME]:
        shown = ", ".join(map(str, list(values or [])[:5])) or "none"
        raise InvalidModelError(
            f'This is not the polyp model: it must have exactly one class, "{config.CLASS_NAME}", '
            f"but it has {len(values or [])} (first ones: {shown})."
        )


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# What each model_info.json value must look like, when it is present.
_INFO_CHECKS = {
    "confidence_threshold": lambda v: _is_number(v) and 0 < v < 1,
    "imgsz": lambda v: _is_int(v) and 32 <= v <= 4096 and v % 32 == 0,
    "class_names": lambda v: isinstance(v, list) and bool(v) and all(isinstance(n, str) for n in v),
    "nms_iou": lambda v: _is_number(v) and 0 < v <= 1,
    "max_det": lambda v: _is_int(v) and v >= 1,
    "smoke_test": lambda v: isinstance(v, bool),
}


def read_model_info(models_dir: Path | None = None) -> dict | None:
    """The contents of model_info.json, or None if there is no such file."""
    folder = Path(models_dir) if models_dir is not None else config.MODEL_PATHS[0].parent
    path = folder / config.MODEL_INFO_NAME
    if not path.exists():
        return None
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise InvalidModelError(f"{path.name} cannot be read: {error}") from error
    if not isinstance(info, dict):
        raise InvalidModelError(f"{path.name} must contain a JSON object.")
    for key, is_valid in _INFO_CHECKS.items():
        if key in info and not is_valid(info[key]):
            raise InvalidModelError(f'{path.name} has an invalid value for "{key}": {info[key]!r}')
    return info


def _is_intel_cpu() -> bool:
    description = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")  # Linux leaves platform.processor() empty
    if cpuinfo.exists():
        description += cpuinfo.read_text(errors="ignore")
    return "GenuineIntel" in description


def _find_model() -> tuple[Path, str]:
    """The model file to use and its backend. Never returns a path that does not exist."""
    found = {}
    for path in map(Path, config.MODEL_PATHS):
        if path.exists():
            found["onnxruntime" if path.suffix.lower() == ".onnx" else "openvino"] = path
    if not found:
        raise MissingModelError(
            "No model found. Put the exported model in polyp/models "
            "(best_openvino_model or best.onnx)."
        )
    order = ("openvino", "onnxruntime") if _is_intel_cpu() else ("onnxruntime", "openvino")
    backend = next(name for name in order if name in found)
    return found[backend], backend


def _check_files(path: Path, backend: str) -> None:
    if backend == "openvino":
        xml = list(path.glob("*.xml"))
        if len(xml) != 1 or not xml[0].with_suffix(".bin").is_file():
            raise InvalidModelError(f"{path.name} is incomplete: it needs one .xml file and its .bin file.")
    elif not path.is_file() or path.stat().st_size == 0:
        raise InvalidModelError(f"{path.name} is empty or is not a file.")


def _import_yolo():
    """Import Ultralytics with downloads, package installs and usage reporting switched off."""
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"  # read when ultralytics is first imported
    os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
    from ultralytics import YOLO, settings

    if settings["sync"]:
        settings.update(sync=False)
    return YOLO


def _read_export_metadata(path: Path) -> dict:
    """Task, class names and image size stored by the export. Empty if there is none."""
    _import_yolo()
    from ultralytics.nn.backends.base import BaseBackend

    metadata = dict(BaseBackend.read_metadata(path) or {})
    for key in ("names", "imgsz"):
        if isinstance(metadata.get(key), str):  # ONNX stores every value as text
            metadata[key] = ast.literal_eval(metadata[key])
    return metadata


class Detector:
    def __init__(self) -> None:
        self.path, self.backend = _find_model()
        info = read_model_info(self.path.parent)
        if info is None:
            raise InvalidModelError(
                f"{config.MODEL_INFO_NAME} is missing beside the model. Unzip the whole model "
                "package (polyp_model.zip) into the polyp folder."
            )
        self.info = info
        if self.info.get("smoke_test") and not config.ALLOW_SMOKE_MODEL:
            raise InvalidModelError(
                "This is the smoke test model (a few epochs only). Train with FULL_RUN = True "
                "and put that export in polyp/models."
            )
        if "class_names" in self.info:
            check_class_names(self.info["class_names"])
        self._iou = self.info.get("nms_iou", config.NMS_IOU)
        self._max_det = self.info.get("max_det", config.MAX_DET)
        _check_files(self.path, self.backend)

        try:
            metadata = _read_export_metadata(self.path)
            if metadata.get("task") != "segment":
                raise InvalidModelError(
                    f"{self.path.name} is not a readable segmentation model export "
                    f"(task: {metadata.get('task', 'unknown')})."
                )
            check_class_names(metadata.get("names"))
            self.imgsz = self._choose_imgsz(metadata)
            self._model = _import_yolo()(str(self.path), task="segment")
            if self.backend == "onnxruntime":
                import onnxruntime

                onnxruntime.disable_telemetry_events()
            # Warm-up: a model that cannot run must fail now, not on the first video frame.
            self.predict(np.zeros((self.imgsz, self.imgsz, 3), np.uint8), self.info.get("confidence_threshold", config.DEFAULT_CONF))
        except InvalidModelError:
            raise
        except Exception as error:
            raise InvalidModelError(f"{self.path.name} could not be loaded: {error}") from error

    def _choose_imgsz(self, metadata: dict) -> int:
        exported = metadata.get("imgsz")
        if isinstance(exported, (list, tuple)):
            exported = max(exported)
        chosen = self.info.get("imgsz")
        if chosen and exported and chosen != exported:
            raise InvalidModelError(
                f"{config.MODEL_INFO_NAME} says imgsz {chosen}, but {self.path.name} was exported "
                f"at {exported}. Keep the files of one export together."
            )
        return int(chosen or exported or DEFAULT_IMGSZ)

    def predict(self, image_bgr, conf: float) -> list[Detection]:
        """Polyp detections in one BGR uint8 frame."""
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
            raise ValueError("predict() needs a height x width x 3 uint8 BGR image.")
        shape = image_bgr.shape[:2]
        try:
            # Same settings as predict_one in training/train.ipynb.
            result = self._model.predict(
                image_bgr, imgsz=self.imgsz, conf=conf, iou=self._iou, max_det=self._max_det,
                rect=False, retina_masks=True, device="cpu", verbose=False,
            )[0]
            wanted = polyp_class_ids(result.names)
            if result.masks is None:
                return []
            masks = result.masks.data.cpu().numpy() > 0.5
            if masks.shape[1:] != shape:
                raise InvalidModelError(f"Mask size {masks.shape[1:]} differs from image size {shape}.")
            boxes = result.boxes.xyxy.cpu().numpy().astype(float)
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
        except InvalidModelError:
            raise
        except Exception as error:
            raise InvalidModelError(f"{self.path.name} failed to run: {error}") from error
        return [
            Detection(box=box, conf=float(score), mask=mask)
            for box, score, mask, label in zip(boxes, scores, masks, classes)
            if label in wanted
        ]


def load_detector() -> Detector:
    """A new, independent detector for the model in config.MODEL_PATHS."""
    return Detector()
