import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
import pipeline  # noqa: E402

FPS = 10.0


def write_clip(path: Path, frames: int, size=(160, 120)) -> Path:
    """A small synthetic clip (no medical data)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, size)
    assert writer.isOpened()
    for index in range(frames):
        frame = np.full((size[1], size[0], 3), 90, np.uint8)
        cv2.circle(frame, (20 + index % 100, 60), 15, (40, 80, 180), -1)
        writer.write(frame)
    writer.release()
    return path


class StubEncoder:
    """Stands in for ffmpeg, so tests run without it."""

    sizes: list = []

    def __call__(self, ffmpeg, source, output, fps, on_frames):
        capture = cv2.VideoCapture(str(source))
        ok, frame = capture.read()
        capture.release()
        assert ok
        StubEncoder.sizes.append((frame.shape[1], frame.shape[0]))
        on_frames(1)
        output.write_bytes(b"stub")


@pytest.fixture
def clip(tmp_path):
    return write_clip(tmp_path / "clip.avi", 50)


@pytest.fixture(autouse=True)
def isolated_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(config, "MODEL_PATHS", (tmp_path / "no_model.onnx",))


@pytest.fixture
def stub_encoder(monkeypatch):
    stub = StubEncoder()
    monkeypatch.setattr(pipeline, "find_ffmpeg", lambda: "stub-ffmpeg")
    monkeypatch.setattr(pipeline, "encode_video", stub)
    return stub
