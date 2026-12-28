"""The real analysis path with a stand-in detector (no model file, no medical data)."""

import threading

import cv2
import numpy as np
import pytest

import config
import detector
import pipeline
from conftest import write_clip
from data.scope_box import clean_frame

SIZE = (160, 120)


class StubDetector:
    """One steady region on the source frames for which `seen` is true."""

    def __init__(self, seen):
        self.seen = seen
        self.calls = []  # frames as the model received them
        self._processed = -1

    def predict(self, image, conf):
        self.calls.append(image.copy())
        self._processed += 1
        if not self.seen(self._processed):
            return []
        mask = np.zeros(image.shape[:2], bool)
        mask[30:70, 40:90] = True
        return [detector.Detection(np.array([40.0, 30.0, 90.0, 70.0]), 0.8, mask)]


@pytest.fixture
def stub(monkeypatch):
    made = []

    def use(seen):
        def load():
            made.append(StubDetector(seen))
            return made[-1]

        monkeypatch.setattr(detector, "load_detector", load)
        return made

    return use


@pytest.fixture
def drawn(monkeypatch):
    """Frame-by-frame record of the outlines drawn."""
    record = []
    encoded = []

    def draw_region(frame, contours, number):
        record.append(number)
        frame[40:64, 48:72] = (255, 0, 0)  # large enough to survive MJPEG

    def encode(ffmpeg, source, output, fps, on_frames):
        capture = cv2.VideoCapture(str(source))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            encoded.append(bool(frame[52, 60, 0] > 180 and frame[52, 60, 2] < 80))
        capture.release()
        output.write_bytes(b"stub")

    monkeypatch.setattr(pipeline.video, "draw_region", draw_region)
    monkeypatch.setattr(pipeline, "find_ffmpeg", lambda: "stub-ffmpeg")
    monkeypatch.setattr(pipeline, "encode_video", encode)
    return encoded


def test_confirmed_finding_outlined_only_where_detected(tmp_path, stub, drawn):
    clip = write_clip(tmp_path / "c.avi", 40, SIZE)
    # 20 processed frames; detected on processed frames 2..8 and 10, so not on 9.
    made = stub(lambda n: 2 <= n <= 8 or n == 10)
    seen = []
    result = pipeline.analyse(clip, progress=seen.append)

    assert len(made[0].calls) == 20  # every 2nd frame
    expected = [i for n in [*range(2, 9), 10] for i in (2 * n, 2 * n + 1)]
    assert [i for i, outlined in enumerate(drawn) if outlined] == expected
    [finding] = result.findings
    assert (finding.id, finding.confidence) == (1, pytest.approx(0.8))
    assert finding.start_s == pytest.approx(0.4)
    assert finding.end_s == pytest.approx(2.2)
    assert finding.start_s <= finding.best_frame_s <= finding.end_s
    assert finding.snapshot_path.stat().st_size > 0
    assert result.stats["frames"] == 40
    assert seen == sorted(seen) and seen[-1] == 1


def test_unconfirmed_track_is_neither_outlined_nor_listed(tmp_path, stub, drawn):
    stub(lambda n: n < 4)  # 4 hits, one short of 5 of 8
    result = pipeline.analyse(write_clip(tmp_path / "c.avi", 40, SIZE))
    assert result.findings == []
    assert not any(drawn)


def scope_box_clip(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, SIZE)
    frame = np.full((SIZE[1], SIZE[0], 3), 90, np.uint8)
    frame[70:110, 10:60] = (130, 163, 20)  # teal-green box, lower left
    for _ in range(20):
        writer.write(frame)
    writer.release()
    return path


def test_model_gets_the_cleaned_picture(tmp_path, stub, drawn):
    path = scope_box_clip(tmp_path / "box.avi")
    made = stub(lambda n: False)
    pipeline.analyse(path)
    ok, decoded = cv2.VideoCapture(str(path)).read()
    assert ok
    np.testing.assert_array_equal(made[0].calls[0], clean_frame(decoded)[0])


def test_output_shows_the_source_frame_with_the_green_box_blacked_out(tmp_path, stub, monkeypatch):
    stub(lambda n: False)
    shown = []

    def encode(ffmpeg, source, output, fps, on_frames):
        shown.append(cv2.VideoCapture(str(source)).read()[1])
        output.write_bytes(b"stub")

    monkeypatch.setattr(pipeline, "find_ffmpeg", lambda: "stub-ffmpeg")
    monkeypatch.setattr(pipeline, "encode_video", encode)
    # A warning would be drawn over the bottom of so small a frame.
    monkeypatch.setattr(pipeline.video, "quality_flags", lambda picture: [])
    pipeline.analyse(scope_box_clip(tmp_path / "box.avi"))
    [frame] = shown
    assert frame.shape == (SIZE[1], SIZE[0], 3)  # not the cropped, resized picture
    assert frame[90, 35].max() < 10  # the box
    for y, x in ((5, 5), (60, 80), (115, 155)):  # the rest is untouched, corners included
        assert abs(int(frame[y, x, 0]) - 90) < 6


class RedDetector:
    """Outlines whatever is pure red in the picture it is given."""

    def predict(self, image, conf):
        blue, green, red = (image[..., i].astype(int) for i in range(3))
        mask = (red > 150) & (green < 80) & (blue < 80)
        if not mask.any():
            return []
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        return [detector.Detection(np.array([x, y, x + w, y + h], float), 0.9, mask)]


@pytest.mark.parametrize("size", [(720, 576), (640, 480), (1920, 1080), (384, 288)])
@pytest.mark.parametrize("spot", [(0.5, 0.5), (0.3, 0.35), (0.72, 0.3), (0.7, 0.72)])
def test_outline_lands_on_the_source_frame(size, spot):
    width, height = size
    # A lit field of view with black margins, wider on the left, like a capture.
    left, top, right, bottom = (round(width * 0.2), round(height * 0.06),
                                round(width * 0.96), round(height * 0.95))
    frame = np.zeros((height, width, 3), np.uint8)
    frame[top:bottom, left:right] = 90
    centre = (round(left + spot[0] * (right - left)), round(top + spot[1] * (bottom - top)))
    truth = np.zeros((height, width), np.uint8)
    cv2.circle(truth, centre, height // 12, 1, -1)
    frame[truth > 0] = (0, 0, 220)

    cleaned, [(box, conf, contours)] = pipeline.detect_on_frame(RedDetector(), frame, 0.4)

    assert cleaned.shape[:2] != frame.shape[:2]
    outlined = np.zeros_like(truth)
    cv2.drawContours(outlined, contours, -1, 1, -1)
    assert (outlined & truth).sum() / (outlined | truth).sum() > 0.93
    x, y, w, h = cv2.boundingRect(truth)
    np.testing.assert_allclose(box, [x, y, x + w, y + h], atol=max(3, width / 250))
    assert conf == 0.9


def test_two_runs_at_once_do_not_share_tracks(tmp_path, stub, drawn):
    clip = write_clip(tmp_path / "c.avi", 40, SIZE)
    stub(lambda n: True)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(pipeline.analyse(clip))) for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [[f.id for f in r.findings] for r in results] == [[1], [1]]


@pytest.mark.parametrize("stop_at", [0.3, 0.75, 0.86])
def test_cancel_leaves_no_output(tmp_path, stub, drawn, stop_at):
    stub(lambda n: True)

    class Stop(Exception):
        pass

    def progress(value):
        if value >= stop_at:
            raise Stop

    with pytest.raises(Stop):
        pipeline.analyse(write_clip(tmp_path / "c.avi", 40, SIZE), progress=progress)
    assert not list((tmp_path / "outputs").glob("*"))


def test_slider_default_comes_from_model_info():
    import app

    assert app.default_confidence() == 0.4  # no model_info.json
    (config.MODEL_PATHS[0].parent / config.MODEL_INFO_NAME).write_text(
        '{"confidence_threshold": 0.35}', encoding="utf-8"
    )
    assert app.default_confidence() == 0.35
