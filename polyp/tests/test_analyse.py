import dataclasses
import shutil
import subprocess

import cv2
import numpy as np
import pytest

import config
import pipeline
from conftest import write_clip


def test_contract(clip, stub_encoder):
    seen = []
    result = pipeline.analyse(clip, progress=seen.append, fake=True)

    assert [f.name for f in dataclasses.fields(result)] == ["video_path", "findings", "stats"]
    assert [f.name for f in dataclasses.fields(pipeline.Finding)] == [
        "id", "start_s", "end_s", "best_frame_s", "confidence", "snapshot_path",
    ]  # fmt: skip
    assert set(result.stats) == {"frames", "duration_s", "poor_quality_pct", "processing_fps"}
    assert result.stats["frames"] == 50
    assert result.stats["duration_s"] == pytest.approx(5.0)
    assert 0 < result.stats["poor_quality_pct"] < 100
    assert result.video_path.exists()
    assert not (result.video_path.parent / "intermediate.avi").exists()
    assert [f.id for f in result.findings] == [1, 2, 3]
    for f in result.findings:
        assert 0 <= f.start_s <= f.best_frame_s <= f.end_s <= result.stats["duration_s"]
        assert 0.6 <= f.confidence <= 0.9
        assert f.snapshot_path.parent == result.video_path.parent / "snapshots"
        assert f.snapshot_path.stat().st_size > 0
    assert seen[0] == 0 and seen[-1] == 1 and seen == sorted(seen)


@pytest.mark.parametrize("frames", [1, 2, 3])
def test_very_short_clip(tmp_path, stub_encoder, frames):
    result = pipeline.analyse(write_clip(tmp_path / "short.avi", frames), fake=True)
    duration = result.stats["duration_s"]
    assert result.findings
    for f in result.findings:
        assert 0 <= f.start_s <= f.best_frame_s <= f.end_s <= duration


def test_confidence_filter(clip, stub_encoder):
    assert len(pipeline.analyse(clip, conf=0.7, fake=True).findings) == 2
    none = pipeline.analyse(clip, conf=0.95, fake=True)
    assert none.findings == []
    assert list((none.video_path.parent / "snapshots").iterdir()) == []


def test_odd_frame_size_is_padded_to_even(clip, monkeypatch, stub_encoder):
    class OddCapture:
        def __init__(self, path):
            self.left = 4

        def isOpened(self):
            return True

        def get(self, prop):
            return 10.0

        def grab(self):
            self.left -= 1
            return self.left >= 0

        def read(self):
            return self.grab(), np.zeros((121, 161, 3), np.uint8)

        def release(self):
            pass

    real = cv2.VideoCapture  # the stub encoder still reads the intermediate with it
    monkeypatch.setattr(
        pipeline.cv2,
        "VideoCapture",
        lambda path: OddCapture(path) if path == str(clip) else real(path),
    )
    pipeline.analyse(clip, fake=True)
    assert stub_encoder.sizes[-1] == (162, 122)


def test_runs_use_separate_folders(clip, stub_encoder):
    first = pipeline.analyse(clip, fake=True)
    second = pipeline.analyse(clip, fake=True)
    assert first.video_path.parent != second.video_path.parent


def test_missing_model_comes_first(tmp_path, monkeypatch):
    monkeypatch.setenv(config.FFMPEG_ENV_VAR, "no-such-ffmpeg")
    with pytest.raises(pipeline.MissingModelError):
        pipeline.analyse(tmp_path / "no-such-video.mp4")


def test_invalid_model_is_refused_not_replaced_by_sample_output(tmp_path):
    config.MODEL_PATHS[0].write_bytes(b"x")
    with pytest.raises(pipeline.InvalidModelError):
        pipeline.analyse(tmp_path / "clip.mp4")
    assert not config.OUTPUTS_DIR.exists()


def test_unreadable_video(tmp_path, stub_encoder):
    bad = tmp_path / "bad.mp4"
    bad.write_text("not a video")
    with pytest.raises(pipeline.UnreadableVideoError):
        pipeline.analyse(bad, fake=True)


def test_missing_ffmpeg_leaves_no_output(clip, monkeypatch):
    monkeypatch.setenv(config.FFMPEG_ENV_VAR, "no-such-ffmpeg")
    with pytest.raises(pipeline.MissingFfmpegError):
        pipeline.analyse(clip, fake=True)
    assert not config.OUTPUTS_DIR.exists()  # failed before any work


def test_failure_removes_partial_output(clip, monkeypatch, stub_encoder):
    def fail(ffmpeg, source, output, fps, on_frames):
        assert source.exists()  # the intermediate is there when encoding starts
        output.write_bytes(b"partial")
        raise pipeline.EncodingError("boom")

    monkeypatch.setattr(pipeline, "encode_video", fail)
    with pytest.raises(pipeline.EncodingError):
        pipeline.analyse(clip, fake=True)
    assert list(config.OUTPUTS_DIR.iterdir()) == []


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
def test_real_encode(clip):
    seen = []
    result = pipeline.analyse(clip, fake=True, progress=seen.append)
    capture = cv2.VideoCapture(str(result.video_path))
    ok, frame = capture.read()
    capture.release()
    assert ok and frame.shape[:2] == (120, 160)
    if shutil.which("ffprobe"):
        pix_fmt = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,pix_fmt",
             "-of", "csv=p=0", str(result.video_path)], text=True
        ).strip()  # fmt: skip
        assert pix_fmt == "h264,yuv420p"
    assert seen == sorted(seen) and seen[-1] == 1
    data = result.video_path.read_bytes()
    assert data.index(b"moov") < data.index(b"mdat")  # faststart
    assert not (result.video_path.parent / "intermediate.avi").exists()
