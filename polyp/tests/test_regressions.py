"""One test per problem found in review. analyse() runs in a subprocess with a timeout,
so a hang fails the test instead of blocking the run."""

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import cv2
import pytest

import cleanup
import config
import pipeline
from conftest import write_clip
from report import build_report

POLYP = Path(__file__).resolve().parents[1]
needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg is not installed"
)


def ffmpeg(*args) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *map(str, args)], check=True, timeout=60)


def run_analyse(video: Path, outputs: Path, setup: str = "") -> dict:
    code = textwrap.dedent(f"""
        import json, sys
        from pathlib import Path
        sys.path.insert(0, {str(POLYP)!r})
        import config, pipeline
        config.OUTPUTS_DIR = Path({str(outputs)!r})
        {setup}
        try:
            r = pipeline.analyse({str(video)!r}, fake=True)
        except pipeline.UnreadableVideoError:
            print(json.dumps({{"unreadable": True}}))
        else:
            print(json.dumps({{
                "duration": r.stats["duration_s"], "frames": r.stats["frames"],
                "video": str(r.video_path),
                "partial": pipeline.partial_source_duration({str(video)!r}, r.stats["duration_s"]),
                "findings": [[f.start_s, f.best_frame_s, f.end_s] for f in r.findings],
            }}))
    """)
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_video_without_a_picture_size_is_refused_before_reading(tmp_path):
    # Stands in for an audio-only file where ffmpeg is not installed.
    setup = textwrap.dedent("""
        import time
        class NoPicture:
            def __init__(self, path): pass
            def isOpened(self): return True
            def get(self, prop): return 0.0
            def grab(self): time.sleep(3600)
            def release(self): pass
        pipeline.cv2.VideoCapture = NoPicture
        pipeline.find_ffmpeg = lambda: "stub"
    """).replace("\n", "\n        ")
    assert run_analyse(tmp_path / "a.mp4", tmp_path / "out", setup) == {"unreadable": True}


@needs_ffmpeg
def test_audio_only_file_is_unreadable_and_does_not_hang(tmp_path):
    audio = tmp_path / "audio.mp4"
    ffmpeg("-f", "lavfi", "-i", "sine=duration=2", "-c:a", "aac", audio)
    assert run_analyse(audio, tmp_path / "out") == {"unreadable": True}


@needs_ffmpeg
@pytest.mark.parametrize("name", ["cut.avi", "cut.mp4"])
def test_truncated_clip_is_reported_as_partial(tmp_path, name):
    full = write_clip(tmp_path / "full.avi", 100)  # 10 s
    if name.endswith(".mp4"):
        ffmpeg("-i", full, "-c:v", "libx264", "-movflags", "+faststart", tmp_path / "full.mp4")
        full = tmp_path / "full.mp4"
    cut = tmp_path / name
    cut.write_bytes(full.read_bytes()[: full.stat().st_size * 4 // 10])

    result = run_analyse(cut, tmp_path / "out")

    assert result["duration"] < 8
    assert result["partial"] == pytest.approx(10.0, abs=0.1)


@needs_ffmpeg
@pytest.mark.parametrize("name", ["long_audio.mp4", "long_audio.mkv", "trimmed.mp4"])
def test_complete_clips_are_not_reported_as_partial(tmp_path, name):
    source = tmp_path / "source.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc=size=160x120:rate=25:duration=6",
           "-f", "lavfi", "-i", "sine=duration=9", "-c:v", "libx264", "-c:a", "aac", source)  # fmt: skip
    clip = tmp_path / name
    if name == "trimmed.mp4":
        ffmpeg("-ss", "2.5", "-i", source, "-c", "copy", clip)
    else:
        ffmpeg("-i", source, "-c", "copy", clip)

    assert run_analyse(clip, tmp_path / "out")["partial"] is None


@needs_ffmpeg
def test_variable_frame_rate_keeps_the_source_timing(tmp_path):
    source = tmp_path / "vfr.mp4"
    # Brightness encodes time (25 levels per second). 25 fps for 3 s, then 5 fps to 9 s.
    ffmpeg("-f", "lavfi", "-i", "color=black:size=320x240:rate=25:duration=9",
           "-vf", "geq=lum='16+T*24':cb=128:cr=128,select='lt(t,3)+not(mod(n,5))'",
           "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", source)  # fmt: skip

    def brightness_over_time(path):
        capture = cv2.VideoCapture(str(path))
        samples = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            time_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            samples.append((time_s, float(frame[165:175, 300:310].mean())))
        capture.release()
        return samples

    def shown_at(samples, t):
        return [level for start, level in samples if start <= t + 1e-3][-1]

    result = run_analyse(source, tmp_path / "out")
    before, after = brightness_over_time(source), brightness_over_time(result["video"])

    assert result["duration"] == pytest.approx(9.0, abs=0.25)
    assert result["partial"] is None
    for t in (1.0, 2.9, 3.1, 5.0, 7.5, 8.7):
        assert shown_at(after, t) == pytest.approx(shown_at(before, t), abs=4), t
    for start, best, end in result["findings"]:
        assert 0 <= start <= best <= end <= result["duration"]
        assert shown_at(after, best) == pytest.approx(shown_at(before, best), abs=4)


@needs_ffmpeg
def test_cancel_during_encoding_stops_ffmpeg_and_removes_output(clip):
    class Cancel(Exception):
        pass

    def progress(value):
        if value > config.SAMPLE_STEPS[-1][2]:  # inside the encode step
            raise Cancel

    with pytest.raises(Cancel):
        pipeline.analyse(clip, fake=True, progress=progress)
    assert list(config.OUTPUTS_DIR.iterdir()) == []


def test_finished_run_has_no_in_progress_marker(clip, stub_encoder):
    result = pipeline.analyse(clip, fake=True)
    assert not (result.video_path.parent / cleanup.RUN_MARKER).exists()


def test_cleanup_removes_only_abandoned_folders_of_this_app(tmp_path):
    def folder(name, marker_text=None, marker=cleanup.UPLOAD_MARKER):
        path = tmp_path / name
        path.mkdir()
        (path / "clip.avi").write_bytes(b"x")
        if marker_text:
            (path / marker).write_text(marker_text)
        return path

    abandoned = folder(cleanup.UPLOAD_PREFIX + "dead", cleanup.MARKER)
    other_text = folder(cleanup.UPLOAD_PREFIX + "other", "something else")
    unmarked = folder(cleanup.UPLOAD_PREFIX + "unmarked")
    shiny = folder("fileupload-abc")
    live = cleanup.UploadStore(tmp_path)
    in_use = live.adopt(write_clip(tmp_path / "up.avi", 1))

    cleanup.UploadStore(tmp_path).remove_leftovers()

    assert not abandoned.exists()
    assert other_text.exists() and unmarked.exists() and shiny.exists() and in_use.exists()
    live.close()
    assert not in_use.parent.exists()


def test_folder_of_a_killed_process_is_removed(tmp_path):
    code = (
        f"import sys, os; sys.path.insert(0, {str(POLYP)!r}); import cleanup;"
        f"s = cleanup.UploadStore({str(tmp_path)!r});"
        f"open({str(tmp_path / 'c.avi')!r}, 'wb').close();"
        f"s.adopt({str(tmp_path / 'c.avi')!r}); os._exit(0)"  # no chance to tidy up
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)
    assert len(list(tmp_path.glob(cleanup.UPLOAD_PREFIX + "*"))) == 1

    cleanup.UploadStore(tmp_path).remove_leftovers()

    assert list(tmp_path.glob(cleanup.UPLOAD_PREFIX + "*")) == []


def test_upload_is_deleted_only_once_it_is_free(tmp_path):
    store = cleanup.UploadStore(tmp_path)
    path = store.adopt(write_clip(tmp_path / "up.avi", 1))
    store.hold(path)
    store.discard(path)
    assert path.exists()
    store.release(path)
    assert not path.exists()
    store.close()


def test_encoding_failure_is_logged(clip, monkeypatch, stub_encoder, caplog):
    import app

    def fail(*args):
        raise pipeline.EncodingError("ffmpeg said no")

    monkeypatch.setattr(pipeline, "encode_video", fail)
    run = app.Run(1, "clip.avi", 0.4, True)
    app.uploads.hold(clip)
    app.analyse_upload(run, clip)

    assert isinstance(run.error, pipeline.EncodingError)
    assert "ffmpeg said no" in caplog.text


def test_report_warns_about_partial_analysis_and_missing_snapshots(clip, stub_encoder):
    result = pipeline.analyse(clip, fake=True)
    assert "Only part of this video" not in build_report(result, 0.4, True)
    shutil.rmtree(result.video_path.parent)

    html = build_report(result, 0.4, True, declared_s=20.0)

    assert "Only part of this video was analysed: the first 00:05.0 of 00:20.0." in html
    assert html.count("Snapshot not available") == 3
