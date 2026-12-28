"""Video analysis. No UI code here."""

import json
import math
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import cleanup
import config
import detector
import video
from data.scope_box import black_out_scope_box, clean_frame, mask_to_source, points_to_source
from errors import (
    AnalysisError,
    EncodingError,
    InvalidModelError,
    MissingFfmpegError,
    MissingModelError,
    UnreadableVideoError,
)


@dataclass
class Finding:
    id: int
    start_s: float
    end_s: float
    best_frame_s: float
    confidence: float  # max confidence across the track
    snapshot_path: Path


@dataclass
class AnalysisResult:
    video_path: Path  # browser-playable annotated H.264 MP4
    findings: list[Finding]
    stats: dict  # frames, duration_s, poor_quality_pct, processing_fps


def find_ffmpeg() -> str:
    override = os.environ.get(config.FFMPEG_ENV_VAR)
    found = shutil.which(override or "ffmpeg")
    if found:
        return found
    where = f"{config.FFMPEG_ENV_VAR}={override}" if override else "PATH"
    raise MissingFfmpegError(
        f"ffmpeg was not found ({where}). Install ffmpeg with libx264 and add it to PATH, "
        f"or set {config.FFMPEG_ENV_VAR} to the ffmpeg program. Then close and reopen "
        "the terminal and start the app again."
    )


def find_ffprobe() -> str | None:
    """ffprobe normally sits next to ffmpeg."""
    ffmpeg = Path(find_ffmpeg())
    beside = ffmpeg.with_name("ffprobe" + ffmpeg.suffix)
    return str(beside) if beside.is_file() else shutil.which("ffprobe")


def declared_duration(video_path) -> float | None:
    """How long the file itself says its video stream is, or None if it does not say."""
    try:
        ffprobe = find_ffprobe()
        if ffprobe is None:
            return None
        output = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-of", "json",
             "-show_entries",
             "format=format_name:stream=duration,nb_frames,avg_frame_rate:stream_tags=DURATION",
             str(video_path)],
            capture_output=True, check=True, timeout=30, stdin=subprocess.DEVNULL,
        ).stdout  # fmt: skip
        data = json.loads(output)
        stream = data["streams"][0]
        if "avi" in data["format"]["format_name"]:
            # For AVI ffprobe estimates the duration from the file size, so a cut-off
            # file looks complete. The header's frame count is the declared length.
            top, bottom = stream["avg_frame_rate"].split("/")
            seconds = int(stream["nb_frames"]) * int(bottom) / int(top)
        elif "duration" in stream:
            seconds = float(stream["duration"])
        else:  # Matroska and WebM: "HH:MM:SS.fraction"
            hours, minutes, rest = stream["tags"]["DURATION"].split(":")
            seconds = int(hours) * 3600 + int(minutes) * 60 + float(rest)
    except (OSError, subprocess.SubprocessError, MissingFfmpegError,
            ValueError, KeyError, IndexError, ZeroDivisionError):  # fmt: skip
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def partial_source_duration(video_path, analysed_s: float) -> float | None:
    """The declared length if noticeably less than that was analysed, else None."""
    declared = declared_duration(video_path)
    if declared is None or declared - analysed_s <= config.PARTIAL_TOLERANCE_S:
        return None
    return declared


def steps_for(fake: bool) -> tuple:
    return config.SAMPLE_STEPS if fake else config.REAL_STEPS


def step_index(value: float, fake: bool) -> int:
    """Index of the step in progress at this value; len(steps) once everything is done."""
    steps = steps_for(fake)
    if value >= 1:
        return len(steps)
    return max(i for i, (_, _, start) in enumerate(steps) if i == 0 or value >= start)


class _Steps:
    """Turns "this far through this step" into the overall 0..1 progress value."""

    def __init__(self, progress, fake: bool):
        steps = steps_for(fake)
        ends = [start for _, _, start in steps[1:]] + [1.0]
        self._ranges = {key: (start, end) for (key, _, start), end in zip(steps, ends)}
        self._progress = progress or (lambda _: None)
        self._value = 0.0

    def report(self, key: str, fraction: float = 0.0) -> None:
        start, end = self._ranges[key]
        value = start + min(max(fraction, 0.0), 1.0) * (end - start)
        self._value = max(self._value, value)  # never goes backwards
        self._progress(self._value)


def encode_video(ffmpeg: str, source: Path, output: Path, fps: float, on_frames) -> None:
    """Encode the intermediate video to a browser-playable MP4.

    on_frames receives the number of frames ffmpeg says it has written.
    """
    command = [
        ffmpeg, "-y", "-loglevel", "error", "-nostats", "-progress", "pipe:1",
        "-r", f"{fps:.6f}", "-i", str(source),
        "-an", "-c:v", "libx264", "-preset", config.FFMPEG_PRESET,
        # The MJPEG intermediate is full range; browsers expect limited-range yuv420p.
        "-vf", "scale=in_range=full:out_range=limited,format=yuv420p", "-color_range", "tv",
        "-movflags", "+faststart", str(output),
    ]  # fmt: skip
    # stderr goes to a file, so only stdout is a pipe and neither can stall ffmpeg.
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log
        )
        try:
            for line in process.stdout:
                key, _, value = line.decode(errors="replace").strip().partition("=")
                if key == "frame" and value.isdigit():
                    on_frames(int(value))
            returncode = process.wait()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdout.close()
        if returncode != 0:
            log.seek(0)
            detail = log.read().decode(errors="replace").strip()[-500:]
            raise EncodingError(f"ffmpeg could not write the video. {detail}")


def analyse(
    video_path,
    conf: float = config.DEFAULT_CONF,
    progress: Callable[[float], None] | None = None,
    fake: bool = False,
) -> AnalysisResult:
    steps = _Steps(progress, fake)
    if fake:
        return _analyse_sample(Path(video_path), conf, steps)
    return _analyse_model(Path(video_path), conf, steps)


def _probe(video_path: Path, on_fraction) -> tuple[list[float], float]:
    """Return (start time of every frame in seconds, nominal frames per second).

    No frame is kept, only its timestamp.
    """
    capture = cv2.VideoCapture(str(video_path))
    try:
        # A file with no video (audio only) "opens" with no size, and then a single
        # grab() never returns, so it has to be refused here.
        if not (
            capture.isOpened()
            and capture.get(cv2.CAP_PROP_FRAME_WIDTH) > 0
            and capture.get(cv2.CAP_PROP_FRAME_HEIGHT) > 0
        ):
            raise UnreadableVideoError(f"Could not open {video_path.name} as a video.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not (math.isfinite(fps) and 1 <= fps <= 240):
            fps = config.FALLBACK_FPS
        # The frame count in the file header is often wrong, so count the frames.
        # The header count is only used to move the progress bar.
        expected = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        times: list[float] = []
        first = 0.0
        while capture.grab():
            if len(times) >= config.MAX_FRAMES:
                raise UnreadableVideoError(f"{video_path.name} is too long to analyse.")
            stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not times:
                first = stamp if math.isfinite(stamp) else 0.0
                times.append(0.0)
            else:
                stamp -= first
                if not (math.isfinite(stamp) and stamp > times[-1]):
                    stamp = times[-1] + 1 / fps  # missing timestamp, e.g. last AVI frame
                times.append(stamp)
            on_fraction(min(len(times) / expected, 0.99) if expected > 0 else 0.0)
    finally:
        capture.release()
    if not times:
        raise UnreadableVideoError(f"{video_path.name} has no readable frames.")
    return times, fps


def _output_rate(times: list[float], fps: float) -> float:
    """Frame rate for the output video that keeps the source's timing.

    Constant-rate clips keep their own rate, one output frame per source frame.
    Variable-rate clips are resampled: frames are repeated to fill longer gaps.
    """
    if len(times) < 2:
        return fps
    rate = (len(times) - 1) / times[-1]
    if all(abs(t - i / rate) < 0.5 / rate for i, t in enumerate(times)):
        return rate
    smallest = min(later - earlier for earlier, later in zip(times, times[1:]))
    return min(1 / smallest, config.MAX_OUTPUT_FPS)


def _frame_range(item: dict, frames: int) -> range:
    """Frame indices covered by a fractional interval; never empty, never past the end."""
    first = min(int(item["start"] * frames), frames - 1)
    last = min(max(first, math.ceil(item["end"] * frames) - 1), frames - 1)
    return range(first, last + 1)


def _draw_text(frame: np.ndarray, text: str) -> None:
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(width / 800, 0.3)
    thickness = max(1, round(scale * 2))
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    if text_w > width - 8:  # shrink to fit narrow frames
        scale *= max(width - 8, 1) / text_w
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    y = height - baseline - 6  # along the bottom edge
    cv2.rectangle(frame, (0, y - text_h - 6), (text_w + 8, y + baseline + 4), (0, 0, 0), -1)
    cv2.putText(frame, text, (4, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _dashed_ellipse(frame, centre, axes, colour, thickness) -> None:
    for angle in range(0, 360, 30):
        cv2.ellipse(frame, centre, axes, 0, angle, angle + 20, colour, thickness, cv2.LINE_AA)


def _draw_outline(frame: np.ndarray, sample: dict, number: int, phase: float) -> None:
    height, width = frame.shape[:2]
    cx = int((sample["centre"][0] + 0.04 * math.sin(phase * math.tau)) * width)
    cy = int((sample["centre"][1] + 0.03 * math.cos(phase * math.tau)) * height)
    axes = (max(int(sample["radius"][0] * width), 2), max(int(sample["radius"][1] * height), 2))
    thickness = max(2, width // 250)
    # Dashed, and labelled SAMPLE, so it cannot pass for a detection.
    _dashed_ellipse(frame, (cx, cy), axes, (0, 0, 0), thickness + 2)
    _dashed_ellipse(frame, (cx, cy), axes, (0, 255, 255), thickness)
    origin = (max(cx - axes[0], 0), max(cy - axes[1] - 6, 12))
    for colour, weight in (((0, 0, 0), thickness + 2), ((0, 255, 255), thickness)):
        cv2.putText(
            frame, f"SAMPLE #{number}", origin, cv2.FONT_HERSHEY_SIMPLEX,
            max(width / 900, 0.4), colour, weight, cv2.LINE_AA,
        )  # fmt: skip


def _sample_stamp(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Build the overlay once: a yellow top banner and a large diagonal watermark.

    Returns (colour layer, opacity) to blend over every frame.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX

    def centred(layer, text, centre_y, max_width, max_height, colour, weight):
        (w, h), _ = cv2.getTextSize(text, font, 1.0, 2)
        scale = min(max_width / w, max_height / h)
        thickness = max(1, round(scale * weight))
        (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
        origin = ((layer.shape[1] - w) // 2, centre_y + h // 2)
        cv2.putText(layer, text, origin, font, scale, colour, thickness, cv2.LINE_AA)

    # Watermark: written level, then rotated along the frame diagonal.
    level = np.zeros((height, width), np.uint8)
    diagonal = math.hypot(width, height)
    centred(level, "SAMPLE DATA", height // 2, diagonal * 0.72, height * 0.25, 255, 4)
    matrix = cv2.getRotationMatrix2D(
        (width / 2, height / 2), math.degrees(math.atan2(height, width)), 1.0
    )
    mark = cv2.warpAffine(level, matrix, (width, height))
    edge = cv2.dilate(mark, np.ones((3, 3), np.uint8))

    colour = np.zeros((height, width, 3), np.uint8)
    colour[mark > 127] = (255, 255, 255)
    opacity = np.where(edge > 127, 0.45, 0.0).astype(np.float32)

    banner = max(int(height * 0.11), 14)
    colour[:banner] = (0, 230, 255)  # yellow in BGR
    opacity[:banner] = 1.0
    centred(colour, "SAMPLE DATA - NOT REAL FINDINGS", banner // 2,
            width * 0.94, banner * 0.55, (0, 0, 0), 2.5)  # fmt: skip
    return colour, opacity[..., None]


def _apply_stamp(frame: np.ndarray, stamp: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    colour, opacity = stamp
    return (frame * (1 - opacity) + colour * opacity).astype(np.uint8)


def _save_snapshot(path: Path, frame: np.ndarray) -> None:
    # cv2.imwrite fails silently on non-ASCII Windows paths, so write the bytes ourselves.
    ok, data = cv2.imencode(".jpg", frame)
    if not ok:
        raise EncodingError("Could not save a snapshot image.")
    path.write_bytes(data.tobytes())


def remove_abandoned_runs() -> None:
    """Delete run folders left half-written by an instance that was killed."""
    cleanup.remove_abandoned(config.OUTPUTS_DIR, "*", cleanup.RUN_MARKER)


def _new_run_dir() -> Path:
    name = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex}"
    run_dir = config.OUTPUTS_DIR / name
    (run_dir / "snapshots").mkdir(parents=True)
    return run_dir


@dataclass
class _Timing:
    """Where each source frame falls in the output video."""

    frames: int
    rate: float  # output frames per second
    slot: list[int]  # output frame where each source frame starts
    end_slot: list[int]  # output frame where it stops being shown


def _check_video(video_path: Path, steps: _Steps) -> tuple[str, _Timing]:
    steps.report("check")
    ffmpeg = find_ffmpeg()  # fail now, not after every frame has been processed
    times, fps = _probe(video_path, lambda fraction: steps.report("check", fraction))
    frames = len(times)
    rate = _output_rate(times, fps)
    # ends[i] is when source frame i stops being shown.
    ends = times[1:] + [times[-1] + (times[-1] - times[-2] if frames > 1 else 1 / fps)]
    slot = [round(t * rate) for t in times]
    end_slot = [max(round(t * rate), 1) for t in ends]
    if end_slot[-1] > config.MAX_FRAMES:
        raise UnreadableVideoError(f"{video_path.name} is too long to analyse.")
    return ffmpeg, _Timing(frames, rate, slot, end_slot)


def _render(
    video_path: Path,
    ffmpeg: str,
    timing: _Timing,
    frames: int,
    steps: _Steps,
    draw_step: str,
    draw: Callable[[int, np.ndarray], np.ndarray],
    snapshot_at: dict[int, int],
) -> tuple[Path, int, dict[int, Path]]:
    """Write the annotated video and the snapshots into a new run folder.

    draw(index, frame) returns the annotated frame. snapshot_at maps a finding number
    to the source frame to keep. Returns (video, frames written, snapshot files).
    """
    run_dir = _new_run_dir()
    marker = cleanup.Marker(run_dir, cleanup.RUN_MARKER)
    intermediate = run_dir / "intermediate.avi"
    output = run_dir / "annotated.mp4"
    writer = None
    capture = cv2.VideoCapture(str(video_path))
    try:
        kept: dict[int, np.ndarray] = {}  # finding number -> its one kept frame
        done = 0
        size = (0, 0)
        steps.report(draw_step)
        while done < frames:
            ok, frame = capture.read()
            if not ok:
                break
            if writer is None:
                height, width = frame.shape[:2]
                size = (width + width % 2, height + height % 2)  # yuv420p needs even sizes
                writer = cv2.VideoWriter(
                    str(intermediate), cv2.VideoWriter_fourcc(*"MJPG"), timing.rate, size
                )
                if not writer.isOpened():
                    raise EncodingError("Could not create the temporary video file.")
            frame = cv2.copyMakeBorder(
                frame,
                0, max(size[1] - frame.shape[0], 0),
                0, max(size[0] - frame.shape[1], 0),
                cv2.BORDER_REPLICATE,
            )[: size[1], : size[0]]  # fmt: skip
            frame = draw(done, frame)
            for number, index in snapshot_at.items():
                if done == index:
                    kept[number] = frame
            for _ in range(timing.end_slot[done] - timing.slot[done]):
                writer.write(frame)
            done += 1
            steps.report(draw_step, done / frames)

        if writer is None:
            raise UnreadableVideoError(f"{video_path.name} has no readable frames.")
        writer.release()

        steps.report("snapshots")
        snapshots: dict[int, Path] = {}
        for number, image in sorted(kept.items()):
            path = run_dir / "snapshots" / f"finding_{number}.jpg"
            _save_snapshot(path, image)
            snapshots[number] = path
            steps.report("snapshots", len(snapshots) / len(kept))

        steps.report("encode")
        # If decoding stopped early, keep every time inside the video that was written.
        written = timing.end_slot[done - 1]
        # Stay below 100% until ffmpeg has finished and exited successfully.
        encode_video(
            ffmpeg, intermediate, output, timing.rate,
            lambda count: steps.report("encode", min(count / written, 0.99)),
        )  # fmt: skip
        intermediate.unlink()
    except BaseException:
        if writer is not None:
            writer.release()
        marker.release()
        shutil.rmtree(run_dir, ignore_errors=True)  # includes the intermediate
        raise
    finally:
        capture.release()

    marker.release()
    return output, done, snapshots


def _result(
    output: Path,
    findings: list[Finding],
    timing: _Timing,
    done: int,
    poor_frames: int,
    started: float,
    steps: _Steps,
) -> AnalysisResult:
    steps.report("encode", 1.0)
    return AnalysisResult(
        video_path=output,
        findings=findings,
        stats={
            "frames": done,
            "duration_s": timing.end_slot[done - 1] / timing.rate,
            "poor_quality_pct": 100 * poor_frames / done,
            "processing_fps": done / max(time.perf_counter() - started, 1e-9),
        },
    )


def _finding(
    number: int, first: int, last: int, best: int, confidence: float,
    snapshot: Path, timing: _Timing,
) -> Finding:  # fmt: skip
    """A finding from source frame numbers."""
    return Finding(
        id=number,
        start_s=timing.slot[first] / timing.rate,
        end_s=timing.end_slot[last] / timing.rate,
        # mid-frame, so seeking lands on it
        best_frame_s=(timing.slot[best] + 0.5) / timing.rate,
        confidence=confidence,
        snapshot_path=snapshot,
    )


# ---------------------------------------------------------------- the model
@dataclass
class _Hit:
    """One detection of one track on a processed frame. Holds outlines, not images."""

    frame: int
    conf: float
    contours: list[np.ndarray]
    sharpness: float


@dataclass
class _Scan:
    """What the model pass over the video found."""

    frames: int  # frames decoded
    tracks: dict[int, list[_Hit]]
    quality: list[list[str]]  # warnings, one entry per processed frame


def detect_on_frame(model: detector.Detector, frame: np.ndarray, conf: float):
    """Run the model on the cleaned picture of one source frame.

    The model sees what it was trained on: clean_frame's picture. Returns that picture and,
    for each detection, (box, confidence, outlines) in SOURCE frame pixels, so tracking and
    drawing do not move when the crop changes from one frame to the next.
    """
    cleaned, geometry = clean_frame(frame)
    found = []
    for hit in model.predict(cleaned, conf):
        # Box corners are pixel edges; points_to_source takes pixel centres.
        box = points_to_source(np.reshape(hit.box, (2, 2)) - 0.5, geometry) + 0.5
        mask = mask_to_source(hit.mask, geometry)
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        found.append((box.reshape(4), hit.conf, list(contours)))
    return cleaned, found


def _scan_video(
    video_path: Path, conf: float, model: detector.Detector, frames: int, steps: _Steps
) -> _Scan:
    """Run the model on every Nth frame and track what it finds."""
    tracker = video.Tracker(conf)  # new for every video, shared with no other run
    tracks: dict[int, list[_Hit]] = {}
    quality: list[list[str]] = []
    done = 0
    capture = cv2.VideoCapture(str(video_path))
    try:
        steps.report("frames")
        while done < frames:
            ok, frame = capture.read()
            if not ok:
                break
            if done % config.FRAME_STRIDE == 0:
                cleaned, detections = detect_on_frame(model, frame, conf)
                boxes = np.array([box for box, _, _ in detections]).reshape(-1, 4)
                ids = tracker.update(boxes, np.array([score for _, score, _ in detections]))
                # Measured on the cleaned picture: overlay text and boxes are covered
                # there, so they can neither raise nor hide a warning.
                quality.append(video.quality_flags(cleaned))
                sharpness = video.sharpness(cleaned) if detections else 0.0
                for (_, score, contours), track in zip(detections, ids):
                    if track is not None and contours:
                        hit = _Hit(done, score, contours, sharpness)
                        tracks.setdefault(track, []).append(hit)
            done += 1
            steps.report("frames", done / frames)
    finally:
        capture.release()
    if not done:
        raise UnreadableVideoError(f"{video_path.name} has no readable frames.")
    return _Scan(done, tracks, quality)


def _best_hit(hits: list[_Hit]) -> _Hit:
    """The sharpest frame whose confidence is near the track's maximum."""
    floor = max(h.conf for h in hits) - config.SNAPSHOT_CONF_MARGIN
    return max((h for h in hits if h.conf >= floor), key=lambda h: h.sharpness)


def _analyse_model(video_path: Path, conf: float, steps: _Steps) -> AnalysisResult:
    started = time.perf_counter()
    steps.report("load_model")
    model = detector.load_detector()  # first, so a missing model is reported as that
    ffmpeg, timing = _check_video(video_path, steps)
    scan = _scan_video(video_path, conf, model, timing.frames, steps)
    stride = config.FRAME_STRIDE

    steps.report("confirm")
    # Only confirmed tracks are ever shown, numbered in order of first appearance.
    confirmed = sorted(
        (
            hits
            for hits in scan.tracks.values()
            if video.confirmed(h.frame // stride for h in hits)
        ),
        key=lambda hits: hits[0].frame,
    )
    # Outlines per processed frame. Only real detections: nothing is predicted or filled in.
    outlines: dict[int, list[tuple[int, list[np.ndarray]]]] = {}
    for number, hits in enumerate(confirmed, start=1):
        for hit in hits:
            outlines.setdefault(hit.frame, []).append((number, hit.contours))
    best = {number: _best_hit(hits) for number, hits in enumerate(confirmed, start=1)}
    poor_frames = 0

    def draw(index: int, frame: np.ndarray) -> np.ndarray:
        nonlocal poor_frames
        processed = index - index % stride  # skipped frames reuse the last overlay
        frame = black_out_scope_box(frame)[0]  # shown: the source frame without the green box
        for number, contours in outlines.get(processed, []):
            video.draw_region(frame, contours, number)
        flags = scan.quality[processed // stride]
        if flags:
            poor_frames += 1
            video.draw_quality_warning(frame, flags)
        return frame

    output, done, snapshots = _render(
        video_path, ffmpeg, timing, scan.frames, steps, "draw", draw,
        {number: hit.frame for number, hit in best.items()},
    )  # fmt: skip
    findings = [
        _finding(
            number,
            first=hits[0].frame,
            last=min(hits[-1].frame + stride, done) - 1,
            best=best[number].frame,
            confidence=max(h.conf for h in hits),
            snapshot=snapshots[number],
            timing=timing,
        )
        for number, hits in enumerate(confirmed, start=1)
        if number in snapshots
    ]
    return _result(output, findings, timing, done, poor_frames, started, steps)


# ---------------------------------------------------------------- sample mode
def _analyse_sample(video_path: Path, conf: float, steps: _Steps) -> AnalysisResult:
    started = time.perf_counter()
    ffmpeg, timing = _check_video(video_path, steps)
    frames = timing.frames
    shown = [s for s in config.SAMPLE_FINDINGS if s["confidence"] >= conf]
    ranges = [_frame_range(s, frames) for s in shown]
    best_frames = [(span.start + span.stop - 1) // 2 for span in ranges]
    quality = [(_frame_range(q, frames), q["text"]) for q in config.SAMPLE_QUALITY]
    poor_frames = 0
    stamp = None

    def draw(index: int, frame: np.ndarray) -> np.ndarray:
        nonlocal poor_frames, stamp
        for number, (sample, span) in enumerate(zip(shown, ranges), start=1):
            if index in span:
                _draw_outline(frame, sample, number, (index - span.start) / len(span))
        warnings = [text for span, text in quality if index in span]
        if warnings:
            poor_frames += 1
            _draw_text(frame, " / ".join(warnings))
        if stamp is None:
            stamp = _sample_stamp(frame.shape[1], frame.shape[0])
        return _apply_stamp(frame, stamp)

    output, done, snapshots = _render(
        video_path, ffmpeg, timing, frames, steps, "frames", draw,
        dict(enumerate(best_frames, start=1)),
    )  # fmt: skip
    findings = [
        _finding(
            number,
            first=ranges[number - 1].start,
            last=min(ranges[number - 1].stop, done) - 1,
            best=best_frames[number - 1],
            confidence=shown[number - 1]["confidence"],
            snapshot=snapshot,
            timing=timing,
        )
        for number, snapshot in snapshots.items()
    ]
    return _result(output, findings, timing, done, poor_frames, started, steps)
