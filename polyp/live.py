"""Real-time view of a video file in an OpenCV window.

Run from the repository root:
    python polyp/live.py VIDEO

Press Q or Esc, or close the window, to quit. Nothing is recorded or saved.

The model, tracker, 5-of-8 rule, frame cleaning and quality warnings are the same
functions the app uses. Unlike the app, this view cannot look ahead: a region is outlined
only from the moment it has been seen often enough, not from its first appearance.
"""

import argparse
import math
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import config
import detector
import pipeline
import video
from data.scope_box import black_out_scope_box
from errors import AnalysisError, UnreadableVideoError
from report import partial_warning

WINDOW = "Polyp review: research prototype"
NOTICE = "Research prototype. Not a diagnostic tool."
CLOSE_KEYS = (27, ord("q"), ord("Q"))  # 27 is Esc
MIN_VIEW_WIDTH, MAX_VIEW_WIDTH = 720, 1280  # the video is scaled into this range
MAX_WINDOW_HEIGHT = 700  # first size of the window; it can be resized
FPS_PERIOD_S = 2.0  # the shown rate is measured over the last few seconds


# ---------------------------------------------------------------- frame sources
class FileFrames:
    """Frames of a video file at the file's own speed. Late frames are dropped."""

    def __init__(self, capture, fps: float, clock=time.monotonic):
        self.capture, self.fps, self.clock = capture, fps, clock
        self.path: Path | None = None
        self.index = -1  # number of the last frame taken from the file
        self.dropped = 0
        self.started = None

    def next(self) -> tuple[int, np.ndarray] | None:
        """(frame number, frame) for the frame that is due now; None at the end."""
        if self.started is None:
            self.started, target = self.clock(), 0
        else:
            target = max(self.index + 1, int((self.clock() - self.started) * self.fps))
        while self.index + 1 < target:
            if not self.capture.grab():
                return None
            self.index += 1
            self.dropped += 1
        ok, frame = self.capture.read()
        if not ok:
            return None
        self.index += 1
        return self.index, frame

    def seconds_until_due(self) -> float:
        """How long to wait before showing the last frame, so playback is not too fast."""
        return self.started + self.index / self.fps - self.clock()

    def close(self) -> None:
        self.capture.release()


def open_video(path: Path) -> FileFrames:
    if not path.is_file():
        raise UnreadableVideoError(f"Video not found: {path}")
    capture = cv2.VideoCapture(str(path))
    # Audio-only files "open" with no size, and reading from them can hang.
    if not (
        capture.isOpened()
        and capture.get(cv2.CAP_PROP_FRAME_WIDTH) > 0
        and capture.get(cv2.CAP_PROP_FRAME_HEIGHT) > 0
    ):
        capture.release()
        raise UnreadableVideoError(f"Could not open {path.name} as a video.")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not (math.isfinite(fps) and 1 <= fps <= 240):
        fps = config.FALLBACK_FPS
    source = FileFrames(capture, fps)
    source.path = path
    return source


# ---------------------------------------------------------------- per-frame analysis
class LiveAnalysis:
    """The app's analysis, one frame at a time and using only past frames."""

    def __init__(self, model, conf: float):
        self.model, self.conf = model, conf
        self.tracker = video.Tracker(conf)
        self.model_runs = 0  # these are the "processed frames" of the 5-of-8 rule
        self.outlines: list[tuple[int, list[np.ndarray]]] = []
        self.flags: list[str] = []
        self._hits: dict[int, list[int]] = {}  # track -> recent processed frames
        self._numbers: dict[int, int] = {}  # confirmed track -> finding number
        self._last_run = None

    @property
    def regions_flagged(self) -> int:
        return len(self._numbers)

    def update(self, index: int, frame: np.ndarray) -> None:
        """Run the model if FRAME_STRIDE source frames have passed; else keep the overlay."""
        if self._last_run is not None and index - self._last_run < config.FRAME_STRIDE:
            return
        self._last_run = index
        cleaned, detections = pipeline.detect_on_frame(self.model, frame, self.conf)
        boxes = np.array([box for box, _, _ in detections]).reshape(-1, 4)
        ids = self.tracker.update(boxes, np.array([score for _, score, _ in detections]))
        self.flags = video.quality_flags(cleaned)
        self.outlines = []
        for (_, _, contours), track in zip(detections, ids):
            if track is None or not contours:
                continue
            recent = [
                n for n in self._hits.get(track, []) if self.model_runs - n < config.CONFIRM_WINDOW
            ]
            self._hits[track] = recent + [self.model_runs]
            if track not in self._numbers and video.confirmed(self._hits[track]):
                self._numbers[track] = len(self._numbers) + 1
            if track in self._numbers:
                self.outlines.append((self._numbers[track], contours))
        self.model_runs += 1

    def draw(self, frame: np.ndarray) -> np.ndarray:
        picture = black_out_scope_box(frame)[0].copy()  # without a box it is frame itself
        for number, contours in self.outlines:
            video.draw_region(picture, contours, number)
        video.draw_quality_warning(picture, self.flags)
        return picture


# ---------------------------------------------------------------- screen
def _text_panel(width: int, lines: list[tuple[str, float]]) -> np.ndarray:
    """A black strip with white text; long lines are wrapped. lines are (text, scale)."""
    placed, y = [], 6
    for text, scale in lines:
        thickness = 2 if scale >= 0.7 else 1
        for part in video._wrap(text, scale, thickness, width - 16):
            (_, height), baseline = cv2.getTextSize("Ag()", video.FONT, scale, thickness)
            y += height + baseline + 3
            placed.append((part, scale, thickness, y - baseline))
    panel = np.zeros((y + 6, width, 3), np.uint8)
    for part, scale, thickness, bottom in placed:
        cv2.putText(
            panel, part, (8, bottom), video.FONT, scale, (255, 255, 255), thickness, cv2.LINE_AA
        )
    return panel


def compose(picture: np.ndarray, status: list[str]) -> np.ndarray:
    """The whole window: notice, video, status lines, full disclaimer."""
    height, width = picture.shape[:2]
    view = min(max(width, MIN_VIEW_WIDTH), MAX_VIEW_WIDTH)
    if view != width:
        picture = cv2.resize(picture, (view, max(round(height * view / width), 1)))
    return np.vstack(
        [
            _text_panel(view, [(NOTICE, 0.8)]),
            picture,
            _text_panel(view, [(line, 0.55) for line in status]),
            _text_panel(view, [(config.DISCLAIMER, 0.42)]),
        ]
    )


def status_lines(analysis: LiveAnalysis, shown_fps: float | None, source) -> list[str]:
    total = source.index + 1
    rate = "measuring" if shown_fps is None else f"{shown_fps:.1f} FPS"
    rate += f" (video is {source.fps:.1f} FPS)"
    share = 100 * source.dropped / max(total, 1)
    if analysis.outlines:
        numbers = ", ".join(f"#{number}" for number, _ in analysis.outlines)
        regions = f"Outlined now: possible polyp {numbers}"
    elif analysis.regions_flagged:
        regions = (
            f"Nothing outlined on this frame. Regions flagged so far: {analysis.regions_flagged}. "
            "Areas without an outline may still be polyps."
        )
    else:
        regions = config.NO_REGIONS
    return [
        f"Shown: {rate}",
        f"Dropped to keep real time (not analysed): {source.dropped} of {total} frames ({share:.0f}%)",
        regions,
    ]


def open_window() -> None:
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    except cv2.error as error:
        raise AnalysisError(
            "This OpenCV cannot open a window (a 'headless' build has no window support). "
            "In the virtual environment run: pip uninstall opencv-python-headless, then "
            "pip install --force-reinstall -r polyp/requirements.txt"
        ) from error


def wants_to_close(wait_ms: int = 1) -> bool:
    """Handle window events for wait_ms. True after Q, Esc or the window's close button."""
    if cv2.waitKey(max(wait_ms, 1)) & 0xFF in CLOSE_KEYS:
        return True
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def run(source, analysis: LiveAnalysis) -> None:
    """Show frames until the user closes the window."""
    shown_at: deque[float] = deque()
    shown = 0
    first = last = None
    canvas = None
    while True:
        item = source.next()
        if item is None:
            break
        index, frame = item
        analysis.update(index, frame)
        # Check before drawing: imshow would reopen a window that was just closed.
        if canvas is not None and wants_to_close(int(source.seconds_until_due() * 1000)):
            _summary(shown, source, analysis, first, last)
            return
        now = time.monotonic()
        shown_at.append(now)
        while now - shown_at[0] > FPS_PERIOD_S and len(shown_at) > 2:
            shown_at.popleft()
        span = now - shown_at[0]
        fps = (len(shown_at) - 1) / span if span > 0.5 else None
        new_canvas = compose(analysis.draw(frame), status_lines(analysis, fps, source))
        if canvas is None:
            scale = min(1.0, MAX_WINDOW_HEIGHT / new_canvas.shape[0])
            cv2.resizeWindow(
                WINDOW, round(new_canvas.shape[1] * scale), round(new_canvas.shape[0] * scale)
            )
            first = now
        canvas, last = new_canvas, now
        cv2.imshow(WINDOW, canvas)
        shown += 1

    _summary(shown, source, analysis, first, last)
    if canvas is None:
        raise UnreadableVideoError("No frames could be read.")
    lines = [("Playback ended. Press Q or Esc, or close the window.", 0.7)]
    warning = _partial_video_warning(source)
    if warning:
        print(f"WARNING: {warning}")
        lines.insert(0, (f"WARNING: {warning}", 0.7))
    ending = _text_panel(canvas.shape[1], lines)
    cv2.imshow(WINDOW, np.vstack([ending, canvas]))
    while not wants_to_close(50):
        pass


def _partial_video_warning(source) -> str | None:
    """The app's warning for a video file that stopped before its declared length."""
    reached = (source.index + 1) / source.fps
    declared = pipeline.partial_source_duration(source.path, reached)
    return None if declared is None else partial_warning(reached, declared)


def _summary(shown: int, source, analysis: LiveAnalysis, first, last) -> None:
    """Print what was measured over the whole playback."""
    if shown < 2 or last <= first:
        return
    seconds = last - first
    print(
        f"Measured over {seconds:.1f} s: {(shown - 1) / seconds:.1f} frames shown per second, "
        f"{(analysis.model_runs - 1) / seconds:.1f} model runs per second, "
        f"{source.dropped} of {source.index + 1} frames dropped. "
        f"Regions flagged: {analysis.regions_flagged}."
    )
    if not analysis.regions_flagged:
        print(config.NO_REGIONS)


def _confidence(text: str) -> float:
    value = float(text)
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path, help="video file to play")
    parser.add_argument(
        "--conf", type=_confidence,
        help="minimum model confidence score (default: the one that came with the model)",
    )  # fmt: skip
    args = parser.parse_args(argv)

    print(config.DISCLAIMER)
    source = None
    try:
        source = open_video(args.video)  # first: quick to check
        print("Loading the model...", flush=True)
        model = detector.load_detector()
        conf = args.conf or model.info.get("confidence_threshold", config.DEFAULT_CONF)
        analysis = LiveAnalysis(model, conf)
        open_window()
        run(source, analysis)
    except AnalysisError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        if source is not None:
            source.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass  # no window support; already reported
    return 0


if __name__ == "__main__":
    sys.exit(main())
