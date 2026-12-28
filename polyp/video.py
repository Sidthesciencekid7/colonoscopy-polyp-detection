"""Logic that runs across video frames: tracking, confirmation, quality checks, drawing."""

from collections.abc import Iterable
from types import SimpleNamespace

import cv2
import numpy as np

import config

OUTLINE_COLOUR = (255, 255, 0)  # cyan in BGR
WARNING_COLOUR = (0, 230, 255)  # yellow in BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


def confirmed(
    hit_indices: Iterable[int], window=config.CONFIRM_WINDOW, needed=config.CONFIRM_HITS
) -> bool:
    """True if any `window` consecutive processed frames hold at least `needed` hits.

    hit_indices are PROCESSED-frame numbers where one track was detected.
    """
    hits = sorted(set(hit_indices))
    return any(last - first < window for first, last in zip(hits, hits[needed - 1 :]))


class Tracker:
    """ByteTrack for one video. Make a new one for every video."""

    def __init__(self, conf: float):
        # Imported here so that importing this module stays light.
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker

        self._boxes = Boxes
        # The caller has already dropped detections below conf. The margin keeps one
        # exactly at conf from falling below it through float32 rounding.
        threshold = conf - 1e-6
        self._tracker = BYTETracker(
            SimpleNamespace(
                track_high_thresh=threshold,
                new_track_thresh=threshold,
                track_low_thresh=0.0,
                match_thresh=config.TRACK_MATCH_THRESH,
                track_buffer=config.TRACK_BUFFER,
                # Match on overlap alone. Weighting overlap by confidence (the Ultralytics
                # default) would stop low-confidence detections from ever matching.
                fuse_score=False,
            )
        )

    def update(self, boxes: np.ndarray, confs: np.ndarray) -> list[int | None]:
        """Track one processed frame; call it for frames without detections too.

        boxes are (N, 4) x1, y1, x2, y2. Returns a track id or None for each one.
        """
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        confs = np.asarray(confs, np.float64).reshape(-1)
        data = np.column_stack([boxes, confs, np.zeros(len(confs))])  # one class
        self._tracker.update(self._boxes(data, orig_shape=(1, 1)))
        ids: list[int | None] = [None] * len(confs)
        # Read the tracks, not update()'s return value: that leaves out a new track
        # until its second match, which would lose its real first detection.
        for track in self._tracker.tracked_stracks:
            if track.frame_id == self._tracker.frame_id:  # detected on this frame
                ids[int(track.idx)] = int(track.track_id)
        return ids


def _picture(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The resized grey frame and a mask of the lit picture to measure inside."""
    height, width = image_bgr.shape[:2]
    size = (config.QUALITY_WIDTH, max(round(height * config.QUALITY_WIDTH / width), 1))
    grey = cv2.cvtColor(cv2.resize(image_bgr, size), cv2.COLOR_BGR2GRAY)
    lit = (grey > config.LIT_LEVEL).astype(np.uint8)
    outlines, _ = cv2.findContours(lit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(grey)
    cv2.drawContours(mask, outlines, -1, 255, cv2.FILLED)  # fills holes, e.g. the lumen
    # A blacked-out box inside the picture was filled too; take it out again.
    blank = (grey <= config.BLANK_LEVEL).astype(np.uint8)
    blank = cv2.morphologyEx(blank, cv2.MORPH_OPEN, np.ones((config.BLANK_KERNEL,) * 2, np.uint8))
    mask[blank > 0] = 0
    mask = cv2.erode(mask, np.ones((config.EDGE_KERNEL,) * 2, np.uint8))
    return grey, mask > 0


def _laplacian_variance(grey: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    return float(cv2.Laplacian(grey, cv2.CV_64F)[mask].var())


def sharpness(image_bgr: np.ndarray) -> float:
    """Variance of the Laplacian inside the lit picture; 0.0 if there is none."""
    return _laplacian_variance(*_picture(image_bgr))


def quality_flags(image_bgr: np.ndarray) -> list[str]:
    """Subset of ["blur", "glare"], or ["No picture"] if nothing in the frame is lit."""
    grey, mask = _picture(image_bgr)
    if not mask.any():
        return ["No picture"]
    flags = []
    if _laplacian_variance(grey, mask) < config.BLUR_THRESHOLD:
        flags.append("blur")
    if np.mean(grey[mask] >= config.GLARE_PIXEL_LEVEL) > config.GLARE_THRESHOLD:
        flags.append("glare")
    return flags


def draw_region(frame: np.ndarray, contours: list[np.ndarray], number: int) -> None:
    """Outline one possible polyp and label it, in place."""
    shapes = [np.round(c).astype(np.int32).reshape(-1, 1, 2) for c in contours if len(c)]
    if not shapes:
        return
    height, width = frame.shape[:2]
    thickness = max(2, width // 250)
    for colour, weight in (((0, 0, 0), thickness + 2), (OUTLINE_COLOUR, thickness)):
        cv2.drawContours(frame, shapes, -1, colour, weight, cv2.LINE_AA)

    text = f"possible polyp #{number}"
    scale = max(width / 900, 0.4)
    (text_w, text_h), _ = cv2.getTextSize(text, FONT, scale, thickness)
    if text_w > width - 4:
        scale *= max(width - 4, 1) / text_w
        (text_w, text_h), _ = cv2.getTextSize(text, FONT, scale, thickness)
    x, y, _, h = cv2.boundingRect(np.concatenate(shapes))
    x = max(min(x, width - text_w - 2), 0)
    above = y - 6
    # Below the region if there is no room above it.
    y = above if above >= text_h else min(y + h + text_h + 6, height - 4)
    for colour, weight in (((0, 0, 0), thickness + 2), (OUTLINE_COLOUR, thickness)):
        cv2.putText(frame, text, (x, y), FONT, scale, colour, weight, cv2.LINE_AA)


def _wrap(text: str, scale: float, thickness: int, max_width: int) -> list[str]:
    """Split into lines no wider than max_width, unless a single word is wider."""
    lines: list[str] = []
    for word in text.split():
        longer = f"{lines[-1]} {word}" if lines else word
        if lines and cv2.getTextSize(longer, FONT, scale, thickness)[0][0] <= max_width:
            lines[-1] = longer
        else:
            lines.append(word)
    return lines


def draw_quality_warning(frame: np.ndarray, flags: list[str]) -> None:
    """A warning triangle and text along the bottom edge, in place."""
    if not flags:
        return
    height, width = frame.shape[:2]
    text = f"{config.QUALITY_LABEL}: {', '.join(flags)}"
    scale = max(width / 1200, 0.4)
    thickness = max(1, round(scale * 2))
    icon = max(round(scale * 36), 14)  # triangle width and height
    room = max(width - icon - 14, 1)
    lines = _wrap(text, scale, thickness, room)  # wrapping keeps narrow frames readable
    widest = max(cv2.getTextSize(line, FONT, scale, thickness)[0][0] for line in lines)
    if widest > room:
        scale *= room / widest
        thickness = 1
        widest = room
    (_, text_h), baseline = cv2.getTextSize("Ag()", FONT, scale, thickness)
    line_h = text_h + baseline + 3
    top = max(height - max(line_h * len(lines), icon) - 8, 0)
    cv2.rectangle(frame, (0, top), (icon + widest + 14, height), (0, 0, 0), -1)

    left, up = 4, top + 4
    triangle = np.array(
        [(left + icon // 2, up), (left, up + icon), (left + icon, up + icon)], np.int32
    )
    cv2.fillPoly(frame, [triangle], WARNING_COLOUR, cv2.LINE_AA)
    middle = left + icon // 2
    mark = max(icon // 10, 1)
    cv2.line(frame, (middle, up + icon * 2 // 5), (middle, up + icon * 2 // 3), (0, 0, 0), mark)
    cv2.circle(frame, (middle, up + icon * 5 // 6), max(mark // 2 + 1, 1), (0, 0, 0), -1)

    for number, line in enumerate(lines):
        origin = (icon + 10, top + 4 + text_h + number * line_h)
        cv2.putText(frame, line, origin, FONT, scale, (255, 255, 255), thickness, cv2.LINE_AA)
