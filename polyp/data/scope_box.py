"""Clean endoscopy frames: the one function for training images and video alike.

clean_frame() makes every picture look the same outside the tissue, so that capture
text, icons, margins or the frame's shape cannot tell the classes apart:
    1. black out the green scope-position box
    2. crop to the field of view (a little tighter where its corners are cut further
       than ours) and resize to CLEAN_WIDTH x CLEAN_HEIGHT
    3. paint over bright strokes in the rows where the video processor writes its text
    4. apply one fixed eight-sided frame (it also hides the corner text and icon)
    5. if there was a box in the lower left (green, or already black), black out the
       same standard rectangle there
It returns the crop used, so results can be drawn on the ORIGINAL frame:
    cleaned, geometry = clean_frame(frame)
    mask = model(cleaned)                     # CLEAN_HEIGHT x CLEAN_WIDTH
    mask_on_frame = mask_to_source(mask, geometry)
    points_on_frame = points_to_source(points, geometry)

The green scope-position box:

The box is the endoscope position tracker drawn as a picture-in-picture: a solid
teal-green rectangle with a thin line drawing, usually in the lower left corner.
Used by data preparation and by the video pipeline. Depends on cv2 and numpy only.

The colour limits come from a figure in the HyperKvasir paper; the size and solidity
limits were widened for 3 boxes missed on HyperKvasir (a cropped image, a message in the
box). Measured with these limits: 13 of 1000 Kvasir-SEG images (all that had a box),
3012 of 3334 HyperKvasir negative candidates, and all 606 frames of the one demo clip
with a box and none of the other 1574. No false hit was seen in the samples viewed.
"""

from typing import NamedTuple

import cv2
import numpy as np

# OpenCV HSV (hue 0-179). The box in the paper's figure is about H 84, S 220-255, V 163.
HSV_LOW = (75, 140, 60)
HSV_HIGH = (95, 255, 220)
MIN_WIDTH, MAX_WIDTH = 0.08, 0.50  # fraction of frame width
MIN_HEIGHT, MAX_HEIGHT = 0.08, 0.50  # fraction of frame height
MIN_FILL = 0.80  # the outline must fill this much of its bounding rectangle
MIN_SOLID = 0.45  # this much must be green (the drawing, or a message shown in the box, is not)
PADDING = 0.006  # extra margin blacked out, as a fraction of frame width


def find_scope_box(image: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return (x, y, width, height) of the box in a BGR image, or None."""
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, HSV_LOW, HSV_HIGH)
    closed = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (MIN_WIDTH <= w / width <= MAX_WIDTH and MIN_HEIGHT <= h / height <= MAX_HEIGHT):
            continue
        if y + h / 2 < height / 2:  # the box sits in the lower half
            continue
        outline = np.zeros((h, w), np.uint8)
        cv2.drawContours(outline, [contour], -1, 255, cv2.FILLED, offset=(-x, -y))
        fill = cv2.countNonZero(outline) / (w * h)
        solid = cv2.countNonZero(green[y : y + h, x : x + w]) / (w * h)
        if fill >= MIN_FILL and solid >= MIN_SOLID and (best is None or w * h > best[2] * best[3]):
            best = (x, y, w, h)
    return best


def black_out_scope_box(image: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Return (image with the box blacked out, the blacked-out rectangle or None).

    The input is not changed. Without a box, the input itself is returned.
    """
    box = find_scope_box(image)
    if box is None:
        return image, None
    height, width = image.shape[:2]
    pad = max(1, round(PADDING * width))
    x, y, w, h = box
    left, top = max(0, x - pad), max(0, y - pad)
    right, bottom = min(width, x + w + pad), min(height, y + h + pad)
    cleaned = image.copy()
    cleaned[top:bottom, left:right] = 0
    return cleaned, (left, top, right - left, bottom - top)


# ---------------------------------------------------------------- frame cleaning
CLEAN_WIDTH, CLEAN_HEIGHT = 640, 544  # the median shape of the field of view
LIT_LEVEL = 20  # brighter than this is picture, not margin
CHAMFER_X, CHAMFER_Y = 0.28, 0.30  # corner cut, as fractions of width and height
BORDER = 6  # black pixels kept on every side
MAX_INSET = 0.09  # most that is trimmed from each side to lose a wider source frame
BOX_RECT = (0.0, 0.66, 0.35, 1.0)  # the standard box: left, top, right, bottom
# Where the video processor writes (date, time, elapsed time, patient fields, counters):
# left, top, right, bottom in pixels of the whole field of view at CLEAN_WIDTH x
# CLEAN_HEIGHT. Read off the positions where bright strokes recur across 5191 HyperKvasir
# and Kvasir-SEG images (2026-12-27), then merged into two blocks because some sources are
# offset from the common layouts. A source with another layout is NOT covered.
TEXT_ROWS = ((0, 10, 80, 26), (0, 44, 48, 60), (0, 62, 56, 105),
             (0, 120, 150, 292), (0, 300, 120, 390))
TEXT_KERNEL = 17  # bright strokes narrower than this can be text
TEXT_CONTRAST, TEXT_BRIGHT = 12, 80  # on the darkest colour channel: white text is high
TEXT_OVEREXPOSED = 200  # on a background this bright, text shows as darker strokes
BOX_BLACK_LEVEL = 20
BOX_EDGE_MIN = 0.095  # straight vertical box edge, as a fraction of frame height
INPAINT_MARGIN = 16  # pixels kept around the text; well over the inpainting radius of 4


def _brightest(image: np.ndarray) -> np.ndarray:
    """image.max(axis=2) for a BGR uint8 image, several times faster."""
    blue, green, red = cv2.split(image)
    return cv2.max(cv2.max(blue, green), red)


def _darkest(image: np.ndarray) -> np.ndarray:
    """image.min(axis=2) for a BGR uint8 image, several times faster."""
    blue, green, red = cv2.split(image)
    return cv2.min(cv2.min(blue, green), red)


def _inpaint_text(picture: np.ndarray, text: np.ndarray) -> np.ndarray:
    """cv2.inpaint, run only on the part of the picture around the text."""
    x, y, w, h = cv2.boundingRect(text)
    top, bottom = max(0, y - INPAINT_MARGIN), min(picture.shape[0], y + h + INPAINT_MARGIN)
    left, right = max(0, x - INPAINT_MARGIN), min(picture.shape[1], x + w + INPAINT_MARGIN)
    out = picture.copy()
    out[top:bottom, left:right] = cv2.inpaint(
        picture[top:bottom, left:right], text[top:bottom, left:right], 4, cv2.INPAINT_TELEA
    )
    return out


class Geometry(NamedTuple):
    """The part of the source frame that became the cleaned picture, in source pixels."""

    x: int
    y: int
    width: int
    height: int
    source_width: int
    source_height: int


def _frame_mask() -> np.ndarray:
    """True inside the standard eight-sided frame."""
    right, bottom = CLEAN_WIDTH - 1 - BORDER, CLEAN_HEIGHT - 1 - BORDER
    cx, cy = round(CHAMFER_X * CLEAN_WIDTH), round(CHAMFER_Y * CLEAN_HEIGHT)
    corners = np.array([(cx, BORDER), (CLEAN_WIDTH - 1 - cx, BORDER), (right, cy),
                        (right, CLEAN_HEIGHT - 1 - cy), (CLEAN_WIDTH - 1 - cx, bottom),
                        (cx, bottom), (BORDER, CLEAN_HEIGHT - 1 - cy), (BORDER, cy)])
    mask = np.zeros((CLEAN_HEIGHT, CLEAN_WIDTH), np.uint8)
    cv2.fillConvexPoly(mask, corners.astype(np.int32), 1)
    return mask.astype(bool)


FRAME_MASK = _frame_mask()
_FRAME_BITS = cv2.merge([FRAME_MASK.astype(np.uint8) * 255] * 3)


def box_slices() -> tuple[slice, slice]:
    """(rows, columns) of the standard lower-left box in a cleaned picture."""
    left, top, right, bottom = BOX_RECT
    return (slice(round(top * CLEAN_HEIGHT), round(bottom * CLEAN_HEIGHT)),
            slice(round(left * CLEAN_WIDTH), round(right * CLEAN_WIDTH)))


def field_of_view(image: np.ndarray) -> tuple[int, int, int, int]:
    """(x, y, width, height) of the largest lit region; the whole image if none."""
    lit = (_brightest(image) > LIT_LEVEL).astype(np.uint8)
    lit = cv2.morphologyEx(lit, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(lit)
    if count < 2:
        return 0, 0, image.shape[1], image.shape[0]
    x, y, w, h = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), :4]
    return int(x), int(y), int(w), int(h)


def inset_needed(crop: np.ndarray) -> float:
    """Share to trim from every side so the source's own cut corners end up outside ours.

    Walks in from three corners (not the lower left, where the box is) to the first lit
    pixel. Dark tissue in a corner can only trim a little extra, up to MAX_INSET.
    """
    height, width = crop.shape[:2]
    steps = np.linspace(0.0, 0.45, 200)
    ours = 1 / (1 / CHAMFER_X + 1 / CHAMFER_Y)  # where our corner cut crosses the diagonal
    deepest = 0.0
    for flip_y, flip_x in ((1, 1), (1, -1), (-1, -1)):
        corner = crop[::flip_y, ::flip_x]
        lit = corner[(steps * (height - 1)).astype(int),
                     (steps * (width - 1)).astype(int)].max(axis=1) > LIT_LEVEL
        first = steps[np.argmax(lit)] if lit.any() else 0.0
        deepest = max(deepest, float(first))
    return min(MAX_INSET, max(0.0, (deepest - ours) / (1 - 2 * ours)))


def has_black_box(image: np.ndarray) -> bool:
    """A black rectangle in the lower left of a cropped picture: its straight right edge."""
    height, width = image.shape[:2]
    black = (_brightest(image) <= BOX_BLACK_LEVEL).astype(np.uint8)
    kernel = np.ones((max(3, height // 25), max(3, width // 25)), np.uint8)
    black = cv2.morphologyEx(black, cv2.MORPH_OPEN, kernel)
    zone = black[int(0.65 * height) :, int(0.08 * width) : int(0.55 * width)] > 0
    edges = (zone[:, :-1] & ~zone[:, 1:]).sum(axis=0)
    return bool(np.convolve(edges, [1, 1, 1], "same").max() / height >= BOX_EDGE_MIN)


def text_pixels(picture: np.ndarray, inset: float = 0.0) -> np.ndarray:
    """Strokes inside TEXT_ROWS of a cleaned-size picture that look like overlay text (0/255).

    inset is the share trimmed from each side of the field of view, which moves the rows.
    """
    rows_mask = np.zeros((CLEAN_HEIGHT, CLEAN_WIDTH), bool)
    for left, top, right, bottom in TEXT_ROWS:
        x0, x1 = (max(0, round((v / CLEAN_WIDTH - inset) / (1 - 2 * inset) * CLEAN_WIDTH))
                  for v in (left, right))
        y0, y1 = (max(0, round((v / CLEAN_HEIGHT - inset) / (1 - 2 * inset) * CLEAN_HEIGHT))
                  for v in (top, bottom))
        rows_mask[y0:y1, x0:x1] = True
    height = int(np.flatnonzero(rows_mask.any(axis=1))[-1]) + TEXT_KERNEL
    width = int(np.flatnonzero(rows_mask.any(axis=0))[-1]) + TEXT_KERNEL
    low = _darkest(picture[:height, :width])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (TEXT_KERNEL, TEXT_KERNEL))
    detail = cv2.morphologyEx(low, cv2.MORPH_TOPHAT, kernel)
    found = (detail >= TEXT_CONTRAST) & (low >= TEXT_BRIGHT)
    dark = cv2.morphologyEx(low, cv2.MORPH_BLACKHAT, kernel)
    found |= (dark >= TEXT_CONTRAST) & (low.astype(int) + dark >= TEXT_OVEREXPOSED)
    found &= rows_mask[:height, :width]
    mask = np.zeros((CLEAN_HEIGHT, CLEAN_WIDTH), np.uint8)
    mask[:height, :width][found] = 255
    return cv2.dilate(mask, np.ones((5, 5), np.uint8))


def clean_frame(frame: np.ndarray) -> tuple[np.ndarray, Geometry]:
    """(cleaned CLEAN_HEIGHT x CLEAN_WIDTH picture, geometry). The input is not changed."""
    without_box, green = black_out_scope_box(frame)
    x, y, w, h = field_of_view(without_box)
    inset = inset_needed(without_box[y : y + h, x : x + w])
    x, y = x + round(inset * w), y + round(inset * h)
    w, h = w - 2 * round(inset * w), h - 2 * round(inset * h)
    crop = without_box[y : y + h, x : x + w]
    shrink = w > CLEAN_WIDTH
    picture = cv2.resize(crop, (CLEAN_WIDTH, CLEAN_HEIGHT),
                         interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    boxed = green is not None or has_black_box(picture)
    text = text_pixels(picture, inset)
    if text.any():
        picture = _inpaint_text(picture, text)
    cv2.bitwise_and(picture, _FRAME_BITS, dst=picture)
    if boxed:
        picture[box_slices()] = 0
    return picture, Geometry(x, y, w, h, frame.shape[1], frame.shape[0])


def mask_to_source(mask: np.ndarray, geometry: Geometry) -> np.ndarray:
    """A mask of the cleaned picture, placed back on the source frame."""
    x, y, w, h = geometry[:4]
    out = np.zeros((geometry.source_height, geometry.source_width), mask.dtype)
    part = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
    out[y : y + h, x : x + w] = part.astype(mask.dtype)
    return out


def mask_to_clean(mask: np.ndarray, geometry: Geometry) -> np.ndarray:
    """A boolean source mask cropped and resized as its picture was, frame applied."""
    x, y, w, h = geometry[:4]
    part = cv2.resize(mask[y : y + h, x : x + w].astype(np.uint8), (CLEAN_WIDTH, CLEAN_HEIGHT),
                      interpolation=cv2.INTER_NEAREST_EXACT)
    return part.astype(bool) & FRAME_MASK


def points_to_source(points: np.ndarray, geometry: Geometry) -> np.ndarray:
    """(x, y) pixel points of the cleaned picture as pixel points of the source frame."""
    scale = np.array([geometry.width / CLEAN_WIDTH, geometry.height / CLEAN_HEIGHT])
    return (np.asarray(points, float) + 0.5) * scale - 0.5 + [geometry.x, geometry.y]
