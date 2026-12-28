"""Tracking, confirmation, quality checks and drawing, on small synthetic inputs."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

import video
from data.scope_box import clean_frame

NONE = (np.empty((0, 4)), np.empty(0))


def detect(*corners, conf=0.9):
    """Detections of 40 x 40 boxes at the given top-left corners."""
    boxes = np.array([(x, y, x + 40, y + 40) for x, y in corners], np.float32)
    return boxes, np.full(len(corners), conf, np.float32)


@pytest.mark.parametrize(
    "hits, expected",
    [
        ([], False),
        ([0, 1, 2, 3], False),  # 4 hits
        ([0, 1, 2, 3, 4], True),
        ([0, 1, 3, 5, 7], True),  # 5 spread over 8 frames
        ([0, 2, 4, 6, 8], False),  # 5 spread over 9 frames
        ([0, 20, 21, 23, 25, 27], True),  # a later window counts
        ([7, 5, 3, 1, 0], True),  # order does not matter
        ([1, 1, 2, 2, 3], False),  # a frame counts once
    ],
)
def test_five_of_eight(hits, expected):
    assert video.confirmed(hits, window=8, needed=5) is expected


def test_first_detection_gets_an_id_after_the_first_frame():
    tracker = video.Tracker(0.4)
    tracker.update(*NONE)
    first = tracker.update(*detect((10, 10)))
    assert first == [1]
    assert tracker.update(*detect((12, 10))) == first


def test_ids_follow_input_order():
    tracker = video.Tracker(0.4)
    a, b = tracker.update(*detect((10, 10), (200, 200)))
    assert a != b
    assert tracker.update(*detect((200, 200), (10, 10))) == [b, a]


def test_id_survives_a_missed_frame():
    tracker = video.Tracker(0.4)
    ids = [tracker.update(*detect((10 + i, 10)))[0] for i in range(3)]
    assert tracker.update(*NONE) == []
    ids.append(tracker.update(*detect((14, 10)))[0])
    assert ids == [ids[0]] * 4


def test_one_off_detection_is_not_carried_on():
    tracker = video.Tracker(0.4)
    tracker.update(*NONE)
    one_off = tracker.update(*detect((10, 10)))
    tracker.update(*NONE)
    assert tracker.update(*detect((10, 10))) != one_off


@pytest.mark.parametrize("conf", [0.05, 0.4, 0.7, 0.95])
def test_detection_exactly_at_the_user_threshold_is_tracked(conf):
    tracker = video.Tracker(conf)
    tracker.update(*NONE)
    ids = [tracker.update(*detect((10 + 4 * i, 10), conf=conf))[0] for i in range(5)]
    assert ids == [1] * 5


SCRIPT_A = [detect((10, 10)), detect((12, 10)), NONE, detect((16, 10), (300, 300))] * 5
SCRIPT_B = [detect((200, 50), (90, 90)), NONE, detect((202, 50)), detect((400, 9))] * 5


def run(tracker, script):
    return [tracker.update(*step) for step in script]


def test_two_trackers_do_not_affect_each_other():
    alone_a = run(video.Tracker(0.4), SCRIPT_A)
    alone_b = run(video.Tracker(0.4), SCRIPT_B)

    first, mixed_a, mixed_b = video.Tracker(0.4), [], []
    second = None
    for step_a, step_b in zip(SCRIPT_A, SCRIPT_B):
        mixed_a.append(first.update(*step_a))
        second = second or video.Tracker(0.4)  # made while the first is in use
        mixed_b.append(second.update(*step_b))
    assert (mixed_a, mixed_b) == (alone_a, alone_b)

    with ThreadPoolExecutor(2) as pool:
        job_a = pool.submit(run, video.Tracker(0.4), SCRIPT_A)
        job_b = pool.submit(run, video.Tracker(0.4), SCRIPT_B)
        assert (job_a.result(), job_b.result()) == (alone_a, alone_b)


def textured(width=640, height=480):
    """A sharp mid-grey pattern."""
    y, x = np.mgrid[:height, :width]
    grey = np.where((x // 8 + y // 8) % 2, 170, 90).astype(np.uint8)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def blurred(image):
    return cv2.GaussianBlur(image, (0, 0), 6)


def in_surround(image):
    """Only a circle of the image is lit; the rest is black."""
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.circle(mask, (image.shape[1] // 2, image.shape[0] // 2), image.shape[0] // 3, 255, -1)
    return cv2.bitwise_and(image, image, mask=mask)


def with_blank_box(image):
    image = image.copy()
    image[180:280, 200:350] = 0
    return image


def test_sharp_and_blurred():
    assert video.quality_flags(textured()) == []
    assert video.quality_flags(blurred(textured())) == ["blur"]
    assert video.sharpness(textured()) > video.sharpness(blurred(textured()))


def test_glare():
    image = textured()
    image[100:250, 100:300] = 255
    assert video.quality_flags(image) == ["glare"]


def test_glare_share_is_of_the_picture_not_the_frame():
    image = in_surround(textured())
    image[200:260, 290:350] = 255  # about 1% of the frame, over 5% of the picture
    assert video.quality_flags(image) == ["glare"]


def test_black_surround_and_blanked_boxes_do_not_decide():
    assert video.quality_flags(in_surround(textured())) == []
    assert video.quality_flags(in_surround(blurred(textured()))) == ["blur"]
    # A box inside the picture, like the date mask on the demo clips.
    assert video.quality_flags(with_blank_box(blurred(textured()))) == ["blur"]
    assert video.quality_flags(with_blank_box(textured())) == []


def test_covered_areas_neither_trigger_nor_hide_warnings():
    """The warnings are measured on clean_frame's picture, as the pipeline does."""
    def flags(frame):
        return video.quality_flags(clean_frame(frame)[0])

    # Crisp overlay text must not make a blurred view look sharp.
    soft = blurred(textured(640, 544))
    text = soft.copy()
    for y in range(140, 290, 16):
        cv2.putText(text, "12:34:56 1234", (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1)
    assert flags(text) == flags(soft) == ["blur"]

    # Bright things in the green box's corner must not count as glare.
    sharp = textured(640, 544)
    boxed = sharp.copy()
    boxed[380:540, 10:215] = 255
    boxed[420:540, 10:150] = (130, 163, 20)
    assert "glare" not in flags(boxed)
    assert flags(sharp) == []


def test_black_frame():
    black = np.zeros((120, 160, 3), np.uint8)
    assert video.sharpness(black) == 0.0
    assert video.quality_flags(black) == ["No picture"]


@pytest.mark.parametrize("size", [(160, 120), (161, 90), (720, 576), (40, 30)])
def test_drawing_on_any_size(size):
    frame = np.full((size[1], size[0], 3), 90, np.uint8)
    contour = np.array([(0, 0), (30, 2), (25, 28), (3, 20)], np.float32)
    video.draw_region(frame, [contour], 12)
    outlined = frame.copy()
    assert (outlined != 90).any()
    video.draw_quality_warning(frame, ["blur", "glare"])
    assert (frame != outlined).any()


def test_nothing_to_draw():
    frame = np.full((120, 160, 3), 90, np.uint8)
    video.draw_region(frame, [], 1)
    video.draw_quality_warning(frame, [])
    assert (frame == 90).all()


def test_warning_fits_a_narrow_frame(monkeypatch):
    drawn = []
    real = cv2.putText

    def record(image, text, origin, font, scale, colour, thickness, line_type):
        (w, _), _ = cv2.getTextSize(text, font, scale, thickness)
        drawn.append((text, origin[0] + w))
        return real(image, text, origin, font, scale, colour, thickness, line_type)

    monkeypatch.setattr(cv2, "putText", record)
    video.draw_quality_warning(np.zeros((120, 160, 3), np.uint8), ["blur", "glare"])
    assert " ".join(text for text, _ in drawn) == (
        "Image quality warning (uncalibrated): blur, glare"
    )
    assert all(right <= 160 for _, right in drawn)
