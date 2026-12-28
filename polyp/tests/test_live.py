"""The live view's own logic, with a stand-in detector. No window is opened."""

import numpy as np

import config
import detector
import live
from conftest import write_clip
from data.scope_box import clean_frame

FRAME = np.full((120, 160, 3), 90, np.uint8)


class StubDetector:
    """One steady region on the model runs for which `seen` is true."""

    def __init__(self, seen=lambda run: True):
        self.seen, self.runs = seen, -1

    def predict(self, image, conf):
        self.runs += 1
        if not self.seen(self.runs):
            return []
        mask = np.zeros(image.shape[:2], bool)
        mask[30:70, 40:90] = True
        return [detector.Detection(np.array([40.0, 30.0, 90.0, 70.0]), 0.8, mask)]


def test_outline_appears_only_after_5_of_8_model_runs():
    analysis = live.LiveAnalysis(StubDetector(), 0.4)
    outlined = []
    for index in range(20):
        analysis.update(index, FRAME)
        outlined.append(bool(analysis.outlines))
    assert analysis.model_runs == 10  # every 2nd frame
    assert outlined == [False] * 8 + [True] * 12  # from the 5th run
    assert analysis.regions_flagged == 1


def test_four_hits_are_never_shown():
    analysis = live.LiveAnalysis(StubDetector(lambda run: run < 4), 0.4)
    for index in range(30):
        analysis.update(index, FRAME)
        assert analysis.outlines == []
    assert analysis.regions_flagged == 0


def test_model_gets_the_cleaned_picture_and_the_view_shows_the_source():
    frame = np.full((576, 720, 3), 90, np.uint8)
    frame[400:560, 30:230] = (130, 163, 20)  # teal-green box, lower left
    before = frame.copy()
    received = []

    class Keeps:
        def predict(self, image, conf):
            received.append(image.copy())
            return []

    analysis = live.LiveAnalysis(Keeps(), 0.4)
    analysis.update(0, frame)
    np.testing.assert_array_equal(received[0], clean_frame(before)[0])
    shown = analysis.draw(frame)
    assert shown.shape == frame.shape
    assert shown[480, 130].max() == 0 and shown[5, 5, 0] == 90  # box covered, not cropped
    np.testing.assert_array_equal(frame, before)


class Capture:
    def __init__(self, frames):
        self.left = frames

    def grab(self):
        self.left -= 1
        return self.left >= 0

    def read(self):
        return self.grab(), FRAME


def test_late_frames_are_dropped_and_counted():
    now = [0.0]
    source = live.FileFrames(Capture(100), 10, clock=lambda: now[0])
    assert source.next()[0] == 0
    now[0] = 0.05  # early: take the next frame and wait for it
    assert source.next()[0] == 1
    assert source.seconds_until_due() > 0
    now[0] = 1.0  # late: jump to the frame that is due
    assert source.next()[0] == 10
    assert source.dropped == 8
    now[0] = 60.0  # past the end
    assert source.next() is None


def test_window_picture_holds_the_notice_and_video(tmp_path):
    analysis = live.LiveAnalysis(StubDetector(), 0.4)
    source = live.open_video(write_clip(tmp_path / "c.avi", 5, (160, 120)))
    index, frame = source.next()
    analysis.update(index, frame)
    canvas = live.compose(analysis.draw(frame), live.status_lines(analysis, None, source))
    source.close()
    assert canvas.shape[1] == live.MIN_VIEW_WIDTH
    assert canvas.shape[0] > live.MIN_VIEW_WIDTH * 120 // 160  # panels around the video
    assert config.NO_REGIONS in live.status_lines(analysis, None, source)


def test_missing_video_and_missing_model_are_explained(tmp_path, capsys):
    assert live.main([str(tmp_path / "none.mp4")]) == 1
    assert "Video not found" in capsys.readouterr().err
    clip = write_clip(tmp_path / "c.avi", 5, (160, 120))
    assert live.main([str(clip)]) == 1
    assert "No model found" in capsys.readouterr().err
