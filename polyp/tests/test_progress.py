import pytest

import config
import pipeline


@pytest.mark.parametrize("fake", [True, False])
def test_value_maps_to_step(fake):
    steps = pipeline.steps_for(fake)
    starts = [start for _, _, start in steps]
    assert starts[0] == 0 and starts == sorted(set(starts)) and starts[-1] < 1
    assert pipeline.step_index(0.0, fake) == 0
    for index, start in enumerate(starts[1:], start=1):
        assert pipeline.step_index(start, fake) == index
        assert pipeline.step_index(start - 1e-6, fake) == index - 1
    assert pipeline.step_index(0.999, fake) == len(steps) - 1
    assert pipeline.step_index(1.0, fake) == len(steps)


def test_only_real_mode_loads_a_model():
    assert config.REAL_STEPS[0][0] == "load_model"
    assert "load_model" not in [key for key, _, _ in config.SAMPLE_STEPS]


def test_progress_never_decreases_and_ends_at_one(clip, stub_encoder):
    seen = []
    pipeline.analyse(clip, fake=True, progress=seen.append)
    assert seen[0] == 0 and seen[-1] == 1 and seen == sorted(seen)
    reached = {pipeline.step_index(v, True) for v in seen}
    assert reached == set(range(len(config.SAMPLE_STEPS) + 1))


def test_missing_model_stops_at_load_model():
    seen = []
    with pytest.raises(pipeline.MissingModelError):
        pipeline.analyse("no.mp4", progress=seen.append)
    assert pipeline.steps_for(False)[pipeline.step_index(seen[-1], False)][0] == "load_model"


def test_app_accepts_avi_and_estimates_time_honestly():
    import app

    assert ".avi" in str(app.app_ui)
    assert app.time_left(1.0, 0.5) is None
    assert app.time_left(10.0, 0.1) is None
    assert app.time_left(10.0, 0.5) == pytest.approx(10.0)
