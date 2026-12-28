import config
import pipeline
from report import build_report


def test_report_is_self_contained_and_omits_file_name(clip, stub_encoder):
    result = pipeline.analyse(clip, fake=True)
    html = build_report(result, 0.4, sample=True)

    assert clip.name not in html
    assert result.video_path.parent.name in html  # the run ID
    assert html.count("data:image/jpeg;base64,") == len(result.findings) == 3
    assert "SAMPLE DATA" in html
    assert config.DISCLAIMER in html
    assert "http://" not in html and "https://" not in html and "<link" not in html


def test_quality_percentage_is_marked_uncalibrated(clip, stub_encoder):
    html = build_report(pipeline.analyse(clip, fake=True), 0.4, sample=True)
    row = html[html.index("<th>Image quality warning (uncalibrated)</th>") :]
    assert "of frames flagged for blur, glare or no picture" in row.split("</tr>")[0]


def test_report_with_no_findings(clip, stub_encoder):
    result = pipeline.analyse(clip, conf=0.95, fake=True)
    html = build_report(result, 0.95, sample=False)

    assert config.NO_REGIONS in html
    assert "SAMPLE DATA" not in html
