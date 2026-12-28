"""Self-contained HTML report: inline CSS and images, no external links."""

import base64
from datetime import datetime
from html import escape

import config
from pipeline import AnalysisResult

CSS = """
body { font-family: "Segoe UI", Arial, sans-serif; color: #16232e; max-width: 900px;
       margin: 24px auto; padding: 0 16px; }
.notice { border: 2px solid #16232e; padding: 10px 14px; margin: 12px 0; }
.sample { border-style: dashed; border-width: 4px; font-weight: bold; }
table { border-collapse: collapse; } td, th { border: 1px solid #999; padding: 6px 12px;
       text-align: left; }
figure { margin: 24px 0; page-break-inside: avoid; } img { max-width: 100%; }
"""


def format_time(seconds: float) -> str:
    tenths = round(seconds * 10)
    minutes, tenths = divmod(tenths, 600)
    return f"{minutes:02d}:{tenths / 10:04.1f}"


def partial_warning(analysed_s: float, declared_s: float) -> str:
    return config.PARTIAL_WARNING.format(
        analysed=format_time(analysed_s), declared=format_time(declared_s)
    )


def build_report(
    result: AnalysisResult, conf: float, sample: bool, declared_s: float | None = None
) -> str:
    """declared_s is the source's own length, given only if not all of it was analysed."""
    stats = result.stats
    parts = [
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
        "<title>Polyp review prototype report</title>",
        f"<style>{CSS}</style></head><body>",
        "<h1>Video review report</h1>",
        f"<p class='notice'>&#9888; {escape(config.DISCLAIMER)}</p>",
    ]
    if sample:
        parts.append(f"<p class='notice sample'>{escape(config.SAMPLE_NOTICE)}</p>")

    if declared_s is not None:
        warning = partial_warning(stats["duration_s"], declared_s)
        parts.append(f"<p class='notice'>&#9888; <strong>{escape(warning)}</strong></p>")

    poor = stats["poor_quality_pct"]
    rows = [
        # Not the uploaded file name: it could identify someone.
        ("Run ID", result.video_path.parent.name),
        ("Report created", f"{datetime.now():%Y-%m-%d %H:%M}"),
        ("Model confidence score threshold", f"{conf:.2f}"),
        ("Video length", format_time(stats["duration_s"])),
        ("Frames", str(stats["frames"])),
        (config.QUALITY_LABEL, f"{poor:.1f}% of frames flagged for blur, glare or no picture"),
        ("Processing speed", f"{stats['processing_fps']:.1f} frames per second"),
    ]
    parts.append("<table>")
    parts += [f"<tr><th>{escape(k)}</th><td>{escape(v)}</td></tr>" for k, v in rows]
    parts.append("</table><h2>Flagged regions (possible polyps)</h2>")

    if not result.findings:
        parts.append(
            f"<p>{escape(config.NO_REGIONS)}</p>"
        )
    for finding in result.findings:
        try:
            image = base64.b64encode(finding.snapshot_path.read_bytes()).decode("ascii")
        except OSError:
            image = None
        caption = (
            f"Possible polyp {finding.id}: seen {format_time(finding.start_s)} to "
            f"{format_time(finding.end_s)}, snapshot at {format_time(finding.best_frame_s)}, "
            f"model confidence score {finding.confidence:.2f}"
        )
        if sample:
            caption = f"SAMPLE DATA. {caption}"
        picture = (
            f"<img src='data:image/jpeg;base64,{image}' alt='{escape(caption)}'>"
            if image
            else "<p class='notice'>&#9888; Snapshot not available: its file is no longer "
            "on disk. Run the analysis again.</p>"
        )
        parts.append(f"<figure>{picture}<figcaption>{escape(caption)}</figcaption></figure>")
    parts.append("</body></html>")
    return "\n".join(parts)
