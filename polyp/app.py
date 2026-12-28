"""Shiny UI only. Run: python -m shiny run polyp/app.py --host 127.0.0.1 --port 8000"""

import asyncio
import atexit
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from shiny import App, reactive, render, ui

import cleanup
import config
import detector
import pipeline
from report import build_report, format_time, partial_warning

uploads = cleanup.UploadStore()


class AnalysisCancelled(Exception):
    """Raised in the worker thread, from the progress callback, to stop a run."""


class Progress:
    """Written by the worker thread, read by the UI. Holds no reactive values."""

    def __init__(self):
        self._lock = threading.Lock()
        self._value = 0.0
        self.cancelled = threading.Event()

    def set(self, value: float) -> None:
        if self.cancelled.is_set():
            raise AnalysisCancelled
        with self._lock:
            self._value = max(self._value, value)

    def get(self) -> float:
        with self._lock:
            return self._value


@dataclass
class Run:
    """The choices made for one analysis, and its outcome."""

    number: int  # a newer upload or run makes this one stale
    source_name: str
    conf: float
    sample: bool
    progress: Progress = field(default_factory=Progress)
    started: float = field(default_factory=time.monotonic)
    elapsed: float = 0.0  # set when the analysis ends
    result: pipeline.AnalysisResult | None = None
    error: Exception | None = None
    declared_s: float | None = None  # set only if part of the video could not be read


def analyse_upload(run: Run, path: Path) -> None:
    """Runs in the worker thread. Releases the upload however it ends."""
    try:
        run.result = pipeline.analyse(path, run.conf, run.progress.set, run.sample)
        run.declared_s = pipeline.partial_source_duration(
            path, run.result.stats["duration_s"]
        )
    except AnalysisCancelled:
        pass  # the page was closed; the pipeline has removed its partial output
    except pipeline.EncodingError as error:
        logging.error("Video encoding failed: %s", error)
        run.error = error
    except pipeline.InvalidModelError as error:
        logging.error("Model not usable: %s", error)
        run.error = error
    except pipeline.AnalysisError as error:
        run.error = error
    except Exception as error:
        logging.exception("Analysis failed")
        run.error = error
    finally:
        uploads.release(path)


CSS = """
body { font-size: 17px; }
.notice { border: 2px solid #16232e; border-radius: 4px; padding: 6px 12px; margin: 0 0 10px;
          background: #fff; }
.disclaimer { font-size: 15px; line-height: 1.35; }
.sample { border: 4px dashed #16232e; font-weight: 700; }
.problem { border-left-width: 10px; font-weight: 600; }
#offline-banner { position: fixed; top: 0; left: 0; right: 0; z-index: 100000; margin: 0;
                  border-width: 4px; font-weight: 700; text-align: center; }
#review_video { width: 100%; height: max(280px, calc(100vh - 360px)); background: #000; }
/* Compact stats so the whole video fits on a 1280x720 projector. */
.bslib-value-box .card-body { padding: 0; }
.bslib-value-box .value-box-area { padding: 6px 14px; gap: 0; }
.bslib-value-box .value-box-title, .bslib-value-box .value-box-value { margin: 0; }
.bslib-value-box .value-box-area p { margin: 0; line-height: 1.25; }
.bslib-value-box .value-box-value { font-size: 1.6rem; }
.snapshot img { width: 100%; }
.steps { list-style: none; padding: 0; margin: 8px 0 0; }
.steps li { display: flex; gap: 10px; padding: 3px 8px; border: 2px solid transparent; }
.steps .state { flex: 0 0 8.5em; font-weight: 700; }
.steps .now, .steps .failed { border-color: #16232e; border-radius: 4px; }
.steps .waiting, .steps .notrun { color: #4a5661; }
.overall { height: 1.4rem; }
"""

JS = """
(function () {
  Shiny.addCustomMessageHandler("seek", function (message) {
    var video = document.getElementById("review_video");
    if (!video) return;
    if (video.readyState >= 1) video.currentTime = message.time;
    else video.dataset.seekTo = message.time;  // applied once metadata has loaded
  });
  // Media events do not bubble, so listen in the capture phase.
  document.addEventListener("loadedmetadata", function (event) {
    var video = event.target;
    if (video.id === "review_video" && video.dataset.seekTo !== undefined) {
      video.currentTime = Number(video.dataset.seekTo);
      delete video.dataset.seekTo;
    }
  }, true);
  // Tell the server when the user chooses a table row. The delay lets a changed
  // selection reach the server first.
  function rowChosen(event) {
    var keys = ["Enter", " ", "ArrowUp", "ArrowDown"];
    if (event.type === "keydown" && keys.indexOf(event.key) < 0) return;
    if (!event.target.closest("#findings_table tbody tr")) return;
    setTimeout(function () {
      Shiny.setInputValue("row_chosen", Date.now(), { priority: "event" });
    }, 150);
  }
  document.addEventListener("click", rowChosen, true);
  document.addEventListener("keydown", rowChosen, true);
  $(document).on("shiny:disconnected", function () {
    document.getElementById("offline-banner").hidden = false;
  });
})();
"""


def notice(text: str, kind: str = "", icon: str = "\u2139"):
    return ui.div(ui.span(icon, " ", aria_hidden="true"), text, class_=f"notice {kind}".strip())


def problem(text: str):
    return ui.div(notice(text, "problem", "\u26a0"), role="alert")


def sample_notice(run: Run):
    return notice(config.SAMPLE_NOTICE, "sample", "\u26a0") if run.sample else None


def partial_notice(run: Run):
    if run.declared_s is None:
        return None
    return problem(partial_warning(run.result.stats["duration_s"], run.declared_s))


def format_wait(seconds: float) -> str:
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes} min {secs} s" if minutes else f"{secs} s"


def time_left(elapsed: float, value: float) -> float | None:
    """Rough estimate, only once there is enough to base it on."""
    if elapsed < 3 or value <= 0.15 or value >= 1:
        return None
    return elapsed * (1 - value) / value


STEP_STATES = {
    "done": ("\u2713", "Done"),
    "now": ("\u25b6", "In progress"),
    "waiting": ("\u25cb", "Waiting"),
    "failed": ("\u2716", "Failed"),
    "notrun": ("\u2013", "Not run"),
}


def progress_panel(run: Run, elapsed: float, error_text: str | None = None):
    """Overall bar plus every step and its state."""
    value = run.progress.get()
    steps = pipeline.steps_for(run.sample)
    current_step = pipeline.step_index(value, run.sample)
    failed = error_text is not None
    percent = int(value * 100)
    number = min(current_step + 1, len(steps))

    items = []
    for index, (_, label, _) in enumerate(steps):
        if index < current_step:
            state = "done"
        elif index == current_step:
            state = "failed" if failed else "now"
        else:
            state = "notrun" if failed else "waiting"
        icon, word = STEP_STATES[state]
        items.append(
            ui.tags.li(
                ui.span(ui.span(icon, " ", aria_hidden="true"), word, class_="state"),
                ui.div(
                    f"{index + 1}. {label}",
                    ui.div(error_text) if state == "failed" else None,
                ),
                class_=state,
            )
        )

    if failed:
        summary = f"Stopped at step {number} of {len(steps)}. Elapsed {format_wait(elapsed)}."
    elif current_step == len(steps):
        summary = f"All {len(steps)} steps done in {format_wait(elapsed)}."
    else:
        summary = f"Step {number} of {len(steps)}. Elapsed {format_wait(elapsed)}."
        left = time_left(elapsed, value)
        if left is not None:
            summary += f" Time left (estimate): about {format_wait(left)}."

    return ui.div(
        ui.p(ui.strong(f"{percent}% "), summary),
        ui.div(
            ui.div(class_="progress-bar", style=f"width: {percent}%; transition: none"),
            class_="progress overall",
            role="progressbar",
            aria_label="Analysis progress",
            aria_valuenow=str(percent),
            aria_valuemin="0",
            aria_valuemax="100",
        ),
        ui.tags.ol(*items, class_="steps", aria_label="Analysis steps"),
    )


def default_confidence() -> float:
    """The threshold chosen on validation data, if the model came with one."""
    try:
        info = detector.read_model_info()
    except pipeline.InvalidModelError as error:
        logging.error("Model information not usable: %s", error)
        return config.DEFAULT_CONF  # running an analysis reports the problem in the app
    return float((info or {}).get("confidence_threshold", config.DEFAULT_CONF))


def confidence_slider():
    value = default_confidence()
    # Finer steps only if the chosen threshold is not on the usual 0.05 grid.
    step = 0.05 if abs(value * 20 - round(value * 20)) < 1e-6 else 0.01
    return ui.input_slider(
        "conf", "Minimum model confidence score",
        min=min(0.05, value), max=max(0.95, value), value=value, step=step, width="100%",
    )  # fmt: skip


def ffmpeg_startup_warning():
    try:
        pipeline.find_ffmpeg()
    except pipeline.MissingFfmpegError as error:
        return problem(f"Missing ffmpeg: analysis cannot run. {error}")
    return None


app_ui = ui.page_navbar(
    ui.nav_panel(
        "Analyse",
        ui.layout_columns(
            ui.card(
                ui.input_file(
                    "video",
                    f"Video clip (up to {config.MAX_UPLOAD_MB} MB)",
                    accept=["video/*", ".mp4", ".mov", ".avi", ".mkv"],
                    width="100%",
                ),
                confidence_slider(),
                ui.input_checkbox(
                    "sample", "Sample mode: made-up example output, no model used", False,
                    width="100%",
                ),  # fmt: skip
                ui.input_action_button("run", "Run analysis", class_="btn-primary", disabled=True),
            ),
            ui.card(
                ui.card_header("Status"),
                # Only this hidden line is announced. The panel below redraws several
                # times a second, so it must not be a live region.
                ui.div(
                    ui.output_text("announcement"),
                    role="status",
                    aria_live="polite",
                    class_="visually-hidden",
                ),
                ui.output_ui("status"),
            ),
            col_widths=(5, 7),
        ),
    ),
    ui.nav_panel("Review", ui.output_ui("review")),
    ui.nav_panel("Report", ui.output_ui("report_tab")),
    title="Polyp review prototype",
    header=ui.TagList(
        ui.head_content(ui.tags.style(CSS)),
        ui.div(
            "\u26a0 Connection lost: the app server has stopped or cannot be reached. "
            "Restart the app, then reload this page.",
            id="offline-banner",
            class_="notice",
            role="alert",
            hidden=True,
        ),
        ui.div(
            notice(config.DISCLAIMER, "disclaimer", "\u26a0"),
            ffmpeg_startup_warning(),
            class_="container-fluid pt-2",
        ),
    ),
    footer=ui.tags.script(ui.HTML(JS)),
)


def server(input, output, session):
    latest = reactive.value(0)  # identifies the newest upload or run
    current = reactive.value(None)  # the finished Run for the current upload, if any
    stored = reactive.value(None)  # the uploaded clip: {"name", "path"}
    upload_path: Path | None = None
    active: Run | None = None  # the Run the task is working on

    @reactive.extended_task
    async def analysis_task(run: Run, path: Path):
        await asyncio.to_thread(analyse_upload, run, path)
        run.elapsed = time.monotonic() - run.started
        return run

    def end_session():
        # Reload or tab closed: stop the work and delete the clip once it is free.
        if active is not None:
            active.progress.cancelled.set()
        if upload_path is not None:
            uploads.discard(upload_path)

    session.on_ended(end_session)

    @reactive.calc
    def upload():
        return stored()

    def too_large(file) -> bool:
        return os.path.getsize(file["path"]) > config.MAX_UPLOAD_MB * 1024 * 1024

    def next_number() -> int:
        with reactive.isolate():
            number = latest() + 1
        latest.set(number)
        return number

    def is_stale(run: Run) -> bool:
        return run.number != latest()

    @reactive.effect
    @reactive.event(input.video)
    def take_upload():
        nonlocal upload_path
        next_number()
        current.set(None)
        if upload_path is not None:
            uploads.discard(upload_path)
        info = input.video()[0]
        upload_path = uploads.adopt(info["datapath"])
        stored.set({"name": info["name"], "path": upload_path})

    @reactive.effect
    def enable_run():
        file = upload()
        busy = analysis_task.status() == "running"
        ui.update_action_button("run", disabled=busy or file is None or too_large(file))

    @reactive.effect
    @reactive.event(input.run)
    def start():
        nonlocal active
        file = upload()
        # Guard against double clicks and stale buttons.
        if file is None or too_large(file) or analysis_task.status() == "running":
            return
        number = next_number()
        current.set(None)
        active = Run(number, file["name"], float(input.conf()), bool(input.sample()))
        uploads.hold(file["path"])
        analysis_task.invoke(active, file["path"])

    @reactive.effect
    def collect():
        if analysis_task.status() != "success":
            return
        run = analysis_task.value()
        if not is_stale(run):
            current.set(run)

    spoken = reactive.value("")  # what screen readers hear

    @reactive.effect
    def announce():
        if analysis_task.status() == "running":
            reactive.invalidate_later(0.3)
            if is_stale(active):
                return
            steps = pipeline.steps_for(active.sample)
            index = min(pipeline.step_index(active.progress.get(), active.sample), len(steps) - 1)
            message = f"Step {index + 1} of {len(steps)}: {steps[index][1]}."
        else:
            run = current()
            if run is None:
                message = ""
            elif run.error is None:
                message = "Analysis finished."
                if run.declared_s is not None:
                    message += " Warning: only part of this video was analysed."
            else:
                steps = pipeline.steps_for(run.sample)
                index = pipeline.step_index(run.progress.get(), run.sample)
                message = f"Analysis failed at step {index + 1}: {steps[index][1]}."
        with reactive.isolate():
            if message != spoken():
                spoken.set(message)

    @render.text
    def announcement():
        return spoken()

    STALE = (
        "An earlier analysis is still finishing and its results will be discarded. "
        "Wait until Run analysis is available, then press it."
    )

    @render.ui
    def status():
        file = upload()
        if analysis_task.status() == "running":
            reactive.invalidate_later(0.3)
            if is_stale(active):
                return ui.TagList(sample_notice(active), notice(STALE))
            elapsed = time.monotonic() - active.started
            return ui.TagList(
                sample_notice(active),
                ui.p(f"Analysing {active.source_name}. Keep this page open."),
                progress_panel(active, elapsed),
            )
        if file is None:
            return notice("No video uploaded. Choose a video clip, then press Run analysis.")
        if too_large(file):
            size = os.path.getsize(file["path"]) / (1024 * 1024)
            return problem(
                f"File too large ({size:.0f} MB; the limit is {config.MAX_UPLOAD_MB} MB). "
                "Trim or compress the clip and upload it again."
            )
        run = current()
        if run is None:
            return notice(f"{file['name']} is ready. Press Run analysis.")
        return outcome(run)

    def error_text(run: Run) -> str:
        error = run.error
        if isinstance(error, pipeline.MissingModelError):
            return (
                f"Missing model: no analysis was run. {error} "
                "To see made-up example output instead, tick Sample mode and run again."
            )
        if isinstance(error, pipeline.InvalidModelError):
            return (
                f"Invalid model: no analysis was run. {error} "
                "To see made-up example output instead, tick Sample mode and run again."
            )
        if isinstance(error, pipeline.UnreadableVideoError):
            return (
                f"Unreadable video: {run.source_name} could not be read. "
                "Upload a different file, for example an MP4 or AVI."
            )
        if isinstance(error, pipeline.MissingFfmpegError):
            return f"Missing ffmpeg: no annotated video could be made. {error}"
        if isinstance(error, pipeline.EncodingError):
            return (
                "Video encoding failed: the annotated video could not be written. Check "
                "free disk space and that ffmpeg includes libx264, then run again. Details "
                "are in the terminal window running the app."
            )
        return (
            "Unexpected error: the analysis stopped. Press Run analysis to try again. "
            "If it repeats, check the terminal window running the app."
        )

    def outcome(run: Run):
        if run.error is not None:
            return ui.TagList(
                sample_notice(run), progress_panel(run, run.elapsed, error_text(run))
            )
        if not run.result.findings:
            message = notice(
                f"{config.NO_REGIONS} (Model confidence score {run.conf:.2f} or above.) Review "
                "the whole video, or lower the threshold and run again."
            )
        elif run.declared_s is None:
            message = notice("Analysis finished. Open the Review tab.", icon="\u2713")
        else:
            message = notice("Finished with a warning. Open the Review tab.", icon="\u26a0")
        return ui.TagList(
            sample_notice(run),
            partial_notice(run),
            message,
            progress_panel(run, run.elapsed),
        )

    def finished_run() -> Run | None:
        run = current()
        return run if run is not None and run.result is not None else None

    def no_results(tab: str):
        if analysis_task.status() == "running":
            if is_stale(active):
                return ui.TagList(sample_notice(active), notice(STALE))
            return ui.TagList(
                sample_notice(active),
                notice(f"Analysis is running. {tab} will appear here when it finishes."),
            )
        run = current()
        if run is not None and run.error is not None:
            return ui.TagList(
                sample_notice(run),
                problem("The last analysis did not finish. See the Analyse tab."),
            )
        return notice("Nothing to show yet. Upload a video and run it on the Analyse tab.")

    def url(path) -> str:
        return "outputs/" + path.relative_to(config.OUTPUTS_DIR).as_posix()

    @render.ui
    def review():
        run = finished_run()
        if run is None:
            return no_results("The video and flagged regions")
        stats = run.result.stats
        poor = stats["poor_quality_pct"]
        if run.result.findings:
            findings = ui.TagList(
                ui.p("Select a row to jump to that moment in the video."),
                ui.output_data_frame("findings_table"),
            )
        else:
            findings = notice(
                f"{config.NO_REGIONS} Watch the whole video, or lower the threshold and run again."
            )
        return ui.TagList(
            sample_notice(run),
            partial_notice(run),
            ui.layout_column_wrap(
                ui.value_box("Flagged regions", str(len(run.result.findings)),
                             f"Model confidence score {run.conf:.2f} or above"),
                ui.value_box(config.QUALITY_LABEL, f"{'\u26a0 ' if poor > 0 else ''}{poor:.1f}%",
                             "Frames flagged for blur, glare or no picture" if poor > 0
                             else "No frames flagged for blur, glare or no picture. "
                             "This does not mean the view was adequate."),
                ui.value_box("Video length", format_time(stats["duration_s"]),
                             f"{stats['frames']} frames"),
                ui.value_box("Processing speed", f"{stats['processing_fps']:.1f}",
                             "frames per second"),
                width=1 / 4,
                fill=False,
            ),  # fmt: skip
            ui.layout_columns(
                ui.tags.video(
                    id="review_video",
                    src=url(run.result.video_path),
                    controls=True,
                    preload="auto",
                ),
                ui.div(findings),
                col_widths=(7, 5),
            ),
        )

    @render.data_frame
    def findings_table():
        run = finished_run()
        if run is None or not run.result.findings:
            return None
        table = pd.DataFrame(
            {
                "Region": [f"#{f.id}" for f in run.result.findings],
                "From": [format_time(f.start_s) for f in run.result.findings],
                "To": [format_time(f.end_s) for f in run.result.findings],
                "Model confidence score": [f"{f.confidence:.2f}" for f in run.result.findings],
            }
        )
        return render.DataGrid(table, selection_mode="row", width="100%", summary=False)

    # Seek only on something the user does in the table (see rowChosen in JS), never on
    # the selection value alone: a table redrawn for a new result sends its old selection
    # again, and picking the selected row once more changes nothing.
    @reactive.effect
    @reactive.event(input.row_chosen)
    async def seek_to_chosen_row():
        run = finished_run()
        rows = findings_table.cell_selection()["rows"]
        if run is None or not rows or rows[0] >= len(run.result.findings):
            return
        finding = run.result.findings[rows[0]]
        await session.send_custom_message("seek", {"time": finding.best_frame_s})

    @render.ui
    def report_tab():
        run = finished_run()
        if run is None:
            return no_results("Snapshots and the report download")
        cards = [
            ui.card(
                ui.card_header(f"Possible polyp #{f.id}" + (" (SAMPLE DATA)" if run.sample else "")),
                ui.tags.img(src=url(f.snapshot_path), alt=f"Snapshot of flagged region {f.id}"),
                ui.p(
                    f"Seen {format_time(f.start_s)} to {format_time(f.end_s)}; snapshot at "
                    f"{format_time(f.best_frame_s)}. Model confidence score {f.confidence:.2f}."
                ),
                class_="snapshot",
                fill=False,
            )
            for f in run.result.findings
        ]
        if cards:
            body = ui.layout_column_wrap(*cards, width=1 / 3, fill=False)
        else:
            body = notice(
                f"{config.NO_REGIONS} There are no snapshots. You can still download the report."
            )
        return ui.TagList(
            sample_notice(run),
            partial_notice(run),
            ui.p(ui.download_button("download_report", "Download report (HTML)")),
            body,
        )

    def report_name() -> str:
        run = finished_run()
        return "SAMPLE_DATA_report.html" if run and run.sample else "review_report.html"

    @render.download_button(filename=report_name, media_type="text/html")
    def download_report():
        run = finished_run()
        if run is not None:
            if not all(f.snapshot_path.is_file() for f in run.result.findings):
                ui.notification_show(
                    "Some snapshot files are no longer on disk, so the report is missing "
                    "them. Run the analysis again.",
                    type="warning",
                    duration=None,
                )
            yield build_report(run.result, run.conf, run.sample, run.declared_s)


config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
# Remove only what an earlier, no longer running instance of this app left half done.
uploads.remove_leftovers()
pipeline.remove_abandoned_runs()
atexit.register(uploads.close)
# Only the outputs folder is exposed. Starlette serves Range requests for video seeking.
app = App(app_ui, server, static_assets={"/outputs": config.OUTPUTS_DIR})
