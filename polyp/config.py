"""All thresholds and paths. Paths are relative to this file."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

# For the faster 416 px exports, change "models" to "models_416".
# The model counts as present if any of these exist (OpenVINO folder or ONNX file).
MODEL_PATHS = (MODELS_DIR / "best_openvino_model", MODELS_DIR / "best.onnx")

# ffmpeg is found on PATH; set this environment variable to point at another copy.
FFMPEG_ENV_VAR = "POLYP_FFMPEG"
FFMPEG_PRESET = "veryfast"

# Progress steps in order: (key, label, start). Each step runs from its start to the
# next step's start; the last one ends at 1.0. Starts are roughly proportional to time
# measured on an 18 s 720x576 clip; the real-mode ones with a stand-in model of the same
# size as the polyp model, at 640 px.
SAMPLE_STEPS = (
    ("check", "Check ffmpeg and the video", 0.0),
    ("frames", "Draw sample outlines on frames", 0.05),
    ("snapshots", "Save snapshots", 0.87),
    ("encode", "Encode the video", 0.88),
)
REAL_STEPS = (
    ("load_model", "Load the model", 0.0),
    ("check", "Check ffmpeg and the video", 0.02),
    ("frames", "Analyse frames", 0.03),
    ("confirm", "Check flags across frames", 0.84),
    ("draw", "Draw outlines on the video", 0.842),
    ("snapshots", "Save snapshots", 0.95),
    ("encode", "Encode the video", 0.952),
)

MAX_UPLOAD_MB = 500
DEFAULT_CONF = 0.4
FALLBACK_FPS = 25.0  # used when the clip does not report a usable frame rate
MAX_FRAMES = 500_000  # about 5.5 hours at 25 fps; bounds every read and write loop
MAX_OUTPUT_FPS = 60.0  # upper limit when resampling a variable-frame-rate clip
PARTIAL_TOLERANCE_S = 0.5  # shortfall against the declared length that triggers a warning

# --- Real analysis -------------------------------------------------------------
MODEL_INFO_NAME = "model_info.json"  # sits beside the model files
ALLOW_SMOKE_MODEL = False  # the notebook's 3-epoch smoke test model is refused
CLASS_NAME = "polyp"  # the only class that is ever reported
NMS_IOU = 0.5  # used if model_info.json does not give one; matches training/train.ipynb
MAX_DET = 100
FRAME_STRIDE = 2  # run the model on every Nth frame; skipped frames reuse the last overlay
CONFIRM_WINDOW = 8  # a track is confirmed if it appears in at least CONFIRM_HITS
CONFIRM_HITS = 5  # of CONFIRM_WINDOW consecutive PROCESSED frames
TRACK_MATCH_THRESH = 0.8  # ByteTrack: matching limit (Ultralytics default)
TRACK_BUFFER = 30  # ByteTrack: processed frames a lost track is remembered (Ultralytics default)
SNAPSHOT_CONF_MARGIN = 0.05  # "near" a track's maximum confidence

# Quality warnings, measured on clean_frame's picture. Not used in sample mode.
# STILL UNCALIBRATED: the two thresholds mark the worst 5% of the 1321 cleaned TRAINING
# pictures of package build 11 (blur: 5th percentile; glare: 95th; 2026-12-27). That is not
# a clinical calibration, and nobody has judged which pictures really are too poor. Stills
# chosen for a dataset are sharper than video frames and are encoded differently, so expect
# more blur warnings on video. No demo clip or test image was used to set them.
QUALITY_WIDTH = 640  # frames are resized to this width before measuring
LIT_LEVEL = 30  # grey level above this belongs to the picture, not the black surround
BLUR_THRESHOLD = 12.7  # variance of the Laplacian below this is blurry
GLARE_PIXEL_LEVEL = 245  # grey level counted as near-saturated (not derived from data)
GLARE_THRESHOLD = 0.034  # share of near-saturated picture pixels above this is glare
# What is left out of both measurements (also uncalibrated):
BLANK_LEVEL = 5  # grey level counted as blanked (black boxes, compression noise allowed)
BLANK_KERNEL = 9  # black patches smaller than this (pixels) stay part of the picture
EDGE_KERNEL = 15  # the picture is shrunk by this, to stay away from its edges

DISCLAIMER = (
    "Research prototype exploring decision support. Not a diagnostic tool and not an approved "
    "medical device. It has not been clinically validated. It can miss polyps and flag things "
    "that are not polyps. Do not use it for patient care or any medical decision."
)
NO_REGIONS = "No regions flagged. This does not mean no polyp is present."
QUALITY_LABEL = "Image quality warning (uncalibrated)"
PARTIAL_WARNING = (
    "Only part of this video was analysed: the first {analysed} of {declared}. "
    "The rest could not be read and has not been reviewed."
)
SAMPLE_NOTICE = (
    "SAMPLE DATA: the outlines, model confidence scores and image quality warnings are made-up examples. "
    "No model has looked at this video."
)

# Made-up findings for sample mode. Times are fractions of the clip length;
# centre and radius are fractions of the frame size.
SAMPLE_FINDINGS = (
    {"start": 0.08, "end": 0.28, "confidence": 0.86, "centre": (0.34, 0.45), "radius": (0.11, 0.13)},
    {"start": 0.42, "end": 0.60, "confidence": 0.64, "centre": (0.66, 0.58), "radius": (0.09, 0.10)},
    {"start": 0.72, "end": 0.92, "confidence": 0.77, "centre": (0.48, 0.38), "radius": (0.13, 0.11)},
)
SAMPLE_QUALITY = (
    {"start": 0.30, "end": 0.38, "text": "Image quality warning (uncalibrated): blur"},
    {"start": 0.62, "end": 0.69, "text": "Image quality warning (uncalibrated): glare"},
)
