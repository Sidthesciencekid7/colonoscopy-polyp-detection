"""Make demo copies of the clips with the burned-in date and time covered.

Usage: python polyp/mask_demo.py SOURCE_FOLDER [--out FOLDER]

The originals are only read. The box position is for the four 720x576 HyperKvasir
demo clips listed in docs/safety.md; any other file is refused.
"""

import argparse
import shutil
import subprocess
from pathlib import Path

import config
import pipeline

BOX = "x=48:y=165:w=153:h=101"  # covers x 48-200, y 165-265
MASK = ("1_main_single_polyp.avi", "2_hard_four_polyps.avi", "3_normal_colon.avi")
COPY = ("4_poor_prep.avi",)  # has no date or time


def mask(ffmpeg: str, source: Path, target: Path) -> None:
    command = [
        ffmpeg, "-y", "-loglevel", "error", "-i", str(source),
        "-vf", f"drawbox={BOX}:color=black:t=fill",
        "-an", "-fps_mode", "passthrough",  # same frames, same timing
        "-c:v", "libx264", "-preset", "slow", "-crf", "10", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(target),
    ]  # fmt: skip
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="folder holding the original clips")
    parser.add_argument("--out", type=Path, default=config.OUTPUTS_DIR / "demo_clips")
    args = parser.parse_args()

    missing = [name for name in MASK + COPY if not (args.source / name).is_file()]
    if missing:
        parser.error(f"not found in {args.source}: {', '.join(missing)}")
    if args.out.resolve() == args.source.resolve():
        parser.error("the output folder must not be the source folder")
    args.out.mkdir(parents=True, exist_ok=True)

    ffmpeg = pipeline.find_ffmpeg()
    for name in MASK:
        target = args.out / Path(name).with_suffix(".mp4").name
        mask(ffmpeg, args.source / name, target)
        print(f"masked  {target}")
    for name in COPY:
        shutil.copyfile(args.source / name, args.out / name)
        print(f"copied  {args.out / name}")


if __name__ == "__main__":
    main()
