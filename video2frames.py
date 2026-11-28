"""Extract every k-th frame of a video as time-ordered JPEG images.

The video is decoded once, front to back, and source frames 0, k, 2k, ...
are saved as ``000000.jpg``, ``000001.jpg``, ..., so file order is time
order. Training reads the frames as images and can subsample them further:
every 4th file of a ``--step 4`` extraction is every 16th source frame.

The output folder also gets a ``meta.json`` that records the source video,
both frame rates, and how files map to source frames and times. Frames are
written to ``<output_dir>.tmp`` and the folder is renamed only after all
checks pass, so an interrupted run never leaves a partial dataset; the next
run removes the leftover ``.tmp`` folder.

Requires ``ffmpeg`` and ``ffprobe`` on the PATH.

Example:
    python video2frames.py --video /path/to/venice.mp4 --step 4
"""

import argparse
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path

from utils import format_duration

FILENAME_FORMAT = "%06d.jpg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract video frames")
    parser.add_argument(
        "--video", type=str, required=True, help="Source video file."
    )
    parser.add_argument(
        "--step",
        type=int,
        default=4,
        help="Keep every step-th source frame.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Output height in pixels (default: the source height). The "
        "width keeps the aspect ratio.",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=2,
        help="ffmpeg JPEG quality from 2 to 31; lower is better.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output folder (default: <video folder>/<video name>"
        "_step<step>_<height>p).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output folder from a previous run.",
    )
    args = parser.parse_args()
    if args.step < 1:
        parser.error("--step must be at least 1.")
    if not 2 <= args.quality <= 31:
        parser.error("--quality must be between 2 and 31.")
    return args


def probe(path):
    """Return ffprobe's fields for the first video stream and the file."""
    command = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,avg_frame_rate"
        ":format=duration,size",
        "-of", "json",
        str(path),
    ]
    result = subprocess.run(
        command, check=True, capture_output=True, text=True
    )
    fields = json.loads(result.stdout)
    if not fields.get("streams"):
        raise ValueError(f"No video stream in {path}.")
    return fields["streams"][0], fields["format"]


def ffmpeg_version():
    """Return ffmpeg's version string and its (major, minor) numbers."""
    result = subprocess.run(
        ["ffmpeg", "-version"], check=True, capture_output=True, text=True
    )
    version = result.stdout.splitlines()[0].split(" Copyright")[0]
    # Git builds report no release number; treat them as recent.
    match = re.match(r"ffmpeg version n?(\d+)\.(\d+)", version)
    numbers = (int(match[1]), int(match[2])) if match else None
    return version, numbers


def passthrough_option(version_numbers):
    """Return the ffmpeg option that writes only the selected frames."""
    # ffmpeg 5.1 renamed -vsync to -fps_mode.
    if version_numbers is not None and version_numbers < (5, 1):
        return ["-vsync", "0"]
    return ["-fps_mode", "passthrough"]


def is_extraction_folder(folder):
    """Whether ``folder`` only holds files this script writes."""
    return all(
        path.name == "meta.json" or path.suffix == ".jpg"
        for path in folder.iterdir()
    )


def main():
    start_time = time.perf_counter()
    args = parse_args()

    video = Path(args.video).resolve()
    stream, container = probe(video)
    source_fps = Fraction(stream["r_frame_rate"])
    if stream["r_frame_rate"] != stream["avg_frame_rate"]:
        print(
            "Warning: the frame rate may not be constant; the frame times "
            "in meta.json assume that it is.",
            file=sys.stderr,
        )
    source_height = int(stream["height"])
    height = args.height or source_height
    fps = source_fps / args.step

    if args.output_dir:
        output_dir = Path(args.output_dir).resolve()
    else:
        name = f"{video.stem}_step{args.step}_{height}p"
        output_dir = video.parent / name
    if output_dir.exists():
        if not args.overwrite:
            sys.exit(
                f"{output_dir} already exists; pass --overwrite to replace it."
            )
        if not is_extraction_folder(output_dir):
            sys.exit(
                f"{output_dir} holds files other than frames and meta.json; "
                "not replacing it."
            )

    # Extract into a temporary folder that is renamed after the checks.
    tmp_dir = output_dir.with_name(output_dir.name + ".tmp")
    if tmp_dir.exists():
        if not is_extraction_folder(tmp_dir):
            sys.exit(f"{tmp_dir} holds unexpected files; remove it first.")
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    # Keep source frames 0, step, 2 * step, ... in display order.
    filters = [f"select=not(mod(n\\,{args.step}))"]
    if height != source_height:
        # A width of -2 keeps the aspect ratio with an even width.
        filters.append(f"scale=-2:{height}")
    version, version_numbers = ffmpeg_version()

    def ffmpeg_command(folder):
        return [
            "ffmpeg", "-hide_banner", "-v", "error", "-stats",
            "-i", str(video),
            "-vf", ",".join(filters),
            *passthrough_option(version_numbers),
            "-q:v", str(args.quality),
            "-start_number", "0",
            str(folder / FILENAME_FORMAT),
        ]

    print(
        f"Extracting every {args.step} frame(s) of {video.name}: "
        f"{float(source_fps):.3f} fps -> {float(fps):.3f} fps, "
        f"height {height}, into {output_dir}"
    )
    subprocess.run(ffmpeg_command(tmp_dir), check=True)

    # Check the frame count against the duration.
    frames = sorted(tmp_dir.glob("*.jpg"))
    duration = float(container["duration"])
    expected = math.ceil(duration * source_fps / args.step)
    if abs(len(frames) - expected) > 1:
        raise RuntimeError(
            f"Extracted {len(frames)} frames, expected about {expected}."
        )

    # Check that the first and last frames decode at the expected size.
    sizes = set()
    for frame in (frames[0], frames[-1]):
        frame_stream, _ = probe(frame)
        sizes.add((int(frame_stream["width"]), int(frame_stream["height"])))
    if len(sizes) != 1 or next(iter(sizes))[1] != height:
        raise RuntimeError(f"Unexpected frame sizes {sizes}.")
    width = next(iter(sizes))[0]

    meta = {
        "source_video": str(video),
        "source_size_bytes": int(container["size"]),
        "source_codec": stream["codec_name"],
        "source_width": int(stream["width"]),
        "source_height": source_height,
        "source_fps": str(source_fps),
        "source_fps_float": float(source_fps),
        "source_duration_s": duration,
        "step": args.step,
        "fps": str(fps),
        "fps_float": float(fps),
        "width": width,
        "height": height,
        "num_frames": len(frames),
        "jpeg_quality": args.quality,
        "filename_format": FILENAME_FORMAT,
        "frame_rule": "file i is source frame i * step, shown at "
        "i * step / source_fps seconds",
        "ffmpeg_version": version,
        "ffmpeg_command": shlex.join(ffmpeg_command(output_dir)),
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    with open(tmp_dir / "meta.json", "w") as file:
        json.dump(meta, file, indent=2)
    size_gb = sum(frame.stat().st_size for frame in frames) / 2**30

    # Replace a previous extraction only now that this one succeeded.
    if output_dir.exists():
        shutil.rmtree(output_dir)
    tmp_dir.rename(output_dir)

    print(
        f"Saved {len(frames)} frames ({width}x{height}, "
        f"{float(fps):.3f} fps, {size_gb:.2f} GiB) to {output_dir} in "
        f"{format_duration(time.perf_counter() - start_time)}."
    )


if __name__ == "__main__":
    main()
