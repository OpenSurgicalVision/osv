"""Is a submission's output in the format the task asks for? (benchmark/llm_scene_v1/TASK.md)

RESEARCH USE ONLY - NOT FOR CLINICAL USE.

The kit carries this very file, so the model under test runs the check the organiser runs: only
the standard library, numpy and Pillow, and ``ffprobe`` for the video. It checks format, not
quality, and says nothing about the score.

    python check.py images --spec spec.json --jobs jobs.jsonl --out OUT [--again OUT2]
    python check.py video  --spec spec.json --video video.json --out OUT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

#: Levels (of 255) two renders of one job may differ by on average: a GPU's last bits.
SAME_IMAGE_LEVELS = 1.0
#: An image with less spread than this (standard deviation, levels) shows nothing.
FLAT_IMAGE_LEVELS = 4.0
MIN_CLASSES = 3


def _open(path: Path, size: tuple[int, int], modes: tuple[str, ...]) -> np.ndarray | str:
    """The pixels, or what is wrong with the file."""
    if not path.is_file():
        return f"{path.name}: missing"
    with Image.open(path) as image:
        if image.size != size:
            return f"{path.name}: {image.size[0]}x{image.size[1]}, not {size[0]}x{size[1]}"
        if image.mode not in modes:
            return f"{path.name}: mode {image.mode}, not {' or '.join(modes)}"
        return np.asarray(image)


def _camera(path: Path, job: dict[str, Any]) -> list[str]:
    if not path.is_file():
        return [f"{path.name}: missing"]
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        return [f"{path.name}: not JSON ({error})"]
    wrong = [k for k in ("id", "subject", "seed", "phase") if record.get(k) != job[k]]
    wrong += [k for k in ("fx", "fy", "cx", "cy") if not isinstance(record.get(k), (int, float))]
    return [f"{path.name}: {', '.join(wrong)} missing or not the job's"] if wrong else []


def check_frame(out: Path, job: dict[str, Any], spec: dict[str, Any]) -> tuple[list[str], float]:
    """What is wrong with one job's files, and the share of its pixels marked ``ignore``."""
    frame, name = spec["frame"], str(job["id"])
    size = (frame["width"], frame["height"])
    image = _open(out / f"{name}.png", size, ("RGB",))
    mask = _open(out / f"{name}_class.png", size, ("L", "P"))
    depth = _open(out / f"{name}_depth.png", size, ("I;16", "I"))
    errors = [x for x in (image, mask, depth) if isinstance(x, str)]
    errors += _camera(out / f"{name}.json", job)
    if (out / f"{name}_clean.png").exists():
        clean = _open(out / f"{name}_clean.png", size, ("RGB",))
        errors += [clean] if isinstance(clean, str) else []
    if isinstance(image, np.ndarray) and image.std() < FLAT_IMAGE_LEVELS:
        errors.append(f"{name}.png: nothing to see (flat)")
    if not isinstance(mask, np.ndarray):
        return errors, 0.0
    known = {int(k) for k in frame["classes"]} | {frame["ignore"]}
    found = {int(v) for v in np.unique(mask)}
    if found - known:
        errors.append(f"{name}_class.png: unknown class ids {sorted(found - known)}")
    if len(found - {0, frame["ignore"]}) < MIN_CLASSES:
        errors.append(f"{name}_class.png: fewer than {MIN_CLASSES} classes in view")
    if isinstance(depth, np.ndarray):
        surface = (mask != 0) & (mask != frame["ignore"])
        if surface.any() and (depth[surface] == 0).mean() > 0.001:
            errors.append(f"{name}_depth.png: no depth where the mask has a surface")
    return errors, float((mask == frame["ignore"]).mean())


def _same(out: Path, again: Path, name: str) -> list[str]:
    """Two renders of one job: labels equal, the image equal but for rounding."""
    errors = []
    for part in ("_class", "_depth"):
        a, b = (np.asarray(Image.open(d / f"{name}{part}.png")) for d in (out, again))
        if a.shape != b.shape or (a != b).any():
            errors.append(f"{name}{part}.png: a second run gave another one")
    a, b = (np.asarray(Image.open(d / f"{name}.png"), np.float32) for d in (out, again))
    if a.shape != b.shape or np.abs(a - b).mean() > SAME_IMAGE_LEVELS:
        errors.append(f"{name}.png: a second run gave another image")
    return errors


def check_images(
    out: Path, jobs: list[dict[str, Any]], spec: dict[str, Any], again: Path | None = None
) -> list[str]:
    done = [j for j in jobs if (out / f"{j['id']}.png").is_file()]
    errors: list[str] = []
    ignored: list[float] = []
    seen: dict[str, str] = {}
    missing = 1 - len(done) / max(len(jobs), 1)
    if missing > spec["dataset"]["max_missing_share"]:
        errors.append(f"{len(jobs) - len(done)} of {len(jobs)} jobs have no image")
    for job in done:
        wrong, share = check_frame(out, job, spec)
        errors += wrong
        ignored.append(share)
        digest = hashlib.sha256((out / f"{job['id']}.png").read_bytes()).hexdigest()
        if digest in seen:
            errors.append(f"{job['id']}.png: the same image as {seen[digest]}.png")
        seen.setdefault(digest, job["id"])
        if again is not None and not wrong and (again / f"{job['id']}.png").is_file():
            errors += _same(out, again, str(job["id"]))
    if ignored and np.mean(ignored) > spec["frame"]["max_ignore_share"]:
        errors.append(f"{np.mean(ignored):.1%} of all pixels are marked ignore")
    return errors


def probe(path: Path) -> dict[str, Any]:
    """``ffprobe``'s streams and format, frames counted."""
    command = ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-show_format",
               "-of", "json", str(path)]  # fmt: skip
    done = subprocess.run(command, capture_output=True, text=True)
    return dict(json.loads(done.stdout)) if done.returncode == 0 else {}


def _stream_errors(path: Path, spec: dict[str, Any]) -> list[str]:
    streams = probe(path).get("streams", [])
    videos = [s for s in streams if s.get("codec_type") == "video"]
    if len(videos) != 1:
        return [f"{path.name}: not one video stream"]
    frames = spec["video"]["seconds"] * spec["video"]["fps"]
    wanted = {
        "codec_name": "h264",
        "pix_fmt": "yuv420p",
        "width": spec["frame"]["width"],
        "height": spec["frame"]["height"],
        "r_frame_rate": f"{spec['video']['fps']}/1",
        "nb_read_frames": str(frames),
    }
    errors = [
        f"{path.name}: {key} is {videos[0].get(key)}, not {value}"
        for key, value in wanted.items()
        if videos[0].get(key) != value
    ]
    return errors + ([f"{path.name}: has sound"] if len(streams) > 1 else [])


def check_video(out: Path, video: dict[str, Any], spec: dict[str, Any]) -> list[str]:
    path, masks = out / f"{video['id']}.mp4", out / f"{video['id']}_class"
    if not path.is_file():
        return [f"{path.name}: missing"]
    errors = _stream_errors(path, spec)
    fps, frames = spec["video"]["fps"], spec["video"]["seconds"] * spec["video"]["fps"]
    size = (spec["frame"]["width"], spec["frame"]["height"])
    present: list[set[int]] = []
    for i in range(frames):
        mask = _open(masks / f"{i:04d}.png", size, ("L", "P"))
        if isinstance(mask, str):
            return [*errors, f"{masks.name}/{mask}"]
        present.append({int(v) for v in np.unique(mask)})
    ids = {name: int(k) for k, name in spec["frame"]["classes"].items()}
    for scene in spec["video"]["storyboard"]:
        first, last = (round(t * fps) for t in scene["span"])
        for name in scene["classes"]:
            share = np.mean([ids[name] in p for p in present[first:last]])
            if share < scene["share"]:
                errors.append(f"{scene['what']}: {name} in view in {share:.0%} of its frames")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="check a submission's output (format only)")
    parser.add_argument("what", choices=["images", "video"])
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, help="images: the jobs that were rendered")
    parser.add_argument("--again", type=Path, help="images: a second run of some of the jobs")
    parser.add_argument("--video", type=Path, help="video: the request that was rendered")
    args = parser.parse_args(argv)
    spec = json.loads(args.spec.read_text())
    if args.what == "images":
        if args.jobs is None:
            parser.error("images needs --jobs")
        jobs = [json.loads(line) for line in args.jobs.read_text().splitlines() if line.strip()]
        errors = check_images(args.out, jobs, spec, args.again)
    else:
        if args.video is None:
            parser.error("video needs --video")
        errors = check_video(args.out, json.loads(args.video.read_text()), spec)
    print("\n".join(errors) if errors else f"{args.what}: ok")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
