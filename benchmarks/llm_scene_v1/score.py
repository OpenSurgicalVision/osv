"""The measured half of an entry's score card: seven numbers from its masks and frames.

RESEARCH USE ONLY - NOT FOR CLINICAL USE.

Everybody can run this file on their own result: the standard library, numpy, Pillow and ``ffmpeg``.
The same files give the same points. No model and no person takes part in it, and the points do not
say how well the images train a network: that is the main score, measured on real video.

    python score.py --spec spec.json --reference reference.json \
        --images OUT/images --film OUT/video/video.mp4 --masks OUT/video/video_class

EVALUATION.md says what each point means and where its limits come from. A change of a formula or of
a limit is a new ``VERSION``, and cards of different versions never stand in one table.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

VERSION = "card_v1"
#: A class is drawn, and the duct is in view, from this share of a frame's pixels (410 of them).
IN_VIEW = 0.001
#: full points, none: median step of mean brightness between two frames, in levels of 255.
STEADY = (0.25, 2.0)
#: full points, none: largest share of pixels that change class from one frame to the next. A cut
#: changes a quarter of the picture and more, a calm camera a few hundredths.
JUMP = (0.05, 0.30)
#: full points, none: share of the scope's view that is nearly white, in the film's worst second.
BURNT = (0.01, 0.10)
WHITE = 230  # of 255, in the darkest channel: 90 %, since some programs stop short of 255
#: full points, none: colour distance (CIE76). Mean real liver and wall are 7.8 apart, liver and fat 41.5.
COLOUR = (7.0, 40.0)
CLOSE_VIEW_SECONDS = 2.0
CRITERIA = ("story", "duct", "steady", "exposure", "classes", "shares", "colour")


def points(value: float, limits: tuple[float, float]) -> float:
    """10 at the first limit, 0 at the second, a straight line between."""
    full, none = limits
    return round(10 * min(max((none - value) / (none - full), 0.0), 1.0), 1)


def _linear(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float64) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lab(linear_rgb: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (D65) of linear sRGB."""
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])  # fmt: skip
    xyz = np.asarray(linear_rgb) @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)  # fmt: skip


def frames_of(film: Path, width: int, height: int) -> Iterator[np.ndarray]:
    command = ["ffmpeg", "-v", "error", "-i", str(film), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as run:
        assert run.stdout is not None
        size = width * height * 3
        while len(data := run.stdout.read(size)) == size:
            yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
    if run.returncode:
        raise SystemExit(f"ffmpeg cannot read {film}")


def film_measures(film: Path, masks: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """What the film shows. A frame that is not there shows nothing."""
    frame, video = spec["frame"], spec["video"]
    ids = {name: int(k) for k, name in frame["classes"].items()}
    fps, wanted = video["fps"], video["seconds"] * video["fps"]
    share = np.zeros((wanted, 256))
    light, burnt, jump, n = [], np.zeros(wanted), 0.0, 0
    before: np.ndarray | None = None
    for n, image in enumerate(frames_of(film, frame["width"], frame["height"]), 1):
        path = masks / f"{n - 1:04d}.png"
        if n > wanted or not path.is_file():
            n -= 1
            break
        mask = np.asarray(Image.open(path))
        share[n - 1] = np.bincount(mask.ravel(), minlength=256) / mask.size
        jump = max(jump, 0.0 if before is None else float((mask != before).mean()))
        before = mask
        light.append(float(image.mean()))
        burnt[n - 1] = (image[mask != 0].min(-1) >= WHITE).mean() if (mask != 0).any() else 0.0
    story = {}
    for part in video["storyboard"]:
        first, last = (round(t * fps) for t in part["span"])
        seen = [float((share[first:last, ids[c]] > 0).mean()) for c in part["classes"]]
        story[part["what"]] = round(min(min(s / part["share"], 1.0) for s in seen), 3)
    close = share[wanted - round(CLOSE_VIEW_SECONDS * fps) :, ids["cystic_duct"]]
    seconds = burnt[: max(n // fps, 1) * fps].reshape(-1, fps).mean(1) if n >= fps else burnt[:1]
    return {
        "frames": n,
        "story": story,
        "duct_close_view": round(float((close >= IN_VIEW).mean()), 3),
        "duct_frames": int((share[:, ids["cystic_duct"]] >= IN_VIEW).sum()),
        "duct_largest_share": round(float(share[:, ids["cystic_duct"]].max()), 4),
        "brightness_step": round(float(np.median(np.abs(np.diff(light)))), 3) if n > 1 else None,
        "largest_jump": round(jump, 3),
        "burnt_worst_second": round(max(seconds.tolist()), 4),
        "classes": sorted(c for c, k in ids.items() if k and (share[:, k] >= IN_VIEW).any()),
    }


def still_measures(images: Path, spec: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """The stills against averages over real training frames, class by class."""
    names = {int(k): name for k, name in spec["frame"]["classes"].items()}
    share, light, pixels = np.zeros(256), np.zeros((256, 3)), np.zeros(256)
    drawn: set[str] = set()
    duct_images = 0
    files = sorted(p for p in images.glob("*_class.png"))
    for path in files:
        mask = np.asarray(Image.open(path))
        image = np.asarray(Image.open(path.with_name(path.name.replace("_class", ""))))[..., :3]
        count = np.bincount(mask.ravel(), minlength=256)
        share += count / mask.size / len(files)
        linear = _linear(image)
        for k in np.flatnonzero(count).tolist():
            light[k] += linear[mask == k].sum(0)
        pixels += count
        seen = {names[k] for k in names if k and count[k] / mask.size >= IN_VIEW}
        drawn |= seen
        duct_images += "cystic_duct" in seen
    kept = [k for k in names if k]
    real = np.array([reference["classes"].get(names[k], {}).get("share", 0.0) for k in kept])
    ours = share[kept]
    off = 1.0 if not ours.sum() else 0.5 * float(np.abs(ours / ours.sum() - real / real.sum()).sum())  # fmt: skip
    distance = {}
    for k in kept:
        if pixels[k] and share[k] >= IN_VIEW and names[k] in reference["classes"]:
            there = np.array(reference["classes"][names[k]]["linear_rgb"])
            distance[names[k]] = round(float(np.linalg.norm(lab(light[k] / pixels[k]) - lab(there))), 1)  # fmt: skip
    weight = {n: float(share[k]) for k, n in names.items() if n in distance}
    mean = sum(distance[n] * weight[n] for n in distance) / sum(weight.values()) if distance else None  # fmt: skip
    return {
        "images": len(files),
        "classes": sorted(drawn),
        "duct_images": duct_images,
        "share": {names[k]: round(float(share[k]), 4) for k in kept},
        "shares_off": round(off, 3),
        "colour_distance": distance,
        "colour_off": None if mean is None else round(mean, 1),
    }


def card(
    spec: dict[str, Any], reference: dict[str, Any], images: Path, film: Path, masks: Path
) -> dict[str, Any]:
    stills, video = still_measures(images, spec, reference), film_measures(film, masks, spec)
    classes = sorted({*stills["classes"], *video["classes"]})
    possible = len(spec["frame"]["classes"]) - 1
    step, jump = video["brightness_step"], points(video["largest_jump"], JUMP)
    given = {
        "story": round(10 * float(np.mean(list(video["story"].values()))), 1),
        "duct": round(10 * video["duct_close_view"], 1),
        "steady": 0.0 if step is None else min(points(step, STEADY), jump),
        "exposure": points(video["burnt_worst_second"], BURNT),
        "classes": round(10 * len(classes) / possible, 1),
        "shares": round(10 * (1 - stills["shares_off"]), 1),
        "colour": 0.0 if stills["colour_off"] is None else points(stills["colour_off"], COLOUR),
    }
    return {
        "version": VERSION,
        "points": given,
        "sum": round(sum(given.values()), 1),
        "of": 10 * len(CRITERIA),
        "measured": {"stills": stills, "film": video, "classes_drawn": classes},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="the measured points of one entry")
    for name in ("spec", "reference", "images", "film", "masks"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="write it there too")
    args = parser.parse_args(argv)
    result = card(json.loads(args.spec.read_text()), json.loads(args.reference.read_text()),
                  args.images, args.film, args.masks)  # fmt: skip
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
