"""The judging programs of benchmarks/llm_scene_v1: the points and the count of the votes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
from PIL import Image

BENCH = Path(__file__).resolve().parents[1] / "benchmarks/llm_scene_v1"
CLASSES = {"0": "background", "2": "liver", "4": "fat", "8": "cystic_duct"}


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"llm_scene_{name}", BENCH / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score, ballot = _load("score"), _load("ballot")


def test_points_fall_in_a_straight_line():
    assert [score.points(v, (1.0, 3.0)) for v in (0, 1, 2, 3, 9)] == [10, 10, 5, 0, 0]


def test_lab_of_white_and_black():
    white, black = score.lab(np.ones(3)), score.lab(np.zeros(3))
    assert np.allclose(white, [100, 0, 0], atol=0.1) and np.allclose(black, 0, atol=0.1)


def test_stills_that_match_the_reference_get_every_point(tmp_path):
    mask = np.full((48, 64), 2, np.uint8)
    mask[:24] = 4
    image = np.zeros((48, 64, 3), np.uint8)
    image[mask == 2], image[mask == 4] = (150, 60, 50), (220, 180, 90)
    Image.fromarray(image).save(tmp_path / "a.png")
    Image.fromarray(mask).save(tmp_path / "a_class.png")
    linear = {k: score._linear(image[mask == k]).mean(0).tolist() for k in (2, 4)}
    reference = {"classes": {"liver": {"share": 0.5, "linear_rgb": linear[2]},
                             "fat": {"share": 0.5, "linear_rgb": linear[4]}}}  # fmt: skip
    found = score.still_measures(tmp_path, {"frame": {"classes": CLASSES}}, reference)
    assert found["classes"] == ["fat", "liver"] and found["duct_images"] == 0
    assert found["shares_off"] == 0 and found["colour_off"] == 0


def test_only_whole_ballots_of_the_round_count(tmp_path):
    films = {name: tmp_path / f"{name}.mp4" for name in ("a", "b")}
    for name, path in films.items():
        path.write_bytes(name.encode())
    key = json.loads(ballot.make(films, tmp_path / "vote", "r1", seed=1).read_text())
    page = (tmp_path / "vote/index.html").read_text()
    assert set(key["films"].values()) == {"a", "b"} and "key" not in page.split("<script>")[0]
    for number, name in key["films"].items():
        assert (tmp_path / f"vote/{number}.mp4").read_bytes() == name.encode()

    def vote(points: int, group: str = "other") -> dict:
        given = {n: dict.fromkeys(ballot.CRITERIA, points) for n in key["films"]}
        return {"round": "r1", "group": group, "votes": given}

    odd = [None, vote(6), vote(3) | {"round": "r0"}, {"round": "r1", "group": "other", "votes": {}}]
    two = ballot.count(key, [vote(2), vote(4), *odd])
    assert two["votes"] == 2 and two["left_out"] == 4
    assert two["entries"]["a"]["all"]["sum"] == "open"
    three = ballot.count(key, [vote(2), vote(4), vote(5, "surgeon")])["entries"]["a"]
    assert three["all"]["sum"] == 4 * len(ballot.CRITERIA) and three["surgeon"]["sum"] == "open"
