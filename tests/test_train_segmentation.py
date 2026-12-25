"""Tests for the training entry point's guards (osv/train/segmentation.py).

Not the learning - the refusals. Each test below pins one way a training script
can quietly violate a project rule: spend GPU without passing the quota gate,
resume a checkpoint from a different configuration and present the result as
one curve, or widen the architecture search space through a CLI flag instead of
a reviewed PR.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from osv.train import segmentation as S  # noqa: E402

# --- config identity (R-24) -------------------------------------------------


def test_hash_is_stable_for_the_same_configuration():
    assert S.TrainConfig().hash() == S.TrainConfig().hash()


def test_running_longer_is_a_resumption_not_a_new_experiment():
    base = S.TrainConfig(epochs=10)
    assert replace(base, epochs=40).hash() == base.hash()


@pytest.mark.parametrize(
    "field,value",
    [("lr", 3e-4), ("seed", 7), ("batch_size", 16), ("architecture", "other"),
     ("pretrained", False), ("eval_split", "test")],
)
def test_changing_a_hyperparameter_changes_the_identity(field, value):
    base = S.TrainConfig()
    assert replace(base, **{field: value}).hash() != base.hash()


# --- the quota gate (R-24) --------------------------------------------------


def test_cuda_run_may_not_skip_the_quota_gate():
    with pytest.raises(SystemExit) as excinfo:
        S.preflight_quota(device="cuda", skip=True)
    assert "CPU run" in str(excinfo.value)


def test_cpu_run_does_not_invoke_the_gate(monkeypatch):
    # A CPU run spends no GPU-hours, so it must not depend on MLflow being up.
    called = False

    def explode(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("the quota script must not run for a CPU job")

    monkeypatch.setattr(S.subprocess, "run", explode)
    S.preflight_quota(device="cpu", skip=False)
    assert called is False


def test_cuda_run_stops_when_the_gate_reports_exhaustion(monkeypatch):
    class Result:
        returncode = 1
        stdout = "[osv.quota] STATUS: EXCEEDED\n"
        stderr = ""

    monkeypatch.setattr(S.subprocess, "run", lambda *a, **k: Result())
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    with pytest.raises(SystemExit) as excinfo:
        S.preflight_quota(device="cuda", skip=False)
    assert "not starting" in str(excinfo.value)


def test_cuda_run_stops_when_the_gate_cannot_reach_the_tracker(monkeypatch):
    # EXIT_UNDETERMINED must block too: a spend guard that fails open is decoration.
    class Result:
        returncode = 2
        stdout = ""
        stderr = "[osv.quota] could not reach MLflow\n"

    monkeypatch.setattr(S.subprocess, "run", lambda *a, **k: Result())
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    with pytest.raises(SystemExit):
        S.preflight_quota(device="cuda", skip=False)


def test_cuda_run_stops_when_the_gate_is_missing_entirely(monkeypatch):
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    with pytest.raises(SystemExit) as excinfo:
        S.preflight_quota(device="cuda", skip=False)
    assert "quota gate missing" in str(excinfo.value)


# --- resumption (R-24) ------------------------------------------------------


def test_resuming_a_differently_configured_checkpoint_is_refused(tmp_path):
    model = torch.nn.Conv2d(1, 1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    original = S.TrainConfig(lr=1e-4)
    ckpt = tmp_path / "ckpt.pt"
    S.save_checkpoint(ckpt, model=model, optimizer=optimizer, epoch=3, config=original)

    with pytest.raises(SystemExit) as excinfo:
        S.load_checkpoint(ckpt, model=model, optimizer=optimizer,
                          config=replace(original, lr=5e-4))
    assert "forbids resumption" in str(excinfo.value)


def test_resuming_the_same_configuration_continues_from_the_next_epoch(tmp_path):
    model = torch.nn.Conv2d(1, 1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    config = S.TrainConfig()
    ckpt = tmp_path / "ckpt.pt"
    S.save_checkpoint(ckpt, model=model, optimizer=optimizer, epoch=3, config=config)
    assert S.load_checkpoint(ckpt, model=model, optimizer=optimizer, config=config) == 4


def test_checkpoint_carries_the_research_use_disclaimer(tmp_path):
    # R-03: the notice travels with the artefact, not just the README.
    model = torch.nn.Conv2d(1, 1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    ckpt = tmp_path / "ckpt.pt"
    S.save_checkpoint(ckpt, model=model, optimizer=optimizer, epoch=0, config=S.TrainConfig())
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert state["disclaimer"] == "RESEARCH USE ONLY - NOT FOR CLINICAL USE"


# --- the search space (R-25) ------------------------------------------------


def test_an_unlisted_architecture_cannot_be_selected_by_flag():
    with pytest.raises(ValueError) as excinfo:
        S.build_model(13, architecture="segformer_b5", pretrained=False)
    assert "human PR" in str(excinfo.value)


# --- egress (R-07) ----------------------------------------------------------


def _captured_kwargs(monkeypatch, *, pretrained: bool) -> dict:
    from torchvision.models import segmentation as tvseg

    seen: dict = {}
    real = tvseg.deeplabv3_resnet50

    def spy(**kwargs):
        seen.update(kwargs)
        return real(weights=None, weights_backbone=None, aux_loss=kwargs.get("aux_loss", True))

    monkeypatch.setattr(tvseg, "deeplabv3_resnet50", spy)
    S.build_model(13, architecture="deeplabv3_resnet50", pretrained=pretrained)
    return seen


def test_no_pretrained_also_silences_the_backbone_download(monkeypatch):
    # Regression: torchvision defaults weights_backbone to IMAGENET1K_V1 even when
    # weights=None, so an earlier version of build_model still fetched 97.8 MB from
    # download.pytorch.org - a host that is not on the R-07 allowlist - while
    # reporting itself as running without pretrained weights.
    seen = _captured_kwargs(monkeypatch, pretrained=False)
    assert seen["weights"] is None
    assert seen["weights_backbone"] is None


def test_pretrained_requests_both_sets_of_weights(monkeypatch):
    seen = _captured_kwargs(monkeypatch, pretrained=True)
    assert seen["weights"] == "DEFAULT"
    assert seen["weights_backbone"] == "DEFAULT"


# --- sim-to-real options ----------------------------------------------------


def test_sim2real_options_left_at_defaults_keep_the_identity():
    # Hashes of runs made before the options existed (pinned): their checkpoints resume.
    assert S.TrainConfig().hash() == "b57e7563b4986e0c"
    assert S.TrainConfig(batch_size=8, seed=1338, experiment="x").hash() == "f73268cd370f7a7d"


@pytest.mark.parametrize(
    "field,value",
    [
        ("class_weight_power", 0.5),
        ("class_counts_spread", True),
        ("augment", True),
        ("freeze_stem", True),
        ("frozen_bn", True),
        ("backbone_lr_scale", 0.1),
        ("keep_best", True),
    ],
)
def test_each_sim2real_option_is_a_different_experiment(field, value):
    base = S.TrainConfig()
    assert replace(base, **{field: value}).hash() != base.hash()


def test_weight_power_softens_the_balance():
    import numpy as np

    from osv.datasets.segmentation import inverse_frequency_weights

    counts = np.array([1000, 0, 1])  # a common class, an absent one, a rare one
    hard = inverse_frequency_weights(counts, clip=1e9).numpy()
    soft = inverse_frequency_weights(counts, clip=1e9, power=0.5).numpy()
    assert hard[1] == soft[1] == 0
    assert hard[2] / hard[0] == pytest.approx(1000)
    assert soft[2] / soft[0] == pytest.approx(1000**0.5)


def test_backbone_learning_rate_and_frozen_parts():
    model = S.build_model(4, architecture="deeplabv3_resnet50", pretrained=False)
    for name in ("conv1", "bn1", "layer1", "layer2"):
        for p in getattr(model.backbone, name).parameters():
            p.requires_grad_(False)
    backbone, head = S.param_groups(model, 1e-4, 0.1)
    assert backbone["lr"] == pytest.approx(1e-5) and head["lr"] == pytest.approx(1e-4)
    trainable = {id(p) for g in (backbone, head) for p in g["params"]}
    assert not any(id(p) in trainable for p in model.backbone.layer1.parameters())
    assert any(id(p) in trainable for p in model.backbone.layer4.parameters())
    model.train()
    S.freeze_backbone_bn(model)
    assert not model.backbone.bn1.training and model.classifier.training


def test_augmentation_moves_labels_with_the_image_and_ignores_uncovered_pixels():
    import random

    import numpy as np

    from osv.augment import IGNORE_LABEL, segmentation_train_transform

    random.seed(0)
    np.random.seed(0)
    rgb = np.zeros((96, 160, 3), np.uint8)
    rgb[:, :80] = (200, 40, 40)  # left half red ...
    label = np.zeros((96, 160), np.uint8)
    label[:, :80] = 2  # ... and labelled 2
    t = segmentation_train_transform()
    for _ in range(20):
        out_rgb, out_label = t(rgb, label)
        assert out_rgb.shape == rgb.shape and out_label.shape == label.shape
        assert set(np.unique(out_label)) <= {0, 2, IGNORE_LABEL}
        red = out_rgb[..., 0].astype(int) - out_rgb[..., 2].astype(int) > 60
        assert (out_label[red] == 2).mean() > 0.9  # red pixels keep their label


# --- fine-tuning options ------------------------------------------------------


def test_finetune_options_left_at_defaults_keep_the_identity():
    assert S.TrainConfig().hash() == "b57e7563b4986e0c"
    # the start checkpoint is known by its content, not by where it lies
    a = S.TrainConfig(init="/a/best.pt", init_sha256="ab" * 32)
    assert a.hash() == replace(a, init="/b/elsewhere.pt").hash()


@pytest.mark.parametrize(
    "field,value",
    [
        ("init_sha256", "ab" * 32), ("train_clips", 7), ("train_frame_stride", 10),
        ("samples_per_epoch", 5600), ("no_eval", True), ("train_videos", "video01"),
    ],
)
def test_each_finetune_option_is_a_different_experiment(field, value):
    base = S.TrainConfig()
    assert replace(base, **{field: value}).hash() != base.hash()


def _frames(clips: int, per_clip: int = 3) -> list[dict]:
    return [
        {"file_name": f"CholecSeg8k/video{c % 4:02d}/video{c % 4:02d}_{c:05d}/frame_{i}_endo.png"}
        for c in range(clips) for i in range(per_clip)
    ]


def test_clips_are_whole_and_the_same_for_a_seed():
    frames = _frames(70)
    a = S.select_clips(frames, 7, 1337)
    assert a == S.select_clips(frames, 7, 1337) and a != S.select_clips(frames, 7, 1338)
    assert len(set(a)) == 7 and all(c in {S.clip_of(r) for r in frames} for c in a)
    kept = [r for r in frames if S.clip_of(r) in set(a)]
    assert len(kept) == 7 * 3  # every frame of a drawn clip, none of the others
    with pytest.raises(ValueError):
        S.select_clips(frames, 71, 1337)


def test_frame_stride_keeps_a_share_of_every_clip_and_the_same_frames_for_a_seed():
    frames = _frames(70, per_clip=80)
    kept, offsets = S.select_frames(frames, 10, 1337)
    assert len(kept) == 560 and len(offsets) == 70
    by_clip: dict[str, list[int]] = {}
    for r in kept:
        by_clip.setdefault(S.clip_of(r), []).append(S._frame_number(r))
    assert all(len(v) == 8 for v in by_clip.values())  # every clip, 10 % of each
    assert all(sorted(v) == list(range(offsets[c], 80, 10)) for c, v in by_clip.items())
    assert {r["file_name"] for r in kept} == {r["file_name"] for r in S.select_frames(frames, 10, 1337)[0]}
    assert offsets != S.select_frames(frames, 10, 1338)[1]
    shuffled = list(reversed(frames))  # frame order is by number, not by listing
    assert {r["file_name"] for r in S.select_frames(shuffled, 10, 1337)[0]} == {r["file_name"] for r in kept}
    with pytest.raises(ValueError):
        S.select_frames(frames, 0, 1337)


def test_clips_and_frame_stride_are_not_combined(tmp_path):
    with pytest.raises(SystemExit, match="one of"):
        S._data(S.TrainConfig(train_clips=7, train_frame_stride=10, no_eval=True))


@pytest.mark.parametrize("other", [{"train_clips": 7}, {"train_frame_stride": 10}])
def test_videos_are_not_combined_with_clips_or_frame_stride(other):
    with pytest.raises(SystemExit, match="one of"):
        S._data(S.TrainConfig(train_videos="video01", no_eval=True, **other))


def test_named_videos_are_checked_against_the_split():
    frames = [dict(r, video_id=r["file_name"].split("/")[1]) for r in _frames(8)]
    assert S.select_videos(frames, "video02, video00") == ["video00", "video02"]
    for bad in ("", "video00,video00", "video09", "video00,video24"):
        with pytest.raises(ValueError):
            S.select_videos(frames, bad)


def test_the_video_set_is_part_of_the_identity():
    a = S.TrainConfig(train_videos="video01,video12")
    assert a.hash() == S.TrainConfig(train_videos="video01,video12").hash()
    assert a.hash() != S.TrainConfig(train_videos="video12").hash()


def test_start_weights_are_refused_unless_the_file_is_the_hashed_one(tmp_path):
    src = S.build_model(4, architecture="deeplabv3_resnet50", pretrained=False)
    path = tmp_path / "best.pt"
    torch.save({"model": src.state_dict()}, path)
    dst = S.build_model(4, architecture="deeplabv3_resnet50", pretrained=False)
    with pytest.raises(SystemExit, match="refusing to start"):
        S.load_init(dst, S.TrainConfig(init=str(path), init_sha256="0" * 64))
    S.load_init(dst, S.TrainConfig(init=str(path), init_sha256=S.sha256_file(path)))
    assert torch.equal(dst.classifier[4].weight, src.classifier[4].weight)


def test_samples_per_epoch_draws_every_frame_as_evenly_as_the_count_allows():
    from collections import Counter

    sampler = S.RandomSampler(range(3), num_samples=10, generator=torch.Generator().manual_seed(1))
    counts = Counter(list(sampler))
    assert sum(counts.values()) == 10 and sorted(counts.values()) == [3, 3, 4]


def test_a_resumed_run_draws_what_the_uninterrupted_one_would_have():
    def loader():
        sampler = S.RandomSampler(range(20), num_samples=40, generator=torch.Generator())
        return S.DataLoader(range(20), batch_size=4, sampler=sampler)

    run, resumed = loader(), loader()
    draws = []
    for epoch in range(3):
        S.epoch_draw(run, 1337, epoch)
        draws.append([int(x) for b in run for x in b])
    S.epoch_draw(resumed, 1337, 2)  # a fresh process picking up at epoch 2
    assert [int(x) for b in resumed for x in b] == draws[2]
    assert draws[0] != draws[1]


def test_keep_best_needs_an_eval_split(tmp_path):
    with pytest.raises(SystemExit, match="keep_best"):
        S.train(S.TrainConfig(keep_best=True, no_eval=True), device="cpu", out_dir=tmp_path,
                resume=False, skip_quota=True, use_mlflow=False)


# --- a synthetic source trained alongside real train ------------------------


def test_mix_options_left_at_defaults_keep_the_identity():
    assert S.TrainConfig(mix_source="", mix_share=None).hash() == "b57e7563b4986e0c"
    # the export is known by its manifest's content, not by where it was unpacked
    a = S.TrainConfig(mix_source="/a/data", mix_processed_dir="/a/data", mix_manifest_sha256="cd" * 32,
                      mix_share=0.5)
    assert a.hash() == replace(a, mix_source="/b/data", mix_processed_dir="/b/data").hash()


@pytest.mark.parametrize("field,value", [("mix_manifest_sha256", "cd" * 32), ("mix_share", 0.5)])
def test_each_mix_option_is_a_different_experiment(field, value):
    base = S.TrainConfig()
    assert replace(base, **{field: value}).hash() != base.hash()


def test_mix_sampler_draws_a_fixed_count_from_each_source_every_epoch():
    from collections import Counter

    sampler = S.MixSampler([560, 7456], [2800, 2800], generator=torch.Generator().manual_seed(3))
    drawn = list(sampler)
    assert len(drawn) == len(sampler) == 5600
    real = Counter(i for i in drawn if i < 560)
    assert sum(real.values()) == 2800 and set(real.values()) == {5}  # every real frame 5 times
    synthetic = [i for i in drawn if i >= 560]
    assert len(synthetic) == 2800 == len(set(synthetic)) and max(synthetic) < 560 + 7456
    assert drawn[:50] != sorted(drawn[:50])  # the sources are shuffled together


def test_a_resumed_mixed_run_draws_what_the_uninterrupted_one_would_have():
    def loader():
        sampler = S.MixSampler([10, 30], [20, 20], generator=torch.Generator())
        return S.DataLoader(range(40), batch_size=8, sampler=sampler)

    run, resumed = loader(), loader()
    draws = []
    for epoch in range(3):
        S.epoch_draw(run, 1337, epoch)
        draws.append([int(x) for b in run for x in b])
    S.epoch_draw(resumed, 1337, 2)
    assert [int(x) for b in resumed for x in b] == draws[2]
    assert draws[0] != draws[1]


class _Split:
    def __init__(self, videos, counts):
        self.videos, self._counts = videos, S.np.asarray(counts, dtype=S.np.int64)
        self.class_names = [f"c{i}" for i in range(len(counts))]
        self.asked: list[tuple] = []

    def class_pixel_counts(self, sample=None, *, spread=False):
        self.asked.append((sample, spread))
        return self._counts.copy()


def test_a_class_real_train_lacks_is_weighted_from_the_synthetic_source():
    real = _Split(["video01"], [500, 300, 100, 0])
    synthetic = _Split(["s0001"], [400, 200, 200, 50])
    config = S.TrainConfig(mix_share=0.5)
    _, alone = S.class_weights(config, real, None)
    counts, mixed = S.class_weights(config, real, synthetic)
    assert alone[3] == 0 and mixed[3] > 0
    assert torch.equal(mixed[:3], alone[:3])  # the classes real train has keep their weights
    assert synthetic.asked == [(200, True)]  # 200 synthetic beside 200 real at a 0.5 share
    S.class_weights(S.TrainConfig(mix_share=0.2), real, synthetic)
    assert synthetic.asked[-1] == (50, True)


def _mix_config(tmp_path, **kw):
    manifest = tmp_path / "instances.json"
    manifest.write_text("{}")
    base = {"mix_source": str(tmp_path), "mix_processed_dir": str(tmp_path),
            "mix_manifest_sha256": S.sha256_file(manifest), "mix_share": 0.5, "samples_per_epoch": 5600}
    return S.TrainConfig(**{**base, **kw})


@pytest.mark.parametrize(
    "kw,match",
    [
        ({"mix_share": None}, "need mix_share"),
        ({"mix_manifest_sha256": ""}, "needs mix_source"),
        ({"mix_share": 1.0}, "must lie in"),
        ({"samples_per_epoch": None}, "needs samples_per_epoch"),
        ({"mix_manifest_sha256": "0" * 64}, "refusing the synthetic source"),
    ],
)
def test_a_synthetic_source_is_refused_unless_fully_and_exactly_named(tmp_path, kw, match):
    with pytest.raises(SystemExit, match=match):
        S._mix_source(_mix_config(tmp_path, **kw), _Split(["video01"], [1]), None, None)


def test_a_synthetic_source_holding_real_video_ids_is_refused(tmp_path, monkeypatch):
    for videos in (["s0001", "video24"], ["s0001", "video77"]):
        monkeypatch.setattr(S, "CholecSeg8kSegmentation", lambda *a, v=videos, **k: _Split(v, [1]))
        with pytest.raises(SystemExit, match="real video ids"):
            S._mix_source(_mix_config(tmp_path), _Split(["video01"], [1]), _Split(["video24"], [1]), None)
    monkeypatch.setattr(S, "CholecSeg8kSegmentation", lambda *a, **k: _Split(["s0001"], [1]))
    assert S._mix_source(_mix_config(tmp_path), _Split(["video01"], [1]), None, None).videos == ["s0001"]
