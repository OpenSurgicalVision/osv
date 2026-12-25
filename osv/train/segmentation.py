"""Baseline semantic-segmentation training for CholecSeg8k.

RESEARCH USE ONLY - NOT FOR CLINICAL USE.

A deliberately ordinary baseline: torchvision's DeepLabV3-ResNet50 with the
head resized to the 13 published classes. Nothing here is a novel architecture,
and it is not meant to be - `osv/arch/registry.py` and the `arch-runner` agent
own architecture search under R-25, and this module is the fixed reference
those experiments are compared against.

What it does take seriously:

* **R-24 (quota).** A CUDA run refuses to start until
  `scripts/check_compute_quota.py` returns OK. Exhaustion is a clean exit with
  state preserved, not a crash. A CPU run may skip the gate explicitly, since
  it spends no GPU-hours - that opt-out is the only one and it is checked, not
  trusted.
* **R-24 (resumption).** Every epoch writes a checkpoint carrying the
  `config_hash`. Resuming against a different hash is refused outright: silently
  continuing a run under changed hyper-parameters produces a curve that
  describes no single experiment.
* **Reproducibility.** Seeds pinned across python/numpy/torch, cuDNN put in
  deterministic mode, and the resolved config plus its hash logged to MLflow so
  a number in a paper can be traced back to the run that produced it (R-15).
* **Honest metrics.** Per-class IoU/Dice via `osv.eval.metrics`, where a class
  absent from the split scores N/A rather than 0.0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler, Sampler

from osv.datasets.segmentation import (
    CholecSeg8kSegmentation,
    inverse_frequency_weights,
)
from osv.eval import metrics as M

DISCLAIMER = "RESEARCH USE ONLY - NOT FOR CLINICAL USE"
SIM2REAL_OPTIONS = frozenset(
    {
        "class_weight_power",
        "class_counts_spread",
        "augment",
        "freeze_stem",
        "frozen_bn",
        "backbone_lr_scale",
        "keep_best",
    }
)
# Fine-tuning on part of real train (the C arm of the OSV AI Engine's RFC 0002 plan, as
# `osv.train.m1` has it for instruments), off by default like the options above.
FINETUNE_OPTIONS = frozenset(
    {
        "init_sha256", "train_clips", "train_frame_stride", "train_videos", "samples_per_epoch",
        "no_eval",
        "mix_manifest_sha256", "mix_share",
    }
)
QUOTA_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_compute_quota.py"


@dataclass
class TrainConfig:
    seed: int = 1337
    epochs: int = 20
    batch_size: int = 4
    lr: float = 1e-4
    weight_decay: float = 1e-4
    architecture: str = "deeplabv3_resnet50"
    pretrained: bool = True
    class_weight_clip: float = 50.0
    train_limit: int | None = None
    eval_limit: int | None = None
    eval_split: str = "val"
    amp: bool = True
    num_workers: int = 0
    experiment: str = "osv-cholecseg8k-baseline"
    # Sim-to-real options (all off by default: earlier runs keep their identity). Added
    # after the OSV AI Engine's loop iteration 3, where models trained on synthetic frames
    # learned renderer texture and a 339x class weight let blood swallow the liver.
    class_weight_power: float = 1.0  # 0.5: weights ~ 1/sqrt(frequency)
    class_counts_spread: bool = False  # count classes over frames spread over the split
    augment: bool = False  # osv.augment.segmentation_train_transform on training frames
    freeze_stem: bool = False  # backbone conv1, bn1, layer1, layer2 not trained
    frozen_bn: bool = False  # backbone BatchNorm keeps its ImageNet statistics
    backbone_lr_scale: float = 1.0  # backbone learning rate = lr x this
    keep_best: bool = False  # also save the best epoch on the eval split as best_<hash>.pt
    # Fine-tuning options (all off by default).
    init: str = ""  # start from this checkpoint's weights; the path is not part of the identity
    init_sha256: str = ""  # ... its sha256 is
    train_clips: int | None = None  # train on this many clips of the split, drawn with the seed
    train_frame_stride: int | None = None  # every k-th frame of every clip, offset from the seed
    train_videos: str = ""  # comma-separated videos of the split to train on, e.g. "video01"
    samples_per_epoch: int | None = None  # draw this many training samples per epoch
    no_eval: bool = False  # no eval split at all: every epoch is checkpointed, the last one kept
    # A synthetic export's train split trained alongside real train in the same run. Its
    # paths are not part of the identity; its manifest's sha256 and the share are.
    mix_source: str = ""  # the export's frames (directory or zip)
    mix_processed_dir: str = ""  # the directory holding the export's instances.json
    mix_manifest_sha256: str = ""  # sha256 of that instances.json
    mix_share: float | None = None  # share of every epoch's samples drawn from the export
    extra: dict[str, Any] = field(default_factory=dict)

    def hash(self) -> str:
        """Stable identity of this configuration.

        `epochs` is excluded on purpose: continuing the *same* experiment for
        longer is a resumption, whereas changing the learning rate or the
        architecture is a different experiment wearing the same name.
        """
        defaults = TrainConfig.__dataclass_fields__
        payload = {
            k: v
            for k, v in asdict(self).items()
            if k not in {"epochs", "extra", "init", "mix_source", "mix_processed_dir"}
            # Options added later count only when set: a configuration that leaves them
            # at their defaults keeps the identity (and checkpoints) it had before.
            and not (k in SIM2REAL_OPTIONS | FINETUNE_OPTIONS and v == defaults[k].default)
        }
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def pin_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def preflight_quota(*, device: str, skip: bool, experiment: str | None = None) -> None:
    """R-24 gate. Raises SystemExit rather than proceeding on doubt.

    `experiment` is forwarded to the gate so the budget is read from the same
    place the run will be written to. Letting the two default independently is
    how a quota check ends up summing an experiment nobody trains into, and
    waving every run through on a confident zero.
    """
    if device != "cuda":
        if not skip:
            print("[osv.train] CPU run: no GPU-hours spent, quota gate not applicable.")
        return
    if skip:
        raise SystemExit(
            "[osv.train] --skip-quota-check is only permitted for a CPU run. A CUDA run "
            "spends the weekly budget and R-24 makes that gate mandatory."
        )
    if not QUOTA_SCRIPT.is_file():
        raise SystemExit(f"[osv.train] quota gate missing at {QUOTA_SCRIPT} - refusing to start.")

    argv = [sys.executable, str(QUOTA_SCRIPT)]
    if experiment:
        argv += ["--experiment", experiment]
    result = subprocess.run(argv, capture_output=True, text=True)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    if result.returncode != 0:
        raise SystemExit(
            f"[osv.train] quota gate returned {result.returncode}; not starting. "
            "Under R-24 an exhausted or undetermined budget is a normal stop, not a crash."
        )


def run_name(config: Any) -> str:
    """`<architecture>-<config_hash>`: the name a resumed run shares with its first part."""
    return f"{config.architecture}-{config.hash()}"


class RunRecorder:
    """MLflow logging for one training run, and the invariant behind it.

    A GPU run that is not recorded does not merely lose its history - it makes
    the next quota pre-flight under-count, which is the exact failure R-24's
    gate exists to prevent. So on CUDA an unreachable tracker is fatal, not a
    warning. On CPU (no GPU-hours at stake) logging is best-effort.

    `gpu_count` is logged explicitly because the gate multiplies duration by it
    and assumes 1 when the parameter is missing - which would silently charge a
    CPU smoke run a GPU-hour per hour.

    `run_name` is set explicitly: with the seed pinned, MLflow's generated name
    is the same for every run, so a list of runs could not be told apart.
    """

    def __init__(
        self, *, enabled: bool, device: str, experiment: str, run_name: str | None = None
    ) -> None:
        self.device = device
        self.experiment = experiment
        self.run_name = run_name
        self.active = False
        self._mlflow = None

        if not enabled:
            if device == "cuda":
                raise SystemExit(
                    "[osv.train] --no-mlflow is only permitted for a CPU run: an unrecorded "
                    "GPU run makes the next R-24 quota check under-count the week."
                )
            print("[osv.train] MLflow logging disabled (CPU run).")
            return

        try:
            import mlflow
        except ImportError as exc:
            message = f"[osv.train] MLflow is not installed ({exc})."
            if device == "cuda":
                raise SystemExit(message + " A CUDA run must be recorded (R-24).") from exc
            print(message + " Continuing without tracking (CPU run).")
            return

        self._mlflow = mlflow
        try:
            mlflow.set_experiment(experiment)
            self.active = True
        except Exception as exc:  # noqa: BLE001 - any tracker failure is the same verdict
            message = f"[osv.train] MLflow tracker unreachable: {exc}."
            if device == "cuda":
                raise SystemExit(message + " Refusing to spend unrecorded GPU-hours (R-24).") from exc
            print(message + " Continuing without tracking (CPU run).")

    def __enter__(self) -> RunRecorder:
        if self.active:
            self._run = self._mlflow.start_run(run_name=self.run_name)
            print(f"[osv.train] MLflow run {self._run.info.run_id} in {self.experiment!r}")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.active:
            status = "FINISHED" if exc_type is None else "FAILED"
            self._mlflow.end_run(status=status)

    def log_params(self, params: dict[str, Any]) -> None:
        if self.active:
            self._mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        if self.active:
            self._mlflow.log_metrics(metrics, step=step)

    def log_text(self, text: str, artifact_file: str) -> None:
        if self.active and self._mlflow is not None:
            self._mlflow.log_text(text, artifact_file)


def clip_of(record: dict[str, Any]) -> str:
    """The clip a frame belongs to: CholecSeg8k's directory of 80 consecutive frames."""
    return Path(record["file_name"]).parent.name


def select_clips(images: list[dict[str, Any]], k: int, seed: int) -> list[str]:
    """``k`` clips of a split, the same ones for a given seed. Whole clips, not frames:
    consecutive frames are near duplicates, so a share of frames keeps nearly all of a
    split's content, while a share of clips is what labelling fewer frames saves."""
    clips = sorted({clip_of(r) for r in images})
    if not 0 < k <= len(clips):
        raise ValueError(f"train_clips must be in [1, {len(clips)}], got {k}")
    return sorted(random.Random(seed).sample(clips, k))


def select_videos(images: list[dict[str, Any]], videos: str) -> list[str]:
    """The named videos of a split, sorted. Every name must be a video of the split and
    appear once: a typo or an eval video fails here instead of training on less."""
    names = [v.strip() for v in videos.split(",") if v.strip()]
    if not names:
        raise ValueError("train_videos names no video")
    if len(set(names)) != len(names):
        raise ValueError(f"train_videos repeats a video: {names}")
    present = {r["video_id"] for r in images}
    missing = sorted(set(names) - present)
    if missing:
        raise ValueError(f"train_videos not in the split: {missing}; the split has {sorted(present)}")
    return sorted(names)


def select_frames(
    images: list[dict[str, Any]], stride: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Every ``stride``-th frame of every clip, from an offset drawn per clip with the seed:
    each video and clip keeps 1/``stride`` of its frames, spread as widely as that share
    allows. Returns the kept frames and the offsets by clip."""
    if stride < 1:
        raise ValueError(f"train_frame_stride must be >= 1, got {stride}")
    by_clip: dict[str, list[dict[str, Any]]] = {}
    for r in images:
        by_clip.setdefault(clip_of(r), []).append(r)
    rng = random.Random(seed)
    offsets = {clip: rng.randrange(stride) for clip in sorted(by_clip)}
    kept = []
    for clip, frames in sorted(by_clip.items()):
        frames = sorted(frames, key=_frame_number)
        kept += frames[offsets[clip] :: stride]
    return kept, offsets


def _frame_number(record: dict[str, Any]) -> int:
    match = re.search(r"frame_(\d+)", Path(record["file_name"]).name)
    if match is None:
        raise ValueError(f"no frame number in {record['file_name']!r}")
    return int(match.group(1))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_init(model: nn.Module, config: TrainConfig) -> None:
    """Start weights from ``config.init``, refused unless the file is the one hashed."""
    path = Path(config.init)
    found = sha256_file(path)
    if found != config.init_sha256:
        raise SystemExit(
            f"[osv.train] refusing to start from {path}: sha256 {found} != {config.init_sha256}"
        )
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    print(f"[osv.train] start weights {path.name} (sha256 {found[:16]}...)")


def epoch_draw(loader: DataLoader, seed: int, epoch: int) -> None:
    """Reseed a ``samples_per_epoch`` sampler for this epoch; other loaders are left alone."""
    sampler = loader.sampler
    if isinstance(sampler, RandomSampler | MixSampler) and sampler.generator is not None:
        sampler.generator.manual_seed(seed * 1000 + epoch)


class MixSampler(Sampler[int]):
    """``counts[k]`` draws per epoch from source ``k`` of a ``ConcatDataset``, each source's
    as whole permutations of it and then part of one (as ``RandomSampler`` draws), all
    shuffled together. Reseeded per epoch by ``epoch_draw``."""

    def __init__(self, sizes: list[int], counts: list[int], generator: torch.Generator) -> None:
        self.sizes, self.counts, self.generator = list(sizes), list(counts), generator

    def __len__(self) -> int:
        return sum(self.counts)

    def __iter__(self):
        picks, base = [], 0
        for size, count in zip(self.sizes, self.counts, strict=True):
            rounds = -(-count // size)
            perms = [torch.randperm(size, generator=self.generator) for _ in range(rounds)]
            picks.append(torch.cat(perms)[:count] + base)
            base += size
        drawn = torch.cat(picks)
        return iter(drawn[torch.randperm(len(drawn), generator=self.generator)].tolist())


def build_model(num_classes: int, *, architecture: str, pretrained: bool) -> nn.Module:
    from torchvision.models import segmentation as tvseg

    if architecture != "deeplabv3_resnet50":
        raise ValueError(
            f"unsupported architecture {architecture!r}. Widening the search space is a "
            "human PR against osv/arch/registry.py (R-25), not a flag on this script."
        )
    # `weights_backbone` must be silenced explicitly: torchvision defaults it to
    # IMAGENET1K_V1 regardless of `weights`, so passing weights=None alone still
    # reaches out to download.pytorch.org. That host is not on the R-07 egress
    # allowlist, and "no pretrained" has to mean no network, not almost none.
    weights = "DEFAULT" if pretrained else None
    weights_backbone = "DEFAULT" if pretrained else None
    model = tvseg.deeplabv3_resnet50(
        weights=weights, weights_backbone=weights_backbone, aux_loss=True
    )
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    return model


@torch.no_grad()
def evaluate(model, loader, device, num_classes, class_names) -> dict[str, Any]:
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].numpy()
        logits = model(images)["out"]
        pred = logits.argmax(dim=1).cpu().numpy()
        cm += M.confusion_matrix(pred, labels, num_classes)
    return M.summarize(cm, class_names)


def param_groups(model: nn.Module, lr: float, backbone_lr_scale: float) -> list[dict[str, Any]]:
    """Trainable parameters, the backbone's at ``lr * backbone_lr_scale``."""
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    ids = {id(p) for p in model.backbone.parameters()}
    head = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    return [
        {"params": backbone, "lr": lr * backbone_lr_scale},
        {"params": head, "lr": lr},
    ]


def freeze_backbone_bn(model: nn.Module) -> None:
    """Backbone BatchNorm layers in eval mode: running statistics stay ImageNet's."""
    for m in model.backbone.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def save_checkpoint(path: Path, *, model, optimizer, epoch: int, config: TrainConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "config_hash": config.hash(),
            "config": asdict(config),
            "disclaimer": DISCLAIMER,
        },
        path,
    )


def load_checkpoint(path: Path, *, model, optimizer, config: TrainConfig) -> int:
    state = torch.load(path, map_location="cpu", weights_only=False)
    stored = state.get("config_hash")
    if stored != config.hash():
        raise SystemExit(
            f"[osv.train] refusing to resume: checkpoint config_hash {stored} != current "
            f"{config.hash()}. Under R-24 a changed configuration forbids resumption - "
            "start a new run rather than splicing two experiments into one curve."
        )
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return int(state["epoch"]) + 1


def _subset_train(train_ds: Any, config: TrainConfig) -> tuple[list[str], dict[str, int]]:
    """Cut ``train_ds`` to the seed's frames, the named videos or the seed's clips, as the
    config asks. Returns the clips and the frame offsets drawn, for the report."""
    clips: list[str] = []
    offsets: dict[str, int] = {}
    if config.train_frame_stride is not None:
        train_ds.images, offsets = select_frames(
            train_ds.images, config.train_frame_stride, config.seed
        )
        print(
            f"[osv.train] every {config.train_frame_stride}th frame of {len(offsets)} clips, "
            f"seed {config.seed}: {len(train_ds.images)} frames"
        )
    if config.train_videos:
        videos = set(select_videos(train_ds.images, config.train_videos))
        train_ds.images = [r for r in train_ds.images if r["video_id"] in videos]
        print(
            f"[osv.train] {len(videos)} videos of the split: {', '.join(sorted(videos))}: "
            f"{len(train_ds.images)} frames"
        )
    if config.train_clips is not None:
        clips = select_clips(train_ds.images, config.train_clips, config.seed)
        train_ds.images = [r for r in train_ds.images if clip_of(r) in set(clips)]
        print(f"[osv.train] {len(clips)} clips of the split, seed {config.seed}: {', '.join(clips)}")
    return clips, offsets


def _data(
    config: TrainConfig,
) -> tuple[Any, Any, list[str], dict[str, int], DataLoader, DataLoader | None]:
    """The training split (or the seed's clips or frames of it), the eval split unless
    ``no_eval``, and their loaders."""
    transform = None
    if config.augment:
        from osv.augment import segmentation_train_transform

        transform = segmentation_train_transform()
    if config.keep_best and config.no_eval:
        raise SystemExit("[osv.train] keep_best picks an epoch on the eval split: not with no_eval")
    if bool(config.init) != bool(config.init_sha256):
        raise SystemExit("[osv.train] init and init_sha256 go together")
    subsets = [config.train_clips is not None, config.train_frame_stride is not None,
               bool(config.train_videos)]
    if sum(subsets) > 1:
        raise SystemExit("[osv.train] one of train_clips, train_frame_stride, train_videos")
    train_ds = CholecSeg8kSegmentation("train", limit=config.train_limit, transform=transform)
    clips, offsets = _subset_train(train_ds, config)
    eval_ds = None if config.no_eval else CholecSeg8kSegmentation(
        config.eval_split, limit=config.eval_limit
    )
    print(
        f"[osv.train] train {len(train_ds)} frames / {len(train_ds.videos)} videos; "
        + (f"{config.eval_split} {len(eval_ds)} frames / {len(eval_ds.videos)} videos"
           if eval_ds is not None else "no eval split (no_eval)")
    )
    print(f"[osv.train] class mapping: {train_ds.mapping_provenance}")

    overlap = set(train_ds.videos) & set(eval_ds.videos if eval_ds is not None else [])
    if overlap:
        raise SystemExit(
            f"[osv.train] patient leakage: video(s) {sorted(overlap)} appear in both splits. "
            "R-08 makes this a critical bug, not a warning."
        )

    mix_ds = _mix_source(config, train_ds, eval_ds, transform)
    sampler: Sampler[int] | None = None
    loaded: Any = train_ds
    if mix_ds is not None:
        assert config.mix_share is not None and config.samples_per_epoch is not None
        synthetic = round(config.samples_per_epoch * config.mix_share)
        sampler = MixSampler(
            [len(train_ds), len(mix_ds)], [config.samples_per_epoch - synthetic, synthetic],
            generator=torch.Generator(),
        )
        loaded = ConcatDataset([train_ds, mix_ds])
        print(
            f"[osv.train] each epoch {config.samples_per_epoch - synthetic} real and {synthetic} "
            f"synthetic samples ({len(mix_ds)} frames / {len(mix_ds.videos)} synthetic subjects)"
        )
    elif config.samples_per_epoch is not None:
        # Whole permutations of the training frames, then part of one: every frame is drawn
        # as evenly as the count allows. Reseeded per epoch (`epoch_draw`), so a resumed run
        # draws what the uninterrupted one would have.
        sampler = RandomSampler(
            train_ds, num_samples=config.samples_per_epoch, generator=torch.Generator(),
        )
    train_loader = DataLoader(
        loaded, batch_size=config.batch_size, shuffle=sampler is None, sampler=sampler,
        num_workers=config.num_workers, drop_last=False,
    )
    eval_loader = None if eval_ds is None else DataLoader(
        eval_ds, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers,
    )

    return train_ds, eval_ds, clips, offsets, train_loader, eval_loader, mix_ds


def _mix_source(
    config: TrainConfig, train_ds: Any, eval_ds: Any, transform: Any
) -> CholecSeg8kSegmentation | None:
    """The synthetic export's train split when ``mix_share`` is set, after its manifest's
    sha256 and its subjects are checked: no CholecSeg8k video and none of either split."""
    paths = (config.mix_source, config.mix_processed_dir, config.mix_manifest_sha256)
    if config.mix_share is None:
        if any(paths):
            raise SystemExit("[osv.train] mix_source and its manifest need mix_share")
        return None
    if not all(paths):
        raise SystemExit("[osv.train] mix_share needs mix_source, mix_processed_dir and mix_manifest_sha256")
    if not 0 < config.mix_share < 1:
        raise SystemExit(f"[osv.train] mix_share must lie in (0, 1), got {config.mix_share}")
    if config.samples_per_epoch is None:
        raise SystemExit("[osv.train] mix_share draws a fixed count per source: it needs samples_per_epoch")
    manifest = Path(config.mix_processed_dir) / "instances.json"
    found = sha256_file(manifest)
    if found != config.mix_manifest_sha256:
        raise SystemExit(
            f"[osv.train] refusing the synthetic source: {manifest} sha256 {found} != "
            f"{config.mix_manifest_sha256}"
        )
    mix_ds = CholecSeg8kSegmentation(
        "train", processed_dir=config.mix_processed_dir, source=config.mix_source, transform=transform,
    )
    real = set(train_ds.videos) | set(eval_ds.videos if eval_ds is not None else [])
    clash = sorted(v for v in mix_ds.videos if v in real or re.fullmatch(r"video\d+", v))
    if clash:
        raise SystemExit(f"[osv.train] the synthetic source holds real video ids {clash} (R-08)")
    if mix_ds.class_names != train_ds.class_names:
        raise SystemExit("[osv.train] the synthetic source's classes differ from real train's")
    print(f"[osv.train] synthetic source {manifest} (sha256 {found[:16]}...), train split only")
    return mix_ds


def class_weights(config: TrainConfig, train_ds: Any, mix_ds: Any) -> tuple[np.ndarray, torch.Tensor]:
    """Real train's counts and the inverse-frequency weights. With a synthetic source, the
    real classes keep exactly these weights; a class real train lacks takes the weight the
    same formula gives it on the real frames plus synthetic frames in the run's share
    (200 + 200 at 0.5), spread over the synthetic split. Otherwise it would weigh 0 and its
    synthetic pixels would teach nothing."""
    sample = config.train_limit or 200
    counts = train_ds.class_pixel_counts(sample=sample, spread=config.class_counts_spread)
    weights = inverse_frequency_weights(
        counts, clip=config.class_weight_clip, power=config.class_weight_power
    )
    if mix_ds is not None:
        share = config.mix_share
        mixed = counts + mix_ds.class_pixel_counts(sample=round(sample * share / (1 - share)), spread=True)
        mixed_weights = inverse_frequency_weights(
            mixed, clip=config.class_weight_clip, power=config.class_weight_power
        )
        fill = torch.from_numpy((counts == 0) & (mixed > 0))
        weights[fill] = mixed_weights[fill]
    return counts, weights


def train(
    config: TrainConfig,
    *,
    device: str,
    out_dir: Path,
    resume: bool,
    skip_quota: bool,
    use_mlflow: bool = True,
) -> dict[str, Any]:
    print(f"[osv.train] {DISCLAIMER}")
    preflight_quota(device=device, skip=skip_quota, experiment=config.experiment)
    pin_seed(config.seed)

    train_ds, eval_ds, clips, offsets, train_loader, eval_loader, mix_ds = _data(config)

    counts, weights = class_weights(config, train_ds, mix_ds)
    weights = weights.to(device)
    print(
        "[osv.train] class weights: "
        + ", ".join(f"{n} {w:.3f}" for n, w in zip(train_ds.class_names, weights.tolist(), strict=True))
    )
    absent = [train_ds.class_names[i] for i, c in enumerate(counts) if c == 0]
    if absent:
        unlearned = [n for n, w in zip(train_ds.class_names, weights.tolist(), strict=True) if w == 0]
        print(f"[osv.train] absent from the training split: {absent}; weight 0: {unlearned}")

    model = build_model(train_ds.num_classes, architecture=config.architecture,
                        pretrained=config.pretrained)
    if config.init:
        load_init(model, config)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=M.IGNORE_INDEX)
    if config.freeze_stem:
        for name in ("conv1", "bn1", "layer1", "layer2"):
            for p in getattr(model.backbone, name).parameters():
                p.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        param_groups(model, config.lr, config.backbone_lr_scale),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler(device, enabled=config.amp and device == "cuda")

    ckpt_path = out_dir / f"ckpt_{config.hash()}.pt"
    start_epoch = 0
    if resume and ckpt_path.is_file():
        start_epoch = load_checkpoint(ckpt_path, model=model, optimizer=optimizer, config=config)
        print(f"[osv.train] resumed from {ckpt_path} at epoch {start_epoch}")

    recorder = RunRecorder(
        enabled=use_mlflow, device=device, experiment=config.experiment, run_name=run_name(config)
    )
    history: list[dict[str, Any]] = []
    with recorder:
        recorder.log_params(
            {
                **{k: v for k, v in asdict(config).items() if k != "extra"},
                "config_hash": config.hash(),
                "device": device,
                # The quota gate multiplies duration by this and assumes 1 when
                # absent; a CPU run must therefore say 0 out loud (R-24).
                "gpu_count": torch.cuda.device_count() if device == "cuda" else 0,
                "train_videos": ",".join(train_ds.videos),
                f"{config.eval_split}_videos": ",".join(eval_ds.videos) if eval_ds else "",
                "train_frames": len(train_ds),
                "eval_frames": len(eval_ds) if eval_ds else 0,
                "disclaimer": DISCLAIMER,
            }
        )
        report = _run_epochs(
            config=config, device=device, model=model, criterion=criterion,
            optimizer=optimizer, scaler=scaler, train_loader=train_loader,
            eval_loader=eval_loader, train_ds=train_ds, start_epoch=start_epoch,
            ckpt_path=ckpt_path, history=history, recorder=recorder,
        )

    final = {
        "disclaimer": DISCLAIMER,
        "config": asdict(config),
        "config_hash": config.hash(),
        "device": device,
        "train_videos": train_ds.videos,
        "train_clips": clips,
        "train_frame_offsets": offsets,
        f"{config.eval_split}_videos": eval_ds.videos if eval_ds else [],
        "class_weights": dict(zip(train_ds.class_names, weights.tolist(), strict=True)),
        "synthetic_source": None if mix_ds is None else {
            "manifest_sha256": config.mix_manifest_sha256, "share": config.mix_share,
            "frames": len(mix_ds), "subjects": mix_ds.videos,
        },
        "history": history,
        "final_report": report,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"report_{config.hash()}.json").write_text(
        json.dumps(final, indent=2), encoding="utf-8"
    )
    return final


def _run_epochs(
    *, config, device, model, criterion, optimizer, scaler,
    train_loader, eval_loader, train_ds, start_epoch, ckpt_path, history, recorder,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    best_iou = -1.0
    for epoch in range(start_epoch, config.epochs):
        model.train()
        if config.frozen_bn:
            freeze_backbone_bn(model)
        epoch_draw(train_loader, config.seed, epoch)
        running, seen, t0 = 0.0, 0, time.time()
        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device, enabled=config.amp and device == "cuda"):
                out = model(images)
                loss = criterion(out["out"], labels)
                if out.get("aux") is not None:
                    loss = loss + 0.4 * criterion(out["aux"], labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item()) * images.size(0)
            seen += images.size(0)

        train_loss = running / max(seen, 1)
        if eval_loader is None:
            report = {}
        else:
            report = evaluate(model, eval_loader, device, train_ds.num_classes, train_ds.class_names)
        entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            "samples": seen,
            "seconds": round(time.time() - t0, 1),
            **{k: v for k, v in report.items() if k != "per_class"},
        }
        history.append(entry)
        scored = (
            f" | macro_iou {report['macro_iou']:.4f} over {report['classes_scored']} classes "
            f"({report['classes_skipped_absent']} N/A)" if report else ""
        )
        print(f"[osv.train] epoch {epoch}: loss {train_loss:.4f}{scored} | {entry['seconds']}s")
        save_checkpoint(ckpt_path, model=model, optimizer=optimizer, epoch=epoch, config=config)
        if config.keep_best and report["macro_iou"] > best_iou:
            best_iou = report["macro_iou"]
            best = ckpt_path.with_name(ckpt_path.name.replace("ckpt_", "best_"))
            save_checkpoint(best, model=model, optimizer=optimizer, epoch=epoch, config=config)
            print(f"[osv.train] best so far: epoch {epoch} -> {best.name}")
        recorder.log_metrics(
            {
                "train_loss": train_loss,
                "epoch_seconds": entry["seconds"],
                **(M.flatten_for_tracker(report) if report else {}),
            },
            step=epoch,
        )

    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="runs/cholecseg8k")
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--eval-limit", type=int, default=None)
    p.add_argument("--eval-split", default="val", choices=["val", "test"])
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--skip-quota-check",
        action="store_true",
        help="CPU runs only: a CUDA run may never skip the R-24 gate.",
    )
    p.add_argument(
        "--no-mlflow",
        action="store_true",
        help="CPU runs only: an unrecorded GPU run makes the next quota check under-count.",
    )
    p.add_argument("--experiment", default=TrainConfig.experiment)
    sim = p.add_argument_group("sim-to-real options (off by default)")
    sim.add_argument("--class-weight-clip", type=float, default=TrainConfig.class_weight_clip)
    sim.add_argument("--class-weight-power", type=float, default=TrainConfig.class_weight_power,
                     help="0.5 weighs classes by 1/sqrt(frequency)")
    sim.add_argument("--class-counts-spread", action="store_true",
                     help="count classes over frames spread over the split, not the first ones")
    sim.add_argument("--augment", action="store_true", help="L1 augmentation of training frames")
    sim.add_argument("--freeze-stem", action="store_true", help="do not train conv1..layer2")
    sim.add_argument("--frozen-bn", action="store_true", help="keep backbone BatchNorm statistics")
    sim.add_argument("--backbone-lr-scale", type=float, default=TrainConfig.backbone_lr_scale)
    sim.add_argument("--keep-best", action="store_true",
                     help="also save the best eval-split epoch as best_<hash>.pt")
    ft = p.add_argument_group("fine-tuning options (off by default)")
    ft.add_argument("--init", default="", help="start from this checkpoint's model weights")
    ft.add_argument("--train-clips", type=int, default=None,
                    help="train on this many clips of the split, drawn with --seed")
    ft.add_argument("--train-frame-stride", type=int, default=None,
                    help="train on every k-th frame of every clip, offset per clip from --seed")
    ft.add_argument("--train-videos", default="",
                    help="train only on these videos of the split, comma-separated (video01,video12)")
    ft.add_argument("--samples-per-epoch", type=int, default=None,
                    help="training samples drawn per epoch (whole permutations, then part of one)")
    ft.add_argument("--no-eval", action="store_true",
                    help="read no eval split; every epoch is checkpointed and the last one kept")
    ft.add_argument("--mix-source", default="",
                    help="a synthetic export's frames, trained alongside real train (its train split)")
    ft.add_argument("--mix-processed-dir", default="",
                    help="the directory holding that export's instances.json")
    ft.add_argument("--mix-share", type=float, default=None,
                    help="share of every epoch's samples drawn from the synthetic export")
    args = p.parse_args(argv)

    if args.eval_split == "test":
        print(
            "[osv.train] WARNING: evaluating on the held-out test split. Under R-25 the test "
            "set is a separate track an agent has no read access to; every touch belongs in "
            "the counter in docs/BENCHMARK.md."
        )

    config = TrainConfig(
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        pretrained=not args.no_pretrained, amp=not args.no_amp,
        train_limit=args.train_limit, eval_limit=args.eval_limit,
        eval_split=args.eval_split, num_workers=args.num_workers,
        experiment=args.experiment,
        class_weight_clip=args.class_weight_clip, class_weight_power=args.class_weight_power,
        class_counts_spread=args.class_counts_spread, augment=args.augment,
        freeze_stem=args.freeze_stem, frozen_bn=args.frozen_bn,
        backbone_lr_scale=args.backbone_lr_scale, keep_best=args.keep_best,
        init=args.init, init_sha256=sha256_file(Path(args.init)) if args.init else "",
        train_clips=args.train_clips, train_frame_stride=args.train_frame_stride,
        train_videos=",".join(sorted(v.strip() for v in args.train_videos.split(",") if v.strip())),
        samples_per_epoch=args.samples_per_epoch,
        no_eval=args.no_eval,
        mix_source=args.mix_source, mix_processed_dir=args.mix_processed_dir,
        mix_manifest_sha256=(
            sha256_file(Path(args.mix_processed_dir) / "instances.json") if args.mix_processed_dir else ""
        ),
        mix_share=args.mix_share,
    )
    train(config, device=args.device, out_dir=Path(args.out),
          resume=args.resume, skip_quota=args.skip_quota_check,
          use_mlflow=not args.no_mlflow)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["TrainConfig", "build_model", "evaluate", "train", "preflight_quota", "pin_seed"]
