#!/usr/bin/env python3
"""Prepare a release for the Hugging Face Hub, and check it once it is there.

    release_hf.py build  releases/<name>.yaml --weights-root <dir> --out <dir>
    release_hf.py verify <built folder>
    release_hf.py status

`build` turns training checkpoints into a folder that is ready to upload: weights only (no
optimiser state) as safetensors, the model card as README.md, and SHA256SUMS. It stops when a
checkpoint does not match its recorded hash, or when the card lacks the disclaimer (R-03), the
licence or a mandatory section.

It never uploads. Publishing outward is a human action, so `build` prints the command for a person
to run. `verify` then compares what the Hub serves with the built folder, and `status` lists the
releases that are described here but are not on the Hub yet. Neither needs a token.

`build` needs safetensors, which the project does not install by default:
    uv run --with safetensors scripts/release_hf.py build ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
HUB = "https://huggingface.co"
DISCLAIMER = "RESEARCH USE ONLY — NOT FOR CLINICAL USE"
SECTIONS = (
    "Clinical Disclaimer",
    "Model Description & Architecture",
    "Training Data & Licensing Inheritance",
    "Quantitative Evaluation",
    "Robustness / Edge-Case Breakdown",
    "Intended & Prohibited Uses",
)
KINDS = {"model": "models", "dataset": "datasets"}


class ReleaseError(Exception):
    """The release must not go out as it is."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_spec(path: Path) -> dict:
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [k for k in ("repo_id", "repo_type", "license", "card") if not spec.get(k)]
    if missing:
        raise ReleaseError(f"{path}: missing {', '.join(missing)}")
    if spec["repo_type"] not in KINDS:
        raise ReleaseError(f"{path}: repo_type must be one of {', '.join(KINDS)}")
    return spec


def check_card(text: str, licence: str) -> None:
    """Refuse a card without its front matter licence, the disclaimer or a mandatory section."""
    parts = text.split("---\n", 2)
    if len(parts) != 3 or parts[0].strip():
        raise ReleaseError("the card has no front matter")
    declared = (yaml.safe_load(parts[1]) or {}).get("license")
    if declared != licence:
        raise ReleaseError(f"the card declares licence {declared!r}, the release {licence!r}")
    if DISCLAIMER not in parts[2]:
        raise ReleaseError(f"the card lacks the disclaimer: {DISCLAIMER} (R-03)")
    headings = [line for line in parts[2].splitlines() if line.startswith("## ")]
    missing = [s for s in SECTIONS if not any(s in h for h in headings)]
    if missing:
        raise ReleaseError(f"the card lacks sections: {', '.join(missing)}")


def convert(source: Path, target: Path) -> None:
    """Write the weights of a training checkpoint as safetensors, without the optimiser state."""
    import torch
    from safetensors.torch import save_file

    state = torch.load(source, map_location="cpu", weights_only=True)["model"]
    save_file(
        {name: tensor.contiguous().clone() for name, tensor in state.items()},
        target,
        metadata={"format": "pt", "disclaimer": DISCLAIMER, "source": source.name},
    )


def build(spec_path: Path, weights_root: Path, out: Path) -> Path:
    spec = load_spec(spec_path)
    if spec["repo_type"] != "model":
        raise ReleaseError("build packs models only; a dataset folder is prepared by its exporter")
    card = (ROOT / spec["card"]).read_text(encoding="utf-8")
    check_card(card, spec["license"])
    if not spec.get("checkpoints"):
        raise ReleaseError(f"{spec_path}: no checkpoints")
    folder = out / spec["repo_id"].split("/")[1]
    if folder.exists() and any(folder.iterdir()):
        raise ReleaseError(f"{folder} is not empty; choose another --out or move it away")

    # Every hash is checked before anything is written, so a failed build leaves no folder behind.
    for item in spec["checkpoints"]:
        source = weights_root / item["path"]
        if not source.is_file():
            raise ReleaseError(f"no such checkpoint: {source}")
        if sha256(source) != item["sha256"]:
            raise ReleaseError(f"{source} does not match its recorded sha256")

    folder.mkdir(parents=True, exist_ok=True)
    for item in spec["checkpoints"]:
        convert(weights_root / item["path"], folder / item["as"])
    (folder / "README.md").write_text(card, encoding="utf-8")
    sums = [f"{sha256(p)}  {p.name}" for p in sorted(folder.iterdir())]
    (folder / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return folder


def hub(path: str) -> list | dict | None:
    """A public Hub API answer, or None when the repository is not there."""
    try:
        with urllib.request.urlopen(f"{HUB}/api/{path}", timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        # The Hub answers 401, not 404, for a repository that is missing or private.
        if error.code in (401, 404):
            return None
        raise


def find_spec(name: str) -> dict:
    for path in sorted((ROOT / "releases").glob("*.yaml")):
        spec = load_spec(path)
        if spec["repo_id"].split("/")[1] == name:
            return spec
    raise ReleaseError(f"no release is described for {name}")


def verify(folder: Path) -> None:
    """Compare the large files on the Hub with the built folder, by sha256."""
    spec = find_spec(folder.resolve().name)
    tree = hub(f"{KINDS[spec['repo_type']]}/{spec['repo_id']}/tree/main?recursive=true")
    if tree is None:
        raise ReleaseError(f"{spec['repo_id']} is not on the Hub, or is private")
    remote = {entry["path"]: entry for entry in tree}
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        entry = remote.get(name)
        if entry is None:
            raise ReleaseError(f"{name} is missing on the Hub")
        if "lfs" in entry and entry["lfs"]["oid"] != digest:
            raise ReleaseError(f"{name} differs on the Hub")
        if "lfs" not in entry and entry["size"] != (folder / name).stat().st_size:
            raise ReleaseError(f"{name} has another size on the Hub")


def status() -> list[tuple[str, bool]]:
    specs = [load_spec(p) for p in sorted((ROOT / "releases").glob("*.yaml"))]
    return [
        (s["repo_id"], hub(f"{KINDS[s['repo_type']]}/{s['repo_id']}") is not None) for s in specs
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p_build = commands.add_parser("build", help="pack a release into a folder")
    p_build.add_argument("spec", type=Path)
    p_build.add_argument("--weights-root", type=Path, required=True)
    p_build.add_argument("--out", type=Path, required=True)
    p_verify = commands.add_parser("verify", help="compare the Hub with a built folder")
    p_verify.add_argument("folder", type=Path)
    commands.add_parser("status", help="list releases that are not on the Hub yet")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            folder = build(args.spec, args.weights_root, args.out)
            spec = load_spec(args.spec)
            print(f"Ready: {folder}\nNothing has been uploaded. To publish it, a person runs:")
            print(f"  uvx hf upload {spec['repo_id']} {folder} . --repo-type {spec['repo_type']}")
        elif args.command == "verify":
            verify(args.folder)
            print("The Hub serves the same files.")
        else:
            for repo_id, published in status():
                print(f"{'published' if published else 'NOT PUBLISHED':14} {repo_id}")
    except ReleaseError as error:
        print(f"RELEASE STOPPED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
