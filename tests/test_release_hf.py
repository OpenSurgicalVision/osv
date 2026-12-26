"""scripts/release_hf.py: nothing incomplete is packed, and nothing is uploaded."""

import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("release_hf", ROOT / "scripts" / "release_hf.py")
release_hf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release_hf)

SPECS = sorted((ROOT / "releases").glob("*.yaml"))


def card(licence="cc-by-nc-sa-4.0", disclaimer=release_hf.DISCLAIMER, sections=release_hf.SECTIONS):
    body = "\n".join(f"## {i}. {name}\n" for i, name in enumerate(sections, 1))
    return f"---\nlicense: {licence}\n---\n\n**{disclaimer}**\n\n{body}"


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
def test_every_described_release_has_a_complete_card(path):
    spec = release_hf.load_spec(path)
    release_hf.check_card((ROOT / spec["card"]).read_text(encoding="utf-8"), spec["license"])


@pytest.mark.parametrize(
    "text",
    [
        card(licence="mit"),
        card(disclaimer="for research"),
        card(sections=release_hf.SECTIONS[:-1]),
        card().split("---\n", 2)[2],
    ],
    ids=["other licence", "no disclaimer", "missing section", "no front matter"],
)
def test_an_incomplete_card_is_refused(text):
    release_hf.check_card(card(), "cc-by-nc-sa-4.0")
    with pytest.raises(release_hf.ReleaseError):
        release_hf.check_card(text, "cc-by-nc-sa-4.0")


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A release of one tiny checkpoint, described under a temporary repository root."""
    torch = pytest.importorskip("torch")
    root, weights = tmp_path / "repo", tmp_path / "weights"
    (root / "releases").mkdir(parents=True)
    weights.mkdir()
    (root / "card.md").write_text(card(), encoding="utf-8")
    state = {"model": {"w": torch.arange(6.0).reshape(2, 3)}, "optimizer": {"lr": 1.0}}
    torch.save(state, weights / "a.pt")
    spec = {
        "repo_id": "someone/tiny",
        "repo_type": "model",
        "license": "cc-by-nc-sa-4.0",
        "card": "card.md",
        "checkpoints": [
            {"path": "a.pt", "sha256": release_hf.sha256(weights / "a.pt"), "as": "a.safetensors"}
        ],
    }
    path = root / "releases" / "tiny.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    monkeypatch.setattr(release_hf, "ROOT", root)
    return path, weights, tmp_path / "out"


def test_build_keeps_the_weights_and_drops_the_optimiser(release):
    load_file = pytest.importorskip("safetensors.torch").load_file
    folder = release_hf.build(*release)
    assert sorted(p.name for p in folder.iterdir()) == ["README.md", "SHA256SUMS", "a.safetensors"]
    tensors = load_file(folder / "a.safetensors")
    assert list(tensors) == ["w"] and tensors["w"].tolist() == [[0, 1, 2], [3, 4, 5]]
    with pytest.raises(release_hf.ReleaseError, match="not empty"):
        release_hf.build(*release)


def test_a_changed_checkpoint_stops_the_build_and_leaves_nothing(release):
    path, weights, out = release
    with (weights / "a.pt").open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(release_hf.ReleaseError, match="sha256"):
        release_hf.build(path, weights, out)
    assert not out.exists()


def test_verify_notices_a_different_file_on_the_hub(tmp_path, release, monkeypatch):
    folder = tmp_path / "tiny"
    folder.mkdir()
    (folder / "SHA256SUMS").write_text("aa  a.safetensors\n", encoding="utf-8")
    served = [{"path": "a.safetensors", "size": 1, "lfs": {"oid": "aa"}}]
    monkeypatch.setattr(release_hf, "hub", lambda _: served)
    release_hf.verify(folder)
    served[0]["lfs"]["oid"] = "bb"
    with pytest.raises(release_hf.ReleaseError, match="differs"):
        release_hf.verify(folder)
    monkeypatch.setattr(release_hf, "hub", lambda _: None)
    with pytest.raises(release_hf.ReleaseError, match="not on the Hub"):
        release_hf.verify(folder)


def test_the_tool_never_uploads():
    source = (ROOT / "scripts" / "release_hf.py").read_text(encoding="utf-8")
    assert "import huggingface_hub" not in source and "subprocess" not in source
