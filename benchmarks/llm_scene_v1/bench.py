"""Test a model on your own computer: this file is ``bench.py`` in the folder you unpacked.

RESEARCH USE ONLY - NOT FOR CLINICAL USE.

    python3 bench.py setup    once: finds Blender, makes a small Python, writes the app's settings
    python3 bench.py pack     after the model has stopped: one zip to send, and the folder as new

Standard library only, and nothing of the engine: it goes to people who do not have it. It sends
nothing anywhere; ``setup`` downloads numpy and Pillow with pip.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

PACKAGES = ("numpy>=1.26", "pillow>=10")  # for check.py; any recent ones do
FIELDS = ("model", "effort", "app")
PROGRAMS = ("blender", "python", "frames")  # how a submission is run; the last one is not
MAX_BYTES = {"blender": 500_000_000, "python": 500_000_000, "frames": 12_000_000_000}  # unpacked
#: Ways of the Claude desktop app out of the folder that are no tools for this task.
CLOSED = ("terminal", "ccd_session", "ccd_session_mgmt", "ccd_directory", "scheduled-tasks",
          "claude-code-remote")  # fmt: skip
#: What the app hands to every shell and no program of the task needs.
SIGN_INS = {"ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN",
            "CLAUDE_CODE_MESSAGING_TOKEN", "SSH_AUTH_SOCK"}  # fmt: skip
SECRET = re.compile(rb"sk-(?:ant|or|proj)-[\w-]{20,}|gh[pousr]_\w{30,}|github_pat_\w{30,}|hf_\w{30,}|AIza[\w-]{30,}")  # fmt: skip
PICTURE = re.compile(rb"[A-Za-z0-9+/=]{2000,}")  # base64 in a conversation: any few letters turn up
BLENDERS = ("/opt/blender/blender", "/Applications/Blender.app/Contents/MacOS/Blender")


# --- the folder --------------------------------------------------------------------------------


def wrapper(program: Path, cores: int) -> str:
    """Holds a program to the cores of the task, where the system can."""
    last = min(cores, os.cpu_count() or cores) - 1
    hold = f"taskset -c 0-{last} " if shutil.which("taskset") else ""
    return f'#!/bin/sh\nexec nice -n 10 {hold}"{program}" "$@"\n'


def claude_settings(folder: Path, readable: list[Path]) -> dict[str, Any]:
    """What Claude Code reads from the folder: its shell sees nothing of the home directory but
    this folder and ``readable``, and its file tools stay here too. Any tool may be used, so the
    network is open; the person's sign-ins, which the app leaves in the shell's environment, are
    taken out of it. Connectors run outside the sandbox: the app asks the person before each.

    ``allowAllUnixSockets`` leaves out the sandbox's socket filter, which Ubuntu's AppArmor does
    not let start; hiding ``/run`` keeps the sockets that lead outside (Docker, the session bus)
    away instead.
    """
    needed = [folder, *readable]
    outside = [
        f"~/{name}/**" for name in ("Projects", ".claude", "Documents", "Downloads", "Desktop")
        if not any(p.is_relative_to(Path.home() / name) for p in needed)
    ]  # fmt: skip
    named = {n for n in os.environ if re.search(r"TOKEN|SECRET|PASSWORD|API_?KEY|CREDENTIAL", n)}
    hidden = [{"name": name, "mode": "deny"} for name in sorted(SIGN_INS | named)]
    return {
        "sandbox": {
            "credentials": {"envVars": hidden},
            "enabled": True,
            "failIfUnavailable": True,
            "autoAllowBashIfSandboxed": True,
            "allowUnsandboxedCommands": False,
            "filesystem": {
                "denyRead": ["~/", "/run", "/media", "/mnt"],
                "allowRead": [str(p) for p in needed],
                "denyWrite": [str(folder / "kit"), str(folder / "bin")],
            },
            "network": {
                "allowedDomains": ["*"],
                "allowAllUnixSockets": True,
            },
        },
        "permissions": {
            "allow": ["Bash", "Read(/**)", "Edit(/work/**)", "WebSearch", "WebFetch"],
            "deny": [
                *(f"mcp__{name}__*" for name in CLOSED),
                "Edit(/kit/**)",
                *(f"Read({p})" for p in outside),
            ],
        },
        "autoMemoryEnabled": False,
    }


def furnish(folder: Path, blender: Path, python: Path, readable: list[Path], cores: int) -> None:
    """What differs from computer to computer: the programs, the app's settings, a kit that
    cannot be written to."""
    for name in ("work", "bin", ".claude"):
        (folder / name).mkdir(exist_ok=True)
    for name, program in {"blender": blender, "python3": python}.items():
        (folder / "bin" / name).write_text(wrapper(program, cores))
        (folder / "bin" / name).chmod(0o755)
    settings = json.dumps(claude_settings(folder, readable), indent=1)
    (folder / ".claude/settings.json").write_text(settings)
    for path in (*(folder / "kit").rglob("*"), folder / "kit"):
        path.chmod(0o555 if path.is_dir() else 0o444)


def kit_faults(kit: Path) -> list[str]:
    """Files of the kit that are not as they were made."""
    faults = []
    for line in (kit / "SHA256SUMS").read_text().splitlines():
        want, name = line.split("  ", 1)
        path = kit / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != want:
            faults.append(name)
    return faults


def about(folder: Path) -> dict[str, str]:
    """What the model wrote down about itself; a stranger's file, so only short strings."""
    try:
        said = json.loads((folder / "work/about.json").read_text())
    except (OSError, ValueError):
        return {}
    return short(said)


def short(said: object) -> dict[str, str]:
    if not isinstance(said, dict):
        return {}
    kept = {k: str(said[k]).strip()[:80] for k in FIELDS if said.get(k)}
    return {k: v for k, v in kept.items() if v.lower() not in ("unknown", "...", "")}


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def program_of(submission: Path) -> str:
    """How it is run; a submission without ``run.json`` is a Blender script."""
    if not (submission / "run.json").exists():
        return "blender"
    said = _json(submission / "run.json")
    program = said.get("program") if isinstance(said, dict) else None
    if program not in PROGRAMS:
        raise SystemExit(f"run.json: program is {program!r}, not one of {', '.join(PROGRAMS)}")
    return str(program)


def packages_of(submission: Path) -> list[str]:
    """``requirements.txt``, exact versions only: pip reads options and addresses there too."""
    path = submission / "requirements.txt"
    lines = [x.split("#")[0].strip() for x in path.read_text().splitlines()] if path.is_file() else []  # fmt: skip
    for line in filter(None, lines):
        if not re.fullmatch(r"[A-Za-z0-9][\w.-]*(\[[\w,.-]+\])?==[\w.+!]+", line):
            raise SystemExit(f"requirements.txt: {line[:80]!r} is not name==version")
    return [x for x in lines if x]


def unfinished(submission: Path) -> str:
    """What is missing for it to be a result; "" when nothing is."""
    if program_of(submission) == "frames":
        there = any((submission / "frames/images").glob("*.png"))
        return "" if there else "submission/frames/images"
    return "" if (submission / "generate.py").is_file() else "submission/generate.py"


def tools_of(submission: Path) -> list[dict[str, str]] | None:
    """``TOOLS.json`` as it stands beside the result; None when the model wrote none."""
    said = _json(submission / "TOOLS.json")
    if not isinstance(said, list):
        return None
    keys = ("name", "version", "for", "cost_usd", "licence")
    listed = [tool for tool in said[:50] if isinstance(tool, dict)]
    return [{k: str(tool.get(k, "unknown"))[:200] for k in keys} for tool in listed]


def secrets_in(folder: Path) -> list[str]:
    """Files with something in them that looks like a key or a sign-in."""
    files = (p for p in sorted(folder.rglob("*")) if p.is_file() and not p.is_symlink())
    return [str(p.relative_to(folder)) for p in files if _holds_a_key(p.read_bytes())]


def _holds_a_key(data: bytes) -> bool:
    return bool(SECRET.search(data)) and bool(SECRET.search(PICTURE.sub(b" ", data)))


def plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def new_name(entries: Path, model: str, effort: str) -> str:
    """``<model>-<effort>-<n>``, the first n that is free."""
    parts = [model.split("/")[-1], "" if plain(effort) in plain(model) else effort]
    stem = re.sub(r"[^a-z0-9]+", "-", " ".join(parts).lower()).strip("-")[:60] or "model"
    n = 1
    while (entries / f"{stem}-{n}").exists():
        n += 1
    return f"{stem}-{n}"


# --- setup -------------------------------------------------------------------------------------


def _blender(given: str | None, wanted: str) -> Path:
    tried = []
    for name in [given] if given else [os.environ.get("OSVE_BLENDER"), "blender", *BLENDERS]:
        if not name or not (found := shutil.which(name)):
            continue
        said = subprocess.run([found, "--version"], capture_output=True, text=True).stdout
        first = (said.strip().splitlines() or ["says nothing"])[0]
        if first.startswith(f"Blender {wanted}."):
            return Path(found).resolve()
        tried.append(f"{found}: {first}")
    raise SystemExit(f"Blender {wanted} is needed (blender.org/download/lts). Give --blender PATH if it is "
                     f"elsewhere. Seen: {'; '.join(tried) or 'none'}")  # fmt: skip


def _python(folder: Path) -> Path:
    python = folder / ".python/bin/python3"
    if not python.exists():
        made = subprocess.run([sys.executable, "-m", "venv", str(folder / ".python")])
        if made.returncode:
            shutil.rmtree(folder / ".python", ignore_errors=True)
            raise SystemExit("this Python cannot make an environment; on Debian and Ubuntu: apt install python3-venv")  # fmt: skip
    if subprocess.run([str(python), "-m", "pip", "install", "-q", *PACKAGES]).returncode:
        raise SystemExit("pip could not install numpy and Pillow (see above); this needs the network once. "
                         "Or give --python PATH, a python3 that has both")  # fmt: skip
    return python


def setup(folder: Path, blender: str | None, python: Path | None) -> None:
    if platform.system() not in ("Linux", "Darwin"):
        raise SystemExit("Linux or macOS; on Windows do all of this inside WSL")
    if faults := kit_faults(folder / "kit"):
        raise SystemExit(f"the kit is not whole, unpack the archive again: {', '.join(faults[:5])}")
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is needed: install it with the system's package manager")
    spec = json.loads((folder / "kit/spec.json").read_text())
    program = _blender(blender, spec["blender"])
    python = python or _python(folder)
    # A Blender or a Python under the home directory would be hidden with the rest of it.
    places = {program.parent, python.resolve().parents[1]}
    readable = sorted(p for p in places if p.is_relative_to(Path.home()))
    furnish(folder, program, python, readable, spec["agent"]["cores"])
    subprocess.run([str(folder / "bin/python3"), "-c", "import numpy, PIL"], check=True)
    print(f"Ready. Open {folder} in your app in a new conversation, pick a model and an effort, and send:\n\n"
          "    Read START.md and do it.\n\nWhen it has stopped: python3 bench.py pack")  # fmt: skip


# --- pack --------------------------------------------------------------------------------------


def _ask(said: dict[str, str]) -> dict[str, str]:
    for key in FIELDS:
        if key not in said and sys.stdin.isatty():
            said |= short({key: input(f"The model did not know its {key}. What did you use? ")})
    if lost := [k for k in FIELDS if k not in said]:
        raise SystemExit("nobody knows: give " + " ".join(f"--{k} ..." for k in lost))
    return said


def pack(folder: Path, given: dict[str, str], credit: str) -> Path:
    """Moves the attempt out to ``<folder>_results/<name>`` and writes ``<name>.zip`` beside it."""
    submission = folder / "work/submission"
    program = program_of(submission)
    packages_of(submission)
    if missing := unfinished(submission):
        raise SystemExit(f"no work/{missing}: the model has not finished")
    files = sorted(p for p in submission.rglob("*") if "__pycache__" not in p.parts)
    if links := [p for p in files if p.is_symlink()]:
        raise SystemExit(f"a link cannot be sent: {links[0]}")
    files = [p for p in files if p.is_file()]
    if (size := sum(p.stat().st_size for p in files)) > (most := MAX_BYTES[program]):
        raise SystemExit(f"the submission has {size / 1e6:.0f} MB, more than {most / 1e6:.0f}")
    itself = about(folder)
    said = _ask(itself | short(given))
    results = folder.with_name(f"{folder.name}_results")
    name = new_name(results, said["model"], said["effort"])
    record = {
        "bench": json.loads((folder / "kit/spec.json").read_text())["id"],
        **said,
        "said_by_the_model": itself,
        "credit": credit,
        "program": program,
        "tools": tools_of(submission),
        "kit_sha256": hashlib.sha256((folder / "kit/SHA256SUMS").read_bytes()).hexdigest(),
        "kit_changed": kit_faults(folder / "kit"),
        "system": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores",
    }
    if held := secrets_in(submission):
        raise SystemExit(
            f"something that looks like a key is in {', '.join(held)}: take it out first"
        )
    home = str(Path.home()).encode()
    if named := [str(p.relative_to(submission)) for p in files if home in p.read_bytes()]:
        print(f"Your home directory is named in {', '.join(named)}: look before you send it.")
    (results / name).mkdir(parents=True)
    out = results / f"{name}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("pack.json", json.dumps(record, indent=1, ensure_ascii=False))
        for path in files:
            z.write(path, f"submission/{path.relative_to(submission)}")
    shutil.move(folder / "work", results / name / "work")
    (folder / "work").mkdir()
    if not record["tools"]:
        print("The model did not say which tools it used (TOOLS.json): tell us when you send it.")
    print(f"{out}, {out.stat().st_size / 1e6:.0f} MB\nIn it: the program, its notes, and {', '.join(said.values())}. The conversation stays with you.\n"
          "The folder is ready for the next model.")  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="bench.py", description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    make = steps.add_parser("setup", help="once")
    make.add_argument("--blender", help="its program file, if it is not found")
    make.add_argument(
        "--python", type=Path, help="a python3 with numpy and Pillow; default: made here"
    )
    send = steps.add_parser("pack", help="after the model has stopped")
    for key in FIELDS:
        send.add_argument(f"--{key}", default="", help="if the model did not know it, or was wrong")
    send.add_argument(
        "--credit", default="", help="how to name you beside the result; default: not at all"
    )
    args = parser.parse_args(argv)
    folder = Path(__file__).resolve().parent
    if args.step == "setup":
        setup(folder, args.blender, args.python)
    else:
        pack(folder, {k: getattr(args, k) for k in FIELDS}, args.credit)


if __name__ == "__main__":
    main()
