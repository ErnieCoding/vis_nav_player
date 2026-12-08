"""
Freeze a branch into experiments/<branch>/ so it can run on the server while work goes on.

    uv run source/testbed/snapshot.py approach-2-no-blind-checkin [--maps base]

The folder gets the branch's source/ (git archive, so uncommitted edits never leak in), a
COMMIT file, and links to the shared data/, results/ and .env (symlinks; on Windows without
symlink rights, a directory junction, and .env is copied). Its cache/ is its own, since
approaches build different maps; ``--maps base`` hard-links the shared every-5 maps from
experiments/base-cache/ (no copy, no disk) for approaches that do not change the map.
Then run, from that folder:  <repo>/.venv/<bin>/python source/challenge_run.py ...
(or queue it: source/testbed/queue_runner.py).
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"


def link(target: Path, link_path: Path) -> None:
    """A symlink, or on Windows without the right a junction (folders) or a copy (files)."""
    try:
        link_path.symlink_to(os.path.relpath(target, link_path.parent), target.is_dir())
    except OSError:
        if sys.platform == "win32" and target.is_dir():
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link_path), str(target)], check=True)
        elif target.is_file():
            shutil.copy2(target, link_path)
        else:
            raise


def hardlink_tree(source: Path, dest: Path) -> None:
    """cp -al: the same files under a second name (atomic writes replace, never modify)."""
    for folder, _, files in os.walk(source):
        out = dest / Path(folder).relative_to(source)
        out.mkdir(parents=True, exist_ok=True)
        for name in files:
            if not (out / name).exists():
                os.link(Path(folder) / name, out / name)


def snapshot(branch: str, maps: str | None) -> Path:
    git = ["git", "-C", str(ROOT)]
    commit = subprocess.check_output([*git, "rev-parse", "--short", branch], text=True).strip()
    folder = EXPERIMENTS / branch.replace("/", "_")
    if (folder / "source").exists():
        shutil.rmtree(folder / "source")
    folder.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        [*git, "archive", "--format=tar", branch, "source", "pyproject.toml"],
        capture_output=True,
        check=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(folder, filter="data")
    (folder / "COMMIT").write_text(f"{branch}@{commit}\n")
    for name in ("data", "results", ".env"):
        if not (folder / name).exists() and (ROOT / name).exists():
            link(ROOT / name, folder / name)
    (folder / "cache").mkdir(exist_ok=True)
    (folder / "logs").mkdir(exist_ok=True)
    if maps:
        source = EXPERIMENTS / f"{maps}-cache"
        for challenge in source.iterdir():
            hardlink_tree(challenge, folder / "cache" / challenge.name)
    print(f"{folder}  ({branch}@{commit})")
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("branch")
    p.add_argument("--maps", default=None, help="hard-link experiments/<maps>-cache/* into cache/")
    args = p.parse_args()
    snapshot(args.branch, args.maps)
