"""
Freeze a branch into experiments/<branch>/ so it can run on the server while work goes on.

    uv run source/testbed/snapshot.py approach-2-no-blind-checkin [--maps base]

The folder gets the branch's source/ (git archive, so uncommitted edits never leak in), a
COMMIT file, and links to the shared data/, results/ and .env. Its cache/ is its own, since
approaches build different maps; ``--maps base`` hard-links the shared every-5 maps from
experiments/base-cache/ (no copy, no disk) for approaches that do not change the map.
Then run, from that folder:  ../../.venv/bin/python source/challenge_run.py ...
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"


def snapshot(branch: str, maps: str | None) -> Path:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", branch], cwd=ROOT, text=True
    ).strip()
    folder = EXPERIMENTS / branch.replace("/", "_")
    if (folder / "source").exists():
        shutil.rmtree(folder / "source")
    folder.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "archive", branch, "source", "pyproject.toml"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    subprocess.run(["tar", "-x", "-C", str(folder)], input=archive.stdout, check=True)
    (folder / "COMMIT").write_text(f"{branch}@{commit}\n")
    for name in ("data", "results", ".env"):
        link = folder / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(os.path.relpath(ROOT / name, folder))
    (folder / "cache").mkdir(exist_ok=True)
    (folder / "logs").mkdir(exist_ok=True)
    if maps:
        source = EXPERIMENTS / f"{maps}-cache"
        for challenge in source.iterdir():
            dest = folder / "cache" / challenge.name
            if not dest.exists():
                subprocess.run(["cp", "-al", str(challenge), str(dest)], check=True)
    print(f"{folder}  ({branch}@{commit})")
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("branch")
    p.add_argument("--maps", default=None, help="hard-link experiments/<maps>-cache/* into cache/")
    args = p.parse_args()
    snapshot(args.branch, args.maps)
