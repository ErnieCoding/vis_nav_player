"""Command-line arguments shared by every agent script, and the ``.env`` they fall back on."""

from __future__ import annotations

import argparse
import functools
import os
from pathlib import Path

from vis_nav_sdk import Client, SimError

ROOT = Path(__file__).resolve().parents[1]


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Read ``KEY=value`` lines from ``.env`` into the environment. Blank lines and ``#`` comments
    are skipped; values may be quoted. This is how the key and the challenge id are kept out of
    shell configuration and shell history: two lines in a file the repository ignores.

    The file wins over a value the environment already has. VS Code's
    ``python.terminal.useEnvFile`` copies ``.env`` into each terminal when it opens, so such a
    value is usually a stale copy: after the challenge in ``.env`` changed, the old one went on
    being run. To run something else once, pass ``--challenge`` (or ``--api-key``)."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            os.environ[key] = value


def parser(description: str) -> argparse.ArgumentParser:
    load_dotenv()
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--challenge",
        default=os.environ.get("VIS_NAV_CHALLENGE"),
        help="challenge id from the course site (or VIS_NAV_CHALLENGE in .env)",
    )
    p.add_argument(
        "--local",
        nargs="?",
        const=os.environ.get("VIS_NAV_SEED", "7"),
        metavar="SEED",
        help=(
            "run on the local simulator instead of the server, in the maze this seed "
            "generates (default 7; the same seed is the same maze on every machine). "
            "No attempt is spent. The first run downloads the texture pack (123 MB)."
        ),
    )
    p.add_argument("--api-key", default=None, help="your API key (or VIS_NAV_API_KEY in .env)")
    p.add_argument(
        "--server", default=None, help="API base URL (or $VIS_NAV_SERVER; default: course server)"
    )
    p.add_argument("--yes", action="store_true", help="start without asking")
    p.add_argument(
        "--no-browser", action="store_true", help="do not open the run's page on the site"
    )
    p.add_argument("--no-check", action="store_true", help="skip the pre-flight check")
    p.add_argument(
        "--max-steps",
        type=int,
        default=10_000,
        help="step budget for --local runs (default 10000; a challenge sets its own)",
    )
    return p


def challenge(args: argparse.Namespace) -> str:
    """What to run on: ``local:<seed>`` with ``--local``, else the challenge id."""
    if args.local is not None:
        return f"local:{int(args.local)}"
    if not args.challenge:
        raise SystemExit("--challenge (or VIS_NAV_CHALLENGE in .env) is required, or --local")
    return args.challenge


def run_options(args: argparse.Namespace) -> dict:
    options = {
        "api_key": args.api_key,
        "server": args.server,
        "viewer": True,
        "check": not args.no_check,
        "confirm": False if args.yes else None,
        "browser": False if args.no_browser else None,
    }
    if args.local is not None:
        # The SDK's local session defaults to a 60,000-step budget and no anti-aliasing;
        # use the challenge's budget and render the way the server does.
        options.update(max_steps=args.max_steps, msaa=4)
        # The texture pack now, before run() opens the viewer: on Linux, once pygame's window
        # exists the simulator's GPU setup panics (EGL "BadAccess").
        options["textures"] = local_textures()
    return options


@functools.cache
def local_textures():
    """The local simulator's texture pack, loaded once per process (downloaded on first use)."""
    try:
        import vis_nav_sim as sim
    except ImportError:
        raise SystemExit(
            "--local needs the vis-nav-sim package, which `uv sync` installs; run it again"
        ) from None
    try:
        return sim.Textures.find()
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from None


def exploration_data(args: argparse.Namespace, data_dir: str | None) -> Path:
    """The dataset directory for the challenge: downloaded on first use, or, with
    ``--local``, recorded on first use by the local simulator in the same format."""
    if data_dir:
        return Path(data_dir)
    challenge_id = challenge(args)
    if args.local is not None:
        return record_exploration_data(int(args.local))
    try:
        client = Client(args.api_key, server=args.server)
        path = client.download_exploration_data(challenge_id, "data")
    except SimError as exc:
        raise SystemExit(f"could not fetch the exploration data: {exc}") from None
    print(f"exploration data: {path}")
    return path


def record_exploration_data(seed: int, dest: str | Path = "data") -> Path:
    """``data/local-<seed>/``: what a challenge on this maze would hand out -- three drives
    through it, a frame every five ticks, ``target.jpg`` -- recorded here the first time."""
    path = Path(dest) / f"local-{seed}"
    if (path / "target.jpg").exists():
        return path
    textures = local_textures()
    import vis_nav_sim as sim

    print(f"recording exploration data for local maze {seed} into {path} ...", flush=True)
    world = sim.Simulator(
        textures, seed, motion_noise=sim.DEFAULT_NOISE, motion_seed=seed, msaa=4
    )  # msaa=4: anti-aliased like the server's frames, so photos match live frames
    summary = world.record(path, routes=3, seed=seed, capture_every=5)
    (path / "ticks_per_photo.txt").write_text("5\n")  # nav.data.capture_every reads it
    print(f"exploration data: {path} ({summary['frames']} frames on {summary['routes']} routes)")
    return path
