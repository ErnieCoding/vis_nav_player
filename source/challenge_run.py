"""
Run any agent on a server challenge and record everything it does.

    uv run source/challenge_run.py --agent nav_agent:NavAgent --challenge <id> --tag approach-1

No questions: it starts the session itself (``--yes`` is implied), so only point it at practice
challenges with unlimited attempts. Headless by default; ``--show`` opens the viewer window and
the run's live page, as the agents' own scripts do (``--no-browser`` keeps the page closed).
Writes one folder per run,

    results/challenge_runs/<tag>/<challenge>/<YYYYmmdd-HHMMSS>/
      steps.jsonl     one line per act(): step, action, ticks, think time, and the agent's
                      own state (mode, status, pose, ... whatever it exposes; see probe())
      frames/         camera frames: the first 40 decisions, every --every-th, the last 300
      result.json     the server's verdict (points, SPL, distance, heading) and timing

and appends one line to results/challenge_runs/summary.csv. ``--agent`` is
``module:Class``; the class is built as ``Class(data_dir)`` (plus ``recognizer`` for the
NavAgent family), after the exploration data is downloaded.
"""

from __future__ import annotations

import collections
import csv
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import cli
import cv2
import numpy as np
from vis_nav_sdk import Action, run

# Several runs share the machine: a few OpenCV threads each, not one per core. (numpy's
# come from OMP_NUM_THREADS / OPENBLAS_NUM_THREADS, which must be set before it starts.)
cv2.setNumThreads(int(os.environ.get("CHALLENGE_THREADS", "4")))

RESULTS = Path("results") / "challenge_runs"
FIRST_FRAMES = 40  # decisions whose frame is always kept
LAST_FRAMES = 300  # ...and the frames of the last this many decisions


def git_commit() -> str:
    """The code's commit: a COMMIT file next to source/ (experiment snapshots), else git."""
    marker = Path(__file__).resolve().parents[1] / "COMMIT"
    if marker.exists():
        return marker.read_text().strip()
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "source"], capture_output=True, text=True
        )
        return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except OSError:
        return "?"


def action_name(action) -> str:
    try:
        return Action(int(action)).name or str(int(action))
    except ValueError:
        return str(int(action))


def jsonable(value):
    """Agent state for the log: numbers, strings, short lists; anything else as a string."""
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return round(float(value), 4)
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) <= 8:
        return [jsonable(v) for v in value]
    return str(value)[:200]


def probe(agent) -> dict:
    """What the agent is thinking: ``agent.debug()`` if it has one, else common attributes."""
    if hasattr(agent, "debug"):
        try:
            return {k: jsonable(v) for k, v in agent.debug().items()}
        except Exception as exc:  # noqa: BLE001 -- the log must never stop a run
            return {"debug_error": repr(exc)}
    state = {}
    for name in ("mode", "node", "confidence", "spots_left", "status", "pose", "handovers"):
        if hasattr(agent, name):
            state[name] = jsonable(getattr(agent, name))
    for owner in ("lm", "follower"):
        part = getattr(agent, owner, None)
        if part is not None and hasattr(part, "status"):
            state[f"{owner}_status"] = jsonable(part.status)
    return state


class Recorder:
    """Wraps an agent: the same decisions, plus a flight record."""

    def __init__(self, agent, out: Path, every: int) -> None:
        self.agent, self.out, self.every = agent, out, every
        (out / "frames").mkdir(parents=True, exist_ok=True)
        self.log = open(out / "steps.jsonl", "w", buffering=1)  # noqa: SIM115 -- open for the run
        self.decisions = 0
        self.last = collections.deque(maxlen=LAST_FRAMES)  # (decision, step, frame)
        self.viewer = None
        self.t_last = None

    # the SDK sets .viewer on the agent it runs; pass it through
    def __setattr__(self, name, value):
        if name == "viewer" and "agent" in self.__dict__:
            self.agent.viewer = value
        object.__setattr__(self, name, value)

    def setup(self, info) -> None:
        self.agent.setup(info)
        self.preflight = info.session_id == "preflight"  # the SDK's junk-frame check
        if self.preflight:
            return
        self.log.write(json.dumps({"event": "session", "session_id": info.session_id}) + "\n")
        self.decisions = 0
        for k, view in enumerate(info.targets):
            cv2.imwrite(str(self.out / "frames" / f"target_{k}.jpg"), view)

    def act(self, obs):
        t0 = time.perf_counter()
        try:
            reply = self.agent.act(obs)
        except Exception:
            self.log.write(json.dumps({"step": obs.step, "crash": traceback.format_exc()}) + "\n")
            raise
        think = (time.perf_counter() - t0) * 1000
        action, ticks = reply if isinstance(reply, tuple) else (reply, 1)
        entry = {
            "d": self.decisions,
            "step": obs.step,
            "left": obs.steps_left,
            "action": action_name(action),
            "ticks": int(ticks),
            "ms": round(think, 1),
            **probe(self.agent),
        }
        if getattr(self, "preflight", False):
            entry["preflight"] = True
            self.log.write(json.dumps(entry) + "\n")
            return reply
        self.log.write(json.dumps(entry) + "\n")
        frame_name = f"{self.decisions:06d}_{obs.step:06d}.jpg"
        if self.decisions < FIRST_FRAMES or self.decisions % self.every == 0:
            cv2.imwrite(str(self.out / "frames" / frame_name), obs.image)
        self.last.append((frame_name, obs.image))
        if int(action) & int(Action.CHECKIN):
            cv2.imwrite(str(self.out / "frames" / f"checkin_{obs.step:06d}.jpg"), obs.image)
        self.decisions += 1
        return reply

    def finish(self, result) -> None:
        for name, image in self.last:
            path = self.out / "frames" / name
            if not path.exists():
                cv2.imwrite(str(path), image)
        try:
            self.agent.finish(result)
        finally:
            self.log.close()

    def hud(self):
        return self.agent.hud() if hasattr(self.agent, "hud") else []

    def panel(self):
        return self.agent.panel() if hasattr(self.agent, "panel") else None


def session_record(challenge_id: str, since_ms: float) -> dict | None:
    """The server's record of the session this run started (the newest since ``since_ms``)."""
    from vis_nav_sdk.rest import Client

    try:
        sessions = Client(None).sessions(challenge_id)
    except Exception:  # noqa: BLE001
        return None
    mine = [s for s in sessions if s.get("started_at", 0) >= since_ms - 60_000]
    return max(mine, key=lambda s: s["started_at"]) if mine else None


def build_agent(spec: str, data_dir: Path, recognizer: str):
    module_name, class_name = spec.split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    try:
        return cls(data_dir, recognizer)
    except TypeError:
        return cls(data_dir)


def main() -> None:
    p = cli.parser(__doc__)
    p.add_argument("--agent", default="nav_agent:NavAgent", help="module:Class")
    p.add_argument("--tag", default="untagged", help="the approach, for the results folder")
    p.add_argument("--data", default=None, help="exploration data folder")
    p.add_argument("--recognizer", default="vlad")
    p.add_argument("--every", type=int, default=25, help="keep every this-many-th frame")
    p.add_argument(
        "--show",
        action="store_true",
        help="open the viewer window and the run's live page (--no-browser: no page)",
    )
    args = p.parse_args()
    challenge_id = cli.challenge(args)
    data_dir = cli.exploration_data(args, args.data)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    # a folder can't be named "local:7" on Windows
    out = RESULTS / args.tag / challenge_id.replace(":", "-") / stamp
    out.mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    print(f"challenge {challenge_id}  run folder: {out}  (commit {commit})", flush=True)

    t_start = time.time()
    agent = build_agent(args.agent, data_dir, args.recognizer)
    built_s = time.time() - t_start
    recorder = Recorder(agent, out, args.every)
    options = cli.run_options(args)  # viewer on; browser unless --no-browser
    options["confirm"] = False
    if not args.show:
        options.update(viewer=False, browser=False)
    started_ms = time.time() * 1000
    result, error = None, None
    try:
        result = run(recorder, challenge_id, **options)
    except BaseException as exc:  # noqa: BLE001 -- record it, then re-raise
        error = "".join(traceback.format_exception(exc))
        raise
    finally:
        wall_s = time.time() - t_start
        record = session_record(challenge_id, started_ms)
        summary = {
            "tag": args.tag,
            "agent": args.agent,
            "commit": commit,
            "challenge": challenge_id,
            "started": stamp,
            "agent_build_s": round(built_s, 1),
            "wall_s": round(wall_s, 1),
            "decisions": recorder.decisions,
            "error": error,
            "result": None
            if result is None
            else {
                "goal_tier": result.goal_tier,
                "points": result.points,
                "awarded": result.awarded,
                "spl": result.spl,
                "nav_steps": result.nav_steps,
                "distance_m": None if result.arrival is None else result.arrival.distance_m,
                "heading_deg": None if result.arrival is None else result.arrival.heading_deg,
            },
            "session": record,
        }
        (out / "result.json").write_text(json.dumps(summary, indent=1))
        row = {
            "started": stamp,
            "tag": args.tag,
            "commit": commit,
            "challenge": challenge_id,
            "outcome": (
                result.goal_tier if result else (record or {}).get("end_reason") or "no result"
            ),
            "points": result.points if result else 0,
            "distance_m": summary["result"]["distance_m"] if result else "",
            "heading_deg": summary["result"]["heading_deg"] if result else "",
            "spl": result.spl if result else 0,
            "steps": result.nav_steps if result else (record or {}).get("steps_used", ""),
            "wall_min": round(wall_s / 60, 1),
            "folder": str(out),
        }
        summary_csv = RESULTS / "summary.csv"
        new = not summary_csv.exists()
        with open(summary_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    # Piped output on Windows is cp1252, and the SDK's result panel prints a '≤': the run would
    # crash after the server scored it, and its verdict would never be recorded.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    main()
