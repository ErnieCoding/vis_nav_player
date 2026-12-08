"""
Live summary of the challenge runs under results/challenge_runs/ (finished and running).

    uv run source/testbed/watch_runs.py [substring of tag/challenge to filter]
"""

import collections
import contextlib
import json
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "results" / "challenge_runs"
want = sys.argv[1] if len(sys.argv) > 1 else ""
for run in sorted(root.glob("*/*/*")):
    if want not in str(run) or not (run / "steps.jsonl").exists():
        continue
    lines = []
    with open(run / "steps.jsonl") as log:
        for line in log:
            with contextlib.suppress(json.JSONDecodeError):  # a line cut off by a shutdown
                lines.append(json.loads(line))
    steps = [x for x in lines if "step" in x and not x.get("preflight")]
    head = f"{run.parent.parent.name:32s} {run.parent.name} {run.name}"
    if (run / "result.json").exists():
        r = json.loads((run / "result.json").read_text())
        rr, sess = r.get("result") or {}, r.get("session") or {}
        print(
            f"{head}  DONE  pts={rr.get('points')} spl={rr.get('spl')} d={rr.get('distance_m')} "
            f"h={rr.get('heading_deg')} steps={rr.get('nav_steps') or sess.get('steps_used')} "
            f"end={sess.get('end_reason') or sess.get('status')} wall={r.get('wall_s')}s"
        )
        continue
    if not steps:
        print(f"{head}  starting")
        continue
    last = steps[-1]
    age = time.time() - (run / "steps.jsonl").stat().st_mtime
    ticks = collections.Counter()
    for a, b in zip(steps, steps[1:], strict=False):
        ticks[a.get("mode", "?")] += b["step"] - a["step"]
    ms = sum(s.get("ms", 0) for s in steps[-200:]) / max(1, len(steps[-200:]))
    status = last.get("status") or last.get("lm_status") or ""
    state = "RUNNING" if age < 300 else f"STOPPED? (no line for {age / 60:.0f} min)"
    print(
        f"{head}  {state} step {last['step']:6d} dec {len(steps):5d} {ms:5.0f}ms/dec "
        f"modes {dict(ticks)} | {str(status)[:100]}"
    )
