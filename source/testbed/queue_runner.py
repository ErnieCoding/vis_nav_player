"""
Run queued challenge runs one at a time for one challenge (the server allows one session per
challenge at a time; different challenges run in parallel, one runner each).

    uv run source/testbed/queue_runner.py <challenge_id>     # loops until experiments/queue/STOP

Queue: experiments/queue/<challenge_id>.txt, one job per line (append any time, # comments):

    <snapshot folder under experiments/>|<module:Class>|<tag>[|extra challenge_run.py args]

e.g.  approach-2-no-blind-checkin|nav_agent:NavAgent|approach-2-no-blind-checkin
      approach-7-vpr-megaloc|nav_agent:NavAgent|approach-7-vpr-megaloc|--recognizer megaloc
Finished jobs are listed in <challenge_id>.done; each run's output goes to
experiments/<folder>/logs/run_<challenge>_<time>.log and results/challenge_runs/.
Do not start a runner for a challenge that already has a session running (it would be
refused and the job marked done).
"""

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[2] / "experiments"
challenge = sys.argv[1]
qdir = EXP / "queue"
qdir.mkdir(parents=True, exist_ok=True)
queue, done = qdir / f"{challenge}.txt", qdir / f"{challenge}.done"
threads = os.environ.get("CHALLENGE_THREADS", "4")
env = dict(
    os.environ,
    OMP_NUM_THREADS=threads,
    OPENBLAS_NUM_THREADS=threads,
    MKL_NUM_THREADS=threads,
    CHALLENGE_THREADS=threads,
    PYTHONIOENCODING="utf-8",  # the SDK's result panel prints a '≤' (cp1252 has none)
)
while not (qdir / "STOP").exists():
    jobs = [line.strip() for line in queue.read_text().splitlines()] if queue.exists() else []
    finished = {line.strip() for line in done.read_text().splitlines()} if done.exists() else set()
    todo = [j for j in jobs if j and not j.startswith("#") and j not in finished]
    if not todo:
        time.sleep(20)
        continue
    job = todo[0]
    folder, agent, tag, *extra = job.split("|")
    log = EXP / folder / "logs" / f"run_{challenge}_{time.strftime('%Y%m%d-%H%M%S')}.log"
    log.parent.mkdir(exist_ok=True)
    print(time.strftime("%H:%M:%S"), "start", job, flush=True)
    command = [sys.executable, "source/challenge_run.py", "--agent", agent]
    command += ["--challenge", challenge, "--tag", tag, *shlex.split(extra[0] if extra else "")]
    with open(log, "w") as f:
        rc = subprocess.run(command, cwd=EXP / folder, stdout=f, stderr=subprocess.STDOUT, env=env)
    with open(done, "a") as f:
        f.write(job + "\n")
    print(time.strftime("%H:%M:%S"), "end", job, "rc", rc.returncode, flush=True)
