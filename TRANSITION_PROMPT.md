# Transition prompt — reaching 10/10 on the Visual Navigation Challenge

Paste this whole file to the next Claude session as its first message (or tell it to read
`TRANSITION_PROMPT.md` on `master`). It holds the original request, the facts learned, the
state of every branch, the results so far, and the plan. The work was interrupted when the
first machine (Linux, RTX 3080 laptop) shut down on 2026-12-08; it continues on a Windows 11
machine with an RTX 4090.

---

## 1. The original request (verbatim, from Ernest)

> Attached is the approach analysis document. Refer to the Ranked matrix of approaches.
> Confirm that you are able to retrieve it and see all of the matrix and the file. You may
> also refer to the rest of the file for the information regarding ticks, the approaches,
> etc. Be thorough.
>
> Here are the challenge id's to test out:
>
> 1. Small 21x21: d86a8f47a756
> 2. Midterm 31x31: 7334034f4eb3
> 3. Practice 41x41: fa948e96c322
> 4. Practice 51x51: 70594c50463a
>
> These challenge mazes do not use a real attempt, attempts are unlimited, you are allowed to
> do anything necessary to test it out on these mazes as provided. On each startup, the system
> will ask "want to use an attempt on the server" or similar: the answer yes YES (y), so you
> can test as much as you need.
>
> As far as I understand, the current approach implemented is exactly approach 1 from the
> matrix with the ability to make different options like building from every 1 or every 5.
>
> What I want you to do right now is to go through EVERY approach in that matrix, implement
> whatever is needed for each of them, test it out on all the mazes provided above (not local,
> but the actual challenge mazes). Go through EVERY approach except 10 and 11 - no need to
> implement these.
>
> Another approach that I want you to try along with the rest is from another team that has a
> 10/10 with <1k total steps and they get all points on all categories. The following is a
> series of messages from them directly regarding their approach:
>
> ```
> Monocular visual pose-graph slam
> Slam definitely helps build the best route. Have Claude implement its. Make loop closures
> with trajectory images. Use odometry based on key points drone current frame to last best
> matched image.
> rn we are using slam for the routting
> so we slam to get to the target and then a bunch of low level algorithms to orient ourselves
> automatically to max out on the score at the end
> for the targeting i wanted something that would be cheap to run but robust enough so it
> doesn't get confused with other targets - its easy for that portion to be cheap
> computationally because you aren't looking for the target anymore - you already know its in
> front of u so now its just lining it up with the goal frame. so i basically used what we had
> already learned by then and trained it on a bunch of the easy mazes.
> combo of sift, vlad and ransac
> ```
>
> Again, you MUST TRY ALL OF THESE APPROACHES - NO COMPROMISE. The goal is that you MUST
> perform autonomously and get through all of the approaches and the tests and bring us to
> 10/10 score - THIS IS THE GOAL WITHOUT COMPROMISE - WE MUST REACH 10/10.
>
> For EVERY approach that you try, create a separate branch for all the implementation with a
> distinct name that is easy to identify by the approach. Supervise EVERY test you do with any
> tools, metrics, and recordings that are available to you or that you can obtain or make
> yourself.
>
> You have permission to do anything necessary. You have access to anything, you don't need to
> ask me permission to access anything. Anything on the internet included. Do what needs to be
> done.
>
> Note that this will take a while and you MUST keep running.

The "attached analysis document" is
`../nav-analysis-2026-11-25/index.html` (a sibling folder of the repo on the old machine, not in
git: copy it over; section 4 below condenses what matters).

---

## 2. Setting up the new machine (Windows 11, RTX 4090)

1. `git clone git@github.com:ErnieCoding/vis_nav_player.git` and `git fetch --all`; every
   branch below is pushed. Start from `master`.
2. `uv sync` (core + dev + local simulator). Check that `vis-nav-sim` installs on Windows (it
   is a compiled wheel from the course index); if not, local testing (testbed) is unavailable
   but server runs still work.
3. GPU extras (approach 7, approach 9):
   `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`
   then `uv pip install huggingface_hub safetensors` (MegaLoc via torch.hub needs them), and
   for approach 9 `uv pip install kornia` or `git+https://github.com/cvg/LightGlue`.
   Use `uv pip install` into the project venv; `uv run` keeps extra packages (inexact sync).
4. `.env` (not in git): `VIS_NAV_API_KEY=...` (and optionally `VIS_NAV_CHALLENGE`). Copy it from
   the old machine or the course site.
5. Exploration data downloads on first use (`build_map.py --challenge <id>` or
   `challenge_run.py`), into `data/<challenge>/`. ~150–600 MB each.
6. Rebuild the base maps (they were on the old disk only, `cache/` and `experiments/` are
   gitignored): for each challenge `uv run source/build_map.py --challenge <id> --every 5`
   (21×21 ≈ 4 min, 31×31 ≈ 16 min, 41×41 longer, 51×51 ≈ 6 min on the old, overloaded laptop).
7. Windows caveats: `source/testbed/snapshot.py` now uses Python tarfile and per-file hard
   links, and falls back to a directory junction / file copy when symlinks need admin rights
   (or enable Developer Mode for symlinks). Hard links need one NTFS volume. Process pools use
   "spawn" on Windows: scripts that build metric maps have `if __name__ == "__main__"` guards.
   The old machine's EGL/pygame texture issue was Linux-only.
8. Limit threads when several runs share the machine: `OMP_NUM_THREADS=4`,
   `OPENBLAS_NUM_THREADS=4`, `CHALLENGE_THREADS=4` (the queue runner sets them). On the old
   machine, unlimited threads drove the load average to 170 on 20 cores and slowed everything.

---

## 3. Facts about the task (measured or read from the SDK / server)

**Scoring (each challenge's rubric):** goal = distance ≤ 0.2 m and heading ≤ 20°.
Distance ≤0.1 → 3, ≤0.15 → 2, ≤0.2 → 1. Heading ≤10° → 3, ≤15 → 2, ≤20 → 1.
SPL ≥0.95 → 4, ≥0.85 → 3, ≥0.75 → 2, ≥0.5 → 1. **10/10 = ≤0.1 m, ≤10°, SPL ≥ 0.95.**

**SPL** = oracle_steps / our steps (capped at 1). The oracle walks the cell-centre shortest
path with turns: `oracle_steps ≈ metres / 0.03 + turn_degrees / 3.4377` (checked: maze 21-3 =
7.6 m, 642.7° → 441). So SPL 0.95 leaves only ~5 % slack (≈23 ticks on a small maze).
Oracle steps derived from server results: **d86a8f47a756 (21×21) = 521**, **7334034f4eb3
(31×31) = 878**. 41×41 and 51×51 unknown yet (any scored run gives it: spl × nav_steps).

**Motion (local simulator, same code as the server):** FORWARD 0.03 m/tick, LEFT/RIGHT
3.44°/tick (0.06 rad); noise (0.3, 0.1) per tick on linear/angular speed. Arcs
(FORWARD|LEFT) move **0.0265 m and turn 1.52° per tick** (not 3 cm + 3.44°).
**BACKWARD inverts steering: BACKWARD|LEFT turns clockwise** (−7.6° over 5 ticks, measured).
Max 256 ticks per command. Spawn is (0.2, 2.6, yaw 0) in every maze; cells are 0.2 m,
cell (i, j) centred at (0.2i, 0.2j); walls are thin panels through wall cells' centres
(corridors 0.4 m between panels). The floor is a 1 m blue/white checkerboard on the world
axes; camera 0.21 m high, fx = 92, 320×240, ~120° FOV.

**Server:** one session at a time *per challenge* (different challenges can run in parallel);
session wall-time limit 3600 s; silence timeout 120 s; max 100,000 steps on these practice
challenges; unlimited attempts. A missed run returns no distance. `challenge_run.py` passes
`confirm=False`, so it never asks (Ernest's "answer yes" instruction). The site has a
trajectory endpoint (`/trajectory/<job_id>/data`) and a walls endpoint; **reading them was
denied by the permission classifier — do not use them**; supervise with our own flight
recorder and local ground truth.

**Challenge data (one photo per tick, server format):**

| id | maze | photos | drives | note |
|---|---|---|---|---|
| d86a8f47a756 | 21×21 | 7,203 | 3 | every-5 map: 64 shortcuts, 1 piece |
| 7334034f4eb3 | 31×31 | 16,062 | 3 | **same maze as the graded midterm `da90a443e215`** (identical target.jpg); goal (floor map, Oct) ≈ (4.6, 1.0, 162°) |
| fa948e96c322 | 41×41 | 27,094 | 3 | |
| 70594c50463a | 51×51 | 9,156 | 5 | sparse: every-5 map has 1 shortcut, 5 pieces (drives never join) |

---

## 4. The analysis matrix (condensed from nav-analysis-2026-11-25/index.html)

| # | Approach | What changes | Measured motivation |
|---|---|---|---|
| 0 | Baseline | SIFT, RootSIFT+VLAD, photo graph, Bayes filter, Dijkstra → spot legs → follower → last metre | 11/20 testbed runs scored 4–6, 9 scored 0; 2.7–46× oracle ticks; midterm map never arrived in 100k |
| 1 | Server data format | maps from every 5th photo, or constants retuned for 1 photo/tick; testbed at 1/tick | per-tick map → 248 wrong shortcuts; every-5 → 0 wrong, arrives |
| 2 | Never check in blind | finisher scans 360°, faces the best-supported view-0 heading, then checks in | 5/20 runs within 0.2 m lost all points on heading (23–65°) |
| 3 | Verify the goal | goal chosen by agreement of all four views, not the single best view | 2 of 3 big mazes picked a look-alike goal (0.4 m, 1.8 m off) |
| 4 | Smooth follower | pure-pursuit look-ahead, arcs up to ~45°, open-loop turns, no sweeps when sure | turning in place = 35–65 % of ticks |
| 5 | Metric map | pose-graph SLAM (odometry + VPR/planar-RANSAC loop closures, GTSAM Pose2) → occupancy grid → A*; MCL or grid Bayes filter | map paths 1.05–3.3× the true shortest; only option that makes SPL points realistic |
| 6 | More, safer shortcuts | VLAD top-20, mutual check, planar-motion 2-point RANSAC instead of F, keep H poster test | only 29–64 % of top-5 candidates are true; 25–70 % recall at F ≥ 25 |
| 7 | Better VPR + filter | MegaLoc/AnyLoc shortlist + geometric re-rank; filter with tick scaling, motion direction, recovery probability | localizer right 57–97 %, VLAD top-1 > 2 m off 23–28 % on big mazes |
| 8 | Last metre | hand over closer, fewer scans, check-in guard against a goal view on the wrong wall | last metre up to 46 % of ticks; 31-2026 checked in 112° off |
| 9 | Learned matching | SuperPoint/ALIKED + LightGlue | search turns 5–15 % of ticks; same-place AUC 0.70–0.88 |
| 10, 11 | ORB / ORB-SLAM3 | **skip (Ernest's instruction)** | |
| team | Monocular visual pose-graph SLAM | loop closures from trajectory images, keypoint odometry current frame → last best-matched image, SLAM for routing, low-level alignment at the goal (SIFT+VLAD+RANSAC) | the other team's 10/10 in < 1k steps |

---

## 5. Repository state — every branch (all pushed to origin)

| branch | tip | contents | status |
|---|---|---|---|
| `master` | see `git log` | baseline + server-format scaling (approach 1), tools (below), this file | ALIGNED_DEG = 50 in `nav/follower.py` is Ernest's own experiment (committed at handover) |
| `approach-1-server-format` | 7ca56b4 | = master before the tools: every-5 maps + spacing-aware constants (commit 21af900 "Scale navigation settings to each map's photo spacing") | **tested** on 3 challenges (results §7) |
| `fix-reverse-arcs` | e2fad31 | follower and last metre arcs steered the wrong way when reversing (BACKWARD inverts steering) | merged into approaches 2, 3, 8; folded into 4; **not on master** (master still has the bug) |
| `approach-2-no-blind-checkin` | 86f97e2 | finisher out of patience: scan 360° in 3-tick steps, keep the heading where view 0 is best supported (pure-rotation fit), turn back, verify, check in | runs on 21/31 started, killed by the shutdown — **re-run** |
| `approach-3-goal-verification` | 9fcc9e0 | `find_goal` by four-view agreement (sum of best inliers per view over a few map hops; ≥3 views confirm); `build_map.py --regoal` | offline: same goal place as before on 5 practice maps and on 21/31/51 challenges (so no change expected there); the 41-11 test (the known failure) was never finished — **re-test**; then run on challenges |
| `approach-4-smooth-follower` | fffbdc6 | arcs up to 45° with hysteresis (start below 38°), full open-loop turns on strong evidence (≤ 53 ticks), look-ahead photo up to 4 spots on straight stretches, turn by the localizer's heading-table guess instead of sweeping (confidence ≥ 0.6); includes the reverse-arc fix | local 31-3 (2 runs): out of steps at 10k, ended 1.35/1.76 m from goal (old code 1.87/3.24 m) — **run on challenges** |
| `approach-5b-floor-grid-metric` | 4935f07 | **the 10/10 candidate (WIP, untested end to end):** `nav/floor.py` (cm pose from floor checkerboard + wall grid), `nav/metric_map.py` (per-tick tracking of all exploration photos, free/wall cells, goal pose by four-view pure-turn matches), `metric_agent.py` (Dijkstra over (cell, heading) with oracle costs, corners-only turns, arcs for small errors, stuck detection, wall-ahead guard, goal line-up), `build_metric_map.py`, `testbed/check_metric_map.py`, `run_nav.py --agent metric` | **next**: validate map + agent locally, then challenges |
| `approach-6-more-shortcuts` | d223f24 | `geometry.planar_inliers` (exhaustive 2-point planar-motion fit, a few ms), `Matcher.match_mutual` + `Matcher.verify`, shortcut candidates top-20, poster test on planar inliers | offline (31-7, GT): AUC 0.820 vs 0.798, recall@25 0.65 vs 0.58, false passes 34 vs 39; challenge map builds were killed by the shutdown — **rebuild maps (`--every 5`) and run** |
| `approach-7-vpr-megaloc` | 5342e15 | `MegaLocRecognizer` (`--recognizer megaloc`), works on GPU (8448-D, ~15 ms/image) | **unfinished**: offline recall vs VLAD (`testbed/eval_vpr.py`), filter improvements (geometric re-rank of top-k, recovery probability, motion direction), rebuild maps with `--recognizer megaloc`, run (queue extra arg `--recognizer megaloc`) |
| `approach-8-last-metre` | 4577048 | hand over at the goal photos' own spot, last-metre scan = one circle by tick count in 3-tick steps, scan after 8 stuck turns, check-in guard `Facing.views_agree` (goal views that match must agree on where view 0 is) | **run on challenges** |
| `floor-nav-recovered` | 6d4e4d7 | the October floor-grid branch (deleted, recovered from git objects): FloorAgent, floor_map (needed the place map), validated 8–10/10 in sim; failed on the server (attempt 2: stuck at a wall believing it moved; attempt 3: phantom free cell + back-off bug) | reference only; 5b supersedes it |
| `nav-bernard` | f7dd32b | teammate's branch (merged into master earlier) | untouched |
| tag `scored-6pts-attempt1` | 6023c38 | the code that scored 6/10 on the graded midterm | |

Not yet started: **approach 5** (GTSAM pose graph + occupancy + A* + MCL, as the matrix
describes), **approach 9** (SuperPoint/ALIKED + LightGlue), **team approach** (pose-graph SLAM
+ keyframe-relative keypoint odometry + goal alignment). Suggested branch names:
`approach-5-pose-graph-mcl`, `approach-9-learned-matching`, `approach-team-visual-pose-graph-slam`.

---

## 6. Tools (on master)

- `source/challenge_run.py` — runs any agent on a server challenge headless, no questions;
  flight recorder `results/challenge_runs/<tag>/<challenge>/<time>/` (`steps.jsonl` with the
  agent's state each decision — agents can expose `debug()`; frames: first 40, every 25th, last
  300, check-in; `result.json` with server verdict + session timing); appends
  `results/challenge_runs/summary.csv`. `--agent module:Class --tag <branch> [--recognizer ..]`.
- `source/testbed/snapshot.py <branch> [--maps base]` — freezes a branch into
  `experiments/<branch>/` (git archive + links to data/results/.env, own cache; `--maps base`
  hard-links `experiments/base-cache/*`). Run challenges from snapshots so editing branches
  never changes a running test.
- `source/testbed/queue_runner.py <challenge>` — sequential queue per challenge
  (`experiments/queue/<challenge>.txt`, lines `folder|module:Class|tag[|extra args]`).
- `source/testbed/watch_runs.py [filter]` — live status of all runs.
- `source/testbed/run_nav.py --size N --mazes S --every 1 --agent nav|metric|semi` — local
  testbed with ground truth (`--every 1` = server-format recording into `data/tick-N-S/`);
  `record_eval.py --sizes N --seeds S --every 1` records practice mazes.
- `source/testbed/eval_vpr.py`, `eval_verification.py`, `eval_goal_photos.py` — offline checks
  on practice maps with ground truth.
- Cache files are written atomically (`nav.data.write_atomic`) so hard-linked maps are safe.

Workflow used: develop on a branch in a git worktree (`experiments/dev`), commit, snapshot,
queue the snapshot on all four challenges, watch, read the flight records, iterate.

---

## 7. Results so far (server, this session)

| approach | challenge | points | dist m | heading ° | SPL | steps |
|---|---|---|---|---|---|---|
| 1 (master be87c90) | 21×21 d86a8f47a756 | 3 | 0.122 | 15.1 | 0.024 | 21,446 |
| 1 | 31×31 7334034f4eb3 | 6 | 0.035 | 3.1 | 0.083 | 10,543 |
| 1 | 51×51 70594c50463a | — | — | — | — | aborted at 84,160 (shutdown; was at the goal spot, never handed over) |
| 2 | 21×21, 31×31 | — | — | — | — | aborted early (shutdown) |

Earlier history: graded midterm attempt 1 = 6/10 (0.03 m, 4°, 48,557 steps); a practice run on
7334034f4eb3 before this session = 6/10 in 58,014 steps; floor agent attempts 2 and 3 = 0.

---

## 8. Findings from this session

1. **Reverse arcs steered the wrong way** in the follower and the last metre (BACKWARD inverts
   steering). Explains long backward stalls (e.g. maze 41-3 log: `BACKWARD|LEFT x5` for
   ~2,000 ticks). Fix on `fix-reverse-arcs`; master and approach 1 still have it.
2. Arcs turn only 1.52°/tick and move 2.65 cm/tick, so an arc correction of θ needs
   θ/1.52 ticks; the follower used θ/3.44 (under-corrects, re-measures).
3. The follower's wall check runs only after straight drives ≥ 3 ticks; blocked arcs are never
   detected (the 41-3 stall). Stall detector resets on spot-count jitter.
4. With 1 photo/tick, every photo/hop/spot constant was off 5× (fixed on master by scaling with
   the map's ticks per photo; at 5 ticks/photo identical results, verified tick for tick).
5. Per-tick metric tracking: a small floor refine (xy 0.02 m, 1.5°, 5 steps) gives 0.66 cm /
   0.39° median error (max 3.4 cm / 4°) on 800 photos of maze 21-3; the wide refine cost
   157 ms/photo vs 64 ms.
6. Planar-motion verification beats F-RANSAC slightly and is faster (approach 6 numbers above).
7. MegaLoc loads via `torch.hub.load("gmberton/MegaLoc", "get_trained_model")`.
8. The other team's 761 steps with SPL 1.0 suggests beating the oracle: arcs combine moving and
   turning, and any-angle paths through rooms are shorter than the oracle's cell-centre path.

---

## 9. Next steps (in this order)

1. **Approach 5b (highest priority, the 10/10 path).**
   - `uv run source/testbed/record_eval.py --sizes 21 --seeds 3 --every 1` (and 31, 41, 51), then
     `uv run source/testbed/check_metric_map.py --data data/tick-21-3 --build`: pose error, phantom
     free cells (must be 0 on the route), goal error (≤ 3 cm, ≤ 2°). Tune `SEEN_MIN`,
     `WALL_SHARE`, `CENTRE_R` (counts scale with photos: one per tick).
   - `uv run source/testbed/run_nav.py --agent metric --size 21 --mazes 3,7,11 --every 1 --runs 3`
     (and 31/41/51): target SPL ≥ 0.95, ≤ 0.1 m, ≤ 10°. Check the plan's cost vs the oracle's
     (`truth.json` oracle_steps), corner handling, the final line-up, arcs (sign when reversing:
     the agent only drives forward).
   - Build metric maps for the four challenges (`build_metric_map.py --challenge <id>`), sanity-
     check the drawings (`cache/<id>/metric_map.png`), run on all four, read the flight records
     (`debug()` logs pose, cell, floor share, wall points, plan length, blocked edges).
   - Robustness for the server: stuck/blocked handling (back off, block the edge), a global
     consistency check against exploration photos near the believed pose (catches a 0.2 m
     periodic slip), and a safe fallback (e.g. hand over to the topological agent) if lost.
   - To beat the oracle: arcs at corners where the corridor allows, any-angle paths in rooms,
     arrive already facing the goal heading.
2. **Re-run the killed/queued approaches on all four challenges** (2, 3, 4, 8; 1 on 41×41 and
   51×51). Build the 41×41 base map first. Consider merging `fix-reverse-arcs` into master and
   re-running approach 1 with it, as a fair baseline.
3. **Approach 6**: rebuild its maps (`--every 5`, slower: 20 candidates), check wrong-shortcut
   counts on a practice map with ground truth, run.
4. **Approach 7**: finish (eval_vpr, filter re-rank/recovery/direction), rebuild maps with
   megaloc, run with `--recognizer megaloc`.
5. **Approach 9**: SuperPoint/ALIKED + LightGlue (kornia or cvg/LightGlue) in `Matcher`
   (shortcuts + follower), run.
6. **Approach 5** (matrix version): pose graph over exploration photos (per-tick action odometry
   + VPR/planar loop closures; GTSAM `pip install gtsam` or scipy least squares), occupancy grid
   from poses + floor sightings, A*, MCL with odometry + VPR likelihood; reuse metric_agent's
   controller.
7. **Team approach**: pose-graph SLAM map (as 5) + live keypoint odometry: match the current
   frame to the last best-matched exploration keyframe, relative pose (planar model; metric
   scale from the floor plane / known camera height 0.21 m), pose = keyframe pose ∘ relative;
   at the goal, SIFT+VLAD+RANSAC alignment to the goal views.
8. Combine the best pieces into one agent; repeat runs until 10/10 on all four challenges.
   Record every run (tag = branch name) and keep `summary.csv` as the scoreboard.

---

## 10. Constraints and preferences

- Each approach on its own clearly named branch; supervise every test (flight recorder, local
  ground truth); keep running autonomously.
- Do not use the server's trajectory/walls endpoints (denied); never use ground-truth maze
  data inside an agent.
- Ernest runs `uv run`; commit only what was asked; push when asked (he asked to push at this
  handover).
- Don't create clutter outside the repo; `experiments/`, `cache/`, `data/`, `results/` are
  gitignored working folders.
