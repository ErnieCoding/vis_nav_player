# Navigation experiments (Bernard, branch `nav-bernard`)

Built on `localization-navigation` (Ernest's nav stack + the last metre). Tested with
`source/testbed/run_nav.py` (headless, fully automatic, deterministic per maze/run).

## Summary

| Change | Result | Status |
|---|---|---|
| `ALIGNED_DEG` 20 -> 30 (`nav/follower.py`) | 0 of 10 runs out of steps (vs 3 of 10); total ticks 45,165 vs 57,558 | **kept** |
| `LONG_TICKS` 8 -> 16 (longer drives on straights) | worse on 9 of 10 runs, 1 out of steps; total 54,202 | dropped (back to 8) |
| Floor mask (`FLOOR_MASK` in `nav/matching.py`) | shortcut edges 260 -> 163 on 41x41 maze 7; both runs out of steps | dropped (left in, switched off) |
| `semi_auto_agent.py`: every check-in goes to a person | local maze 7: 0.01 m, 0 deg, PERFECT 6/10 | for the human-in-the-loop run |
| `guide_agent.py`: person drives, robot shows the route | hard to follow by hand | not used |

Test set: `--size 41 --mazes 3,7 --runs 2` and `--size 21 --mazes 3,7,11 --runs 2` (10 runs).

## Where the ticks go (41x41 maze 7, ALIGNED_DEG 20, `--log`)

5,318 ticks vs 859 best (SPL 0.16); localization was right 98% of the time.

| Activity | Ticks |
|---|---|
| Turning in place (follower "turn to line up" + "search") | ~3,300 |
| Driving (straight + arcs) | ~1,600 (already ~2x the best route) |
| Last metre | ~400 |

Two causes of low SPL:
1. **Following**: stops to turn and line up at almost every spot (median correction 21 deg, just over the old 20 deg cutoff).
2. **Route length**: the graph only knows the explorer's drives, so even the planned path is ~2x the best.

## Ticks per run (10,000 = out of steps)

| Maze | Run | ALIGNED 20 | ALIGNED 30 | 30 + LONG 16 |
|---|---|---|---|---|
| 41-3 | 0 | 4,630 | 5,412 | 5,930 |
| 41-3 | 1 | 5,326 | 6,491 | 7,070 |
| 41-7 | 0 | 5,318 | 4,841 | 6,064 |
| 41-7 | 1 | 10,000 | 7,191 | 10,000 |
| 21-3 | 0 | 2,495 | 2,135 | 2,751 |
| 21-3 | 1 | 1,368 | 1,554 | 1,896 |
| 21-7 | 0 | 4,455 | 6,605 | 6,177 |
| 21-7 | 1 | 10,000 | 7,173 | 8,772 |
| 21-11 | 0 | 10,000 | 2,141 | 2,757 |
| 21-11 | 1 | 3,966 | 1,622 | 2,785 |

Single runs are noisy (41-7 failed at 35 deg and 50 deg but arrived at 40 deg), so compare across all 10.

## Ideas not tried yet

- **More shortcut edges** (the floor mask showed fewer shortcuts = longer routes): try lowering `MIN_INLIERS` (25) in `nav/matching.py`, watching for wrong shortcuts.
- **Turning at corners**: most turning happens at multi-photo spots, not on straights.
- Several runs checked in 9-15 cm from the goal but 29-132 deg off heading (0 points); a person checking in (`semi_auto_agent.py`) fixes those.
