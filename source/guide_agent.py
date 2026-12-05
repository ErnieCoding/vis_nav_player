"""
Guide agent: you drive, the robot guides (like GPS).

Every step the robot works out where it is (localizer) and the way to the goal (planner),
and shows it: spots to go, which way to turn to face the next photo, how sure it is, and a
warning when you stop getting closer. You drive with the arrow keys (combine them for arcs).

    uv run source/build_map.py --local 7       # once: build the map
    uv run source/guide_agent.py --local 7     # drive with guidance

Keys: arrows move, space checks in, esc quits.
"""

from __future__ import annotations

import cli
from keyboard_agent import KEYMAP
from nav.planner import plan_path
from nav.place_recognition import RECOGNIZERS
from nav_agent import STALL_DECISIONS, NavAgent
from vis_nav_sdk import WAIT, Action, Observation, run

LINED_UP_DEG = 5.0  # within this many degrees of the next photo: just drive


class GuideAgent(NavAgent):
    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        # 1. Where am I? Once per new frame (after a WAIT the same frame comes back).
        if obs.step != self.last_step:
            if self.last_step is not None:
                self.localizer.predict(obs.step - self.last_step)  # ticks moved since then
            self.localizer.update(self.recognizer.describe(obs.image))
            self.last_step = obs.step
        self.node, self.confidence = self.localizer.estimate()

        # 2. Which way to the goal?
        self.path = plan_path(self.map.graph, self.node, self.goal_nodes)
        if not self.path:
            # No goal reachable from where we think we are: the guess is probably wrong.
            # No guidance this step; you drive and look around so the localizer recovers.
            self.status = "lost: look around"
            return self._keys()
        leg, self.spots_left = self.plan_leg()
        if not self.keep_leg():
            self.leg, self.leg_age = leg, 0

        # Off-route warning: no spot closer to the goal for a while.
        if self.best_spots is None or self.spots_left < self.best_spots:
            self.best_spots, self.stalled = self.spots_left, 0
        else:
            self.stalled += 1
        warning = "   NOT GETTING CLOSER" if self.stalled >= STALL_DECISIONS else ""

        # 3. Guidance: which way to turn to face the next photo (information only, no move).
        measured = self.follower.heading_error(obs.image, self.leg)
        if measured is None:
            turn = "can't tell which way (look around)"
        else:
            angle, _explained = measured
            if abs(angle) <= LINED_UP_DEG:
                turn = "lined up: drive"
            elif angle > 0:
                turn = f"turn LEFT {angle:.0f} deg"
            else:
                turn = f"turn RIGHT {-angle:.0f} deg"
        way = "BACKWARD" if self.leg.reverse else "forward"
        self.status = f"{self.spots_left} spots to go; {turn}, then {way}{warning}"

        # 4. The move comes from you.
        return self._keys()

    def _keys(self) -> Action | tuple[Action, int]:
        """The arrow keys held right now, combined (up + left = an arc), as KeyboardAgent does."""
        if self.viewer is None:
            raise RuntimeError("GuideAgent needs the viewer window; run with viewer=True")
        keys = self.viewer.keys()
        if "space" in keys:
            return Action.CHECKIN
        if "escape" in keys:
            return Action.QUIT
        action = Action.IDLE
        for name, bit in KEYMAP.items():
            if name in keys:
                action |= bit
        return WAIT if action == Action.IDLE else (action, 1)

    def hud(self) -> list[str]:
        return ["arrows: move   space: check in   esc: quit"] + super().hud()


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data folder")
    parser.add_argument("--recognizer", choices=RECOGNIZERS, default="vlad", help="fingerprints")
    args = parser.parse_args()
    agent = GuideAgent(cli.exploration_data(args, args.data), args.recognizer)
    run(agent, cli.challenge(args), **cli.run_options(args))
