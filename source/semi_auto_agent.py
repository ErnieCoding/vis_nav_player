"""
Semi-automatic agent: Ernest's navigation (NavAgent) drives to the goal by itself, but every
check-in goes to the person. When the robot would check in, it stops and hands you the keys.

    uv run source/semi_auto_agent.py --local 7

At the goal, two things would make NavAgent check in on its own:
  - the last metre says CHECKIN (it is lined up)          -> hint "READY: ..."
  - NavAgent gives up on the last metre ("finish" mode)   -> hint "finishing: ..."
Both switch to manual mode instead. In manual mode (same keys as the test rig):
  arrows drive (combine them for arcs), L hands back to the last metre,
  space checks in, esc quits.
The last metre's LOST still goes back to navigation automatically, as in NavAgent.

MANUAL_FINISH = False gives NavAgent's fully automatic behaviour (for the headless testbed,
where nobody can press keys).
"""

from __future__ import annotations

import cli
from keyboard_agent import KEYMAP
from nav.place_recognition import RECOGNIZERS
from nav_agent import NavAgent
from vis_nav_sdk import WAIT, Action, Observation, run

MANUAL_FINISH = True  # False = check in automatically, like NavAgent (use for the testbed)


def is_checkin(move) -> bool:
    """A move can be an Action or (Action, ticks); is it a check-in?"""
    action = move[0] if isinstance(move, tuple) else move
    return action is not None and not isinstance(action, str) and bool(int(action) & int(Action.CHECKIN))


class SemiAutoAgent(NavAgent):
    def _reset_run(self) -> None:
        super()._reset_run()
        self.hint = ""  # what to do now, shown while you have control

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        if not MANUAL_FINISH:
            return super().act(obs)
        if self.mode == "manual":
            return self._manual(obs)

        move = super().act(obs)  # NavAgent: navigate, or let the last metre drive

        if self.mode == "finish":  # NavAgent gave up on the last metre: you finish instead
            return self._to_manual("finishing: line it up with the goal photo, then press space")
        if is_checkin(move):  # the last metre is lined up: you get the final say
            return self._to_manual("READY: at the goal, press space to check in")
        return move

    def _to_manual(self, hint: str) -> Action:
        self.mode = "manual"
        self.hint = hint
        return WAIT

    def _manual(self, obs: Observation) -> Action | tuple[Action, int]:
        """You drive. Same keys as the test rig."""
        if self.viewer is None:
            raise RuntimeError("manual mode needs the viewer window (or set MANUAL_FINISH = False)")
        keys = self.viewer.keys()
        if "space" in keys:
            return Action.CHECKIN
        if "escape" in keys:
            return Action.QUIT
        if "l" in keys:  # hand back to the last metre, with a fresh start
            self.lm.reset()
            self.mode = "last_metre"
            self.handover_step = obs.step
            self.handovers += 1
            self.hint = ""
            return WAIT
        action = Action.IDLE
        for name, bit in KEYMAP.items():
            if name in keys:
                action |= bit
        return WAIT if action == Action.IDLE else (action, 1)

    def hud(self) -> list[str]:
        lines = super().hud()
        if self.mode == "manual":
            lines.append("YOUR CONTROL - arrows: move   L: last metre   space: check in   esc: quit")
            lines.append(f"hint: {self.hint}")
        return lines


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data folder")
    parser.add_argument("--recognizer", choices=RECOGNIZERS, default="vlad", help="fingerprints")
    args = parser.parse_args()
    agent = SemiAutoAgent(cli.exploration_data(args, args.data), args.recognizer)
    run(agent, cli.challenge(args), **cli.run_options(args))
