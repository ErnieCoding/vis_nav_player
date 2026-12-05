"""
Guided driving: you drive with the arrow keys, the navigation tells you where to go.

    uv run source/guided_agent.py --local 3 --data data/eval-31-3   # practise on a local maze
    uv run source/guided_agent.py                                   # the challenge in .env

The panel under the camera shows one instruction at a time, in large type: which way to
turn, when to drive, and the photo your camera should look like ("MATCH THIS VIEW"). The
map, localizer and planner are nav_agent.py's; only the driver changes. The autopilot is
nav_agent.py itself: hand it the wheel whenever you like, take it back with any arrow key.

    arrows        drive, one tick per frame (hold two for an arc)
    a             autopilot on / off
    x             "this hint is wrong": give up the shortcut it crosses, or, on a recorded
                  drive, loosen where the localizer thinks you are; then plan again
    space space   check in: scores and ends the run (press twice within 2 s)
    esc esc       quit without a score (press twice within 2 s)

At the goal, the autopilot's last metre is the precise part (measured 0.02-0.08 m and 1-7
degrees off at check-in): get close, then press A.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cli
import cv2
import numpy as np
from nav.data import REFERENCE_SPACING, read_image
from nav.follower import ALIGNED_DEG, ARC_DEG, GOOD_EXPLAINED, TICK_DEG
from nav.geometry import relative_pose
from nav.homing import TURN_EXPLAINED
from nav.place_recognition import RECOGNIZERS
from nav.planner import plan_path
from nav_agent import MIN_CONFIDENCE, NavAgent
from vis_nav_sdk import WAIT, Action, Observation, SessionInfo, run

KEYMAP = {
    "up": Action.FORWARD,
    "down": Action.BACKWARD,
    "left": Action.LEFT,
    "right": Action.RIGHT,
}
CONFIRM_S = 2.0  # check-in and quit need a second press within this many seconds
LOCALIZE_TICKS = 4  # driving: localize every this many ticks (nav_agent decides every 4-5)
LOOSEN_TICKS = 30  # X on a recorded drive: spread the belief as far as this many ticks
FACE_DEG = 5.0  # at the goal: "facing it" within this many degrees of the front view
NOTE_S = 4.0  # one-off messages ("shortcut given up") stay up this long
SPOT_M = 0.10  # driving straight, photos REFERENCE_SPACING ticks apart are this far apart
ROUTE_TURN_DEG = 20.0  # route directions: turns smaller than this are part of a straight run
ROUTE_STEPS = 4  # route directions shown
BLOCKED_DIFF = 2.0  # a 1-tick drive that changed the mean pixel by less than this hit a wall
BLOCKED_TICKS = 3  # ...this many in a row: say so
DRIVES = Action.FORWARD | Action.BACKWARD

PANEL_W, PANEL_H = 1012, 270  # the viewer scales the panel to 1012 px wide anyway
FONT = cv2.FONT_HERSHEY_DUPLEX
TEXT_X = 205  # where the banner's words start (the arrow is left of it)

# instruction colours (BGR): one colour per kind of instruction, so it reads at a glance
COLOURS = {
    "turn": (0, 150, 255),  # orange
    "forward": (70, 200, 70),  # green
    "backward": (210, 170, 40),  # blue
    "search": (210, 90, 200),  # purple
    "goal": (40, 210, 255),  # yellow
    "lined_up": (90, 240, 90),  # bright green
    "lost": (60, 60, 230),  # red
    "blocked": (60, 60, 230),  # red
    "confirm": (60, 60, 230),  # red
    "autopilot": (200, 120, 60),  # blue
}
BG = (36, 29, 26)
TEXT = (235, 230, 230)
DIM = (150, 140, 140)


@dataclass
class Hint:
    """One instruction for the driver."""

    kind: str  # a key of COLOURS
    title: str  # the big words
    detail: list[str] = field(default_factory=list)  # one or two smaller lines
    turn: float = 0.0  # degrees (+ = left): the turn asked for, or the bend while driving
    target: np.ndarray | None = None  # the photo to match
    target_label: str = "MATCH THIS VIEW"


class GuidedAgent(NavAgent):
    def _scale_to_spacing(self, ticks_per_photo: int) -> None:
        super()._scale_to_spacing(ticks_per_photo)
        self.spot_m = SPOT_M * ticks_per_photo / REFERENCE_SPACING  # metres per straight spot

    def __init__(self, data_dir: Path, recognizer: str = "vlad") -> None:
        super().__init__(data_dir, recognizer)
        self._photos: dict[str, np.ndarray] = {}
        self._crossings: dict[tuple[int, int], float] = {}  # turn across a shortcut
        self._route: tuple[tuple, list[str], float] = ((), [], 0.0)  # (path key, steps, metres)
        self.front_view: np.ndarray | None = None
        self._reset_guide()

    def _reset_guide(self) -> None:
        self.autopilot = False
        self.confirm: str | None = None  # "space" / "escape" awaiting its second press
        self.confirm_at = 0.0
        self.frame_step: int | None = None  # the frame the hint was made for
        self.force = False  # localize on the next frame whatever happens
        self.hint = Hint("search", "STARTING", ["press an arrow key to drive, A for autopilot"])
        self.note, self.note_at = "", 0.0
        self.drove_from: np.ndarray | None = None  # the frame before the last drive
        self.blocked = 0  # drives in a row that did not change the picture
        self.dirty = True
        self._panel: np.ndarray | None = None

    def setup(self, info: SessionInfo) -> None:
        super().setup(info)
        self.front_view = info.targets[0]
        self._reset_guide()

    # -- the driver's keys

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        if self.viewer is None:  # headless (the testbed): the autopilot alone
            return super().act(obs)
        keys = self.viewer.keys()
        now = time.monotonic()
        for key, final in (("space", Action.CHECKIN), ("escape", Action.QUIT)):
            if key in keys.tapped:
                if self.confirm == key and now - self.confirm_at <= CONFIRM_S:
                    return final
                self.confirm, self.confirm_at, self.dirty = key, now, True
        if self.confirm and now - self.confirm_at > CONFIRM_S:
            self.confirm, self.dirty = None, True
        if "a" in keys.tapped:
            self.set_autopilot(not self.autopilot)
        if "x" in keys.tapped:
            self.reject_hint()
        drive = Action.IDLE
        for name, bit in KEYMAP.items():
            if name in keys:
                drive |= bit
        if drive != Action.IDLE and self.autopilot:
            self.set_autopilot(False)
        if self.autopilot:
            self.dirty = True
            return super().act(obs)
        self.guide(obs, idle=drive == Action.IDLE)
        if drive == Action.IDLE:
            return WAIT
        self.drove_from = obs.image if drive & DRIVES else None
        if not drive & DRIVES:
            self.blocked = 0
        return (drive, 1)

    def set_autopilot(self, on: bool) -> None:
        if on == self.autopilot:
            return
        self.autopilot = on
        if on:
            # The follower remembers its last frame and moves: they are the driver's now.
            fx = self.follower.fx
            self.follower.reset()
            self.follower.fx = fx
            self.best_spots, self.stalled = None, 0
            self.show_note("autopilot on: any arrow key takes over")
        else:
            if self.mode in ("last_metre", "finish"):
                self.mode = "navigate"  # the driver moved it: the last metre starts over
            self.frame_step = None
            self.show_note("you are driving")
        self.dirty = True

    def reject_hint(self) -> None:
        """X: the driver says the instruction is wrong."""
        leg = self.leg
        if leg is not None and leg.shortcut is not None:
            self.give_up(*leg.shortcut)
            self.show_note("shortcut given up: planning another way")
        else:
            self.localizer.predict(LOOSEN_TICKS)
            self.show_note("re-checking where we are: drive a little, then stop")
        self.leg, self.force, self.frame_step = None, True, None

    def show_note(self, text: str) -> None:
        self.note, self.note_at, self.dirty = text, time.monotonic(), True

    # -- where to go

    def guide(self, obs: Observation, idle: bool) -> None:
        """On a new frame: localize (every LOCALIZE_TICKS of driving, or as soon as the
        driver stops), plan, and make the hint."""
        settle = idle and obs.step != self.last_step  # the driver stopped: look properly
        if obs.step == self.frame_step and not (self.force or settle):
            return
        if self.drove_from is not None and obs.step != self.frame_step:
            change = np.mean(np.abs(obs.image.astype(np.int16) - self.drove_from))
            self.blocked = self.blocked + 1 if change < BLOCKED_DIFF else 0
            self.drove_from = None
        self.frame_step = obs.step
        due = self.last_step is None or obs.step - self.last_step >= LOCALIZE_TICKS
        if self.force or due or settle:
            self.force = False
            self.localize(obs)
        self.hint = self.make_hint(obs.image)
        self.dirty = True

    def localize(self, obs: Observation) -> None:
        if self.last_step is not None and obs.step > self.last_step:
            self.localizer.predict(obs.step - self.last_step)
        self.localizer.update(self.recognizer.describe(obs.image))
        self.last_step = obs.step
        self.take_estimate(obs)
        self.path = plan_path(self.map.graph, self.node, self.goal_nodes)
        if not self.path:
            self.leg = None
            return
        leg, self.spots_left = self.plan_leg()
        if not self.keep_leg():
            self.leg, self.leg_age = leg, 0

    def confirm_hint(self) -> Hint | None:
        if self.confirm == "space":
            return Hint(
                "confirm", "PRESS SPACE AGAIN", ["to CHECK IN here: it scores and", "ends the run"]
            )
        if self.confirm == "escape":
            return Hint("confirm", "PRESS ESC AGAIN", ["to QUIT without a score"])
        return None

    def make_hint(self, image: np.ndarray) -> Hint:
        if self.blocked >= BLOCKED_TICKS:
            return Hint(
                "blocked",
                "BLOCKED BY A WALL",
                ["turn ~45 deg and drive a little; press X", "if the arrows send you back here"],
            )
        if not self.path or self.leg is None:
            return Hint(
                "lost",
                "NO ROUTE FROM HERE",
                ["drive to a distinctive spot and stop,", "or press X to re-check where we are"],
            )
        if self.spots_left <= self.handover_spots:
            return self.goal_hint(image)
        leg = self.leg
        target = self.photo(leg.align)
        unsure = (
            [] if self.confidence >= MIN_CONFIDENCE else ["(unsure where we are: check the photo)"]
        )
        measured = self.follower.heading_error(image, leg)
        if measured is None:
            # Nothing of the target's spot in view: turn the way the explorer turned there
            # (mirrored when backing up), like the autopilot's search.
            left = "RIGHT" not in leg.align.actions
            left = left != leg.reverse
            way = "LEFT" if left else "RIGHT"
            return Hint(
                "search",
                f"LOOK AROUND: TURN {way}",
                ["slowly, until your view matches the photo", *unsure],
                turn=1.0 if left else -1.0,
                target=target,
            )
        angle, explained = measured
        weak = [] if explained >= GOOD_EXPLAINED else ["(weak match: check the photo)"]
        way = "LEFT" if angle > 0 else "RIGHT"
        if abs(angle) > ALIGNED_DEG:
            taps = max(1, round(abs(angle) / TICK_DEG))
            return Hint(
                "turn",
                f"TURN {way} {abs(angle):.0f} deg",
                [f"about {taps} ticks of the {way.lower()} arrow", *(unsure or weak)],
                turn=angle,
                target=target,
            )
        bend = f", BEAR {way}" if abs(angle) > ARC_DEG else ""
        togo = f"{self.spots_left} spots to the goal"
        if leg.reverse:
            return Hint(
                "backward",
                f"BACK UP{bend}",
                ["hold DOWN: keep the camera facing this way", *(unsure or weak or [togo])],
                turn=angle,
                target=target,
            )
        return Hint(
            "forward",
            f"GO FORWARD{bend}",
            ["hold UP until the photo changes", *(unsure or weak or [togo])],
            turn=angle,
            target=target,
        )

    def goal_hint(self, image: np.ndarray) -> Hint:
        """At the goal spot: face the goal's front view. The turn reading is exact on the
        spot but drifts with distance from it (about 1 deg on the spot, 5-20 deg 8 cm off,
        depending on how close the walls are), so the photo shown is a ghost: the camera
        and the front view blended. When its wall edges line up, you are there."""
        measured = self.facing.turn_to_front(image)
        if measured is None or measured[1] < TURN_EXPLAINED:
            return Hint(
                "goal",
                "GOAL AREA: LOOK AROUND",
                ["turn slowly until a goal photo shows,", "or press A: the autopilot finishes"],
                turn=1.0,
                target=self.front_view,
                target_label="GOAL: FRONT VIEW",
            )
        ghost = cv2.addWeighted(image, 0.5, self.front_view, 0.5, 0)
        label = "GHOST: YOU + GOAL FRONT VIEW"
        turn = measured[0]
        if abs(turn) > FACE_DEG:
            way = "LEFT" if turn > 0 else "RIGHT"
            return Hint(
                "goal",
                f"GOAL: TURN {way} {abs(turn):.0f} deg",
                ["to face the goal's FRONT view,", "or press A: the autopilot finishes"],
                turn=turn,
                target=ghost,
                target_label=label,
            )
        return Hint(
            "lined_up",
            "FACING THE GOAL",
            [
                "line up the ghost's wall edges (1-tick",
                "nudges), then SPACE twice; or press A",
            ],
            target=ghost,
            target_label=label,
        )

    def autopilot_hint(self) -> Hint:
        status = self.lm.status if self.mode == "last_metre" else self.status
        if self.mode == "finish":
            status = self.facing.status
        target = (
            self.photo(self.leg.align) if self.leg is not None and self.mode == "navigate" else None
        )
        if self.mode != "navigate":
            target = self.front_view
        return Hint(
            "autopilot",
            "AUTOPILOT DRIVING",
            ["press any arrow key to take over", status[:44]],
            target=target,
            target_label="HEADING FOR" if self.mode == "navigate" else "GOAL: FRONT VIEW",
        )

    def photo(self, photo) -> np.ndarray:
        if photo.key not in self._photos:
            self._photos[photo.key] = read_image(photo)
        return self._photos[photo.key]

    # -- the window

    def hud(self) -> list[str]:
        mode = "AUTOPILOT" if self.autopilot else "you drive"
        return [
            f"{mode}   A: autopilot on/off   X: hint is wrong",
            "SPACE x2: check in   ESC x2: quit",
        ]

    def panel(self):
        if self.viewer is None:
            return super().panel()
        if self.dirty or self._panel is None:
            hint = self.confirm_hint() or (self.autopilot_hint() if self.autopilot else self.hint)
            self._panel = render_panel(hint, self.status_lines(), self.current_note())
            self.dirty = False
        return self._panel

    def current_note(self) -> str:
        if self.note and time.monotonic() - self.note_at > NOTE_S:
            self.note = ""
        return self.note

    def status_lines(self) -> list[tuple[str, tuple[int, int, int]]]:
        if self.confidence >= MIN_CONFIDENCE:
            where = ("LOCATION: SURE", COLOURS["forward"])
        elif self.confidence >= 0.2:
            where = ("LOCATION: UNSURE", COLOURS["turn"])
        else:
            where = ("LOCATION: LOST", COLOURS["lost"])
        steps, metres = self.route_steps()
        togo = f"~{metres:.0f} m to go ({self.spots_left})" if self.path else "no route"
        lines = [("AUTOPILOT" if self.autopilot else "YOU DRIVE", TEXT), (togo, TEXT), where]
        lines.append(("ROUTE AHEAD:", DIM))
        lines += [(f"{i + 1}. {step}", TEXT) for i, step in enumerate(steps)]
        return lines

    def route_steps(self) -> tuple[list[str], float]:
        """The planned path as driving directions -- straight runs ("fwd 1.2 m", "back
        0.4 m") and turns ("left 90") -- for the next ROUTE_STEPS, and the metres of
        driving left in all. Turns come from the spots' heading tables (and, across a
        shortcut, from the two photos); a straight run counts SPOT_M per spot."""
        path = self.path
        key = (path[0], path[-1], len(path)) if path else ()
        if key == self._route[0]:
            return self._route[1], self._route[2]
        spot, graph, steps = self.spots.spot, self.map.graph, []
        run, way, metres, enter = 0, 0, 0.0, path[0] if path else None

        def flush() -> None:
            if run and len(steps) < ROUTE_STEPS:
                steps.append(f"{'back' if way < 0 else 'fwd'} {run * self.spot_m:.1f} m")

        for a, b in zip(path, path[1:], strict=False):
            if spot[a] == spot[b]:
                continue
            turn = self.spots.turn_between(enter, a) if enter != a else 0.0
            if graph[a][b]["kind"] == "shortcut":
                turn = (turn + self.crossing(a, b) + 180.0) % 360.0 - 180.0
                if abs(turn) >= ROUTE_TURN_DEG:
                    flush()
                    run = 0
                    if len(steps) < ROUTE_STEPS:
                        steps.append(f"{'left' if turn > 0 else 'right'} {abs(turn):.0f}")
                enter = b
                continue
            if abs(turn) >= ROUTE_TURN_DEG:
                flush()
                run = 0
                if len(steps) < ROUTE_STEPS:
                    steps.append(f"{'left' if turn > 0 else 'right'} {abs(turn):.0f}")
            d = 1 if b > a else -1
            if run and d != way:
                flush()
                run = 0
            way, run, metres, enter = d, run + 1, metres + self.spot_m, b
        flush()
        self._route = (key, steps, metres)
        return steps, metres

    def crossing(self, a: int, b: int) -> float:
        """Degrees (+ = left) from photo a's heading to photo b's, across a shortcut."""
        if (a, b) not in self._crossings:
            fa = self.matcher.photo_features(self.map.photos[a])
            fb = self.matcher.photo_features(self.map.photos[b])
            pose = relative_pose(*self.matcher.match(fa, fb))
            self._crossings[(a, b)] = 0.0 if pose is None else pose[0]
        return self._crossings[(a, b)]


def render_panel(hint: Hint, status: list, note: str) -> np.ndarray:
    """The instruction panel: a coloured banner with an arrow and big words, the photo to
    match, and a status column."""
    canvas = np.full((PANEL_H, PANEL_W, 3), BG, np.uint8)
    colour = COLOURS[hint.kind]
    ink = (20, 20, 20) if sum(colour) > 330 else (255, 255, 255)

    # banner
    cv2.rectangle(canvas, (0, 0), (530, PANEL_H), colour, -1)
    draw_arrow(canvas, hint, (20, 35, 190, 205), ink)
    # The title on one line, or two when it would be smaller than 1.0 on one.
    width = 515 - TEXT_X
    words = hint.title.replace(", ", ",\n").replace(": ", ":\n").split("\n")
    if len(words) > 1 and fitted(hint.title, width, 1.25, 3) < 1.0:
        lines = [w.strip() for w in words]
        scale = min(fitted(line, width, 1.25, 3) for line in lines)
        for i, line in enumerate(lines[:2]):
            cv2.putText(canvas, line, (TEXT_X, 70 + 44 * i), FONT, scale, ink, 3, cv2.LINE_AA)
        y = 165
    else:
        scale = fitted(hint.title, width, 1.25, 3)
        cv2.putText(canvas, hint.title, (TEXT_X, 95), FONT, scale, ink, 3, cv2.LINE_AA)
        y = 145
    for i, line in enumerate(hint.detail[:3]):
        size = fitted(line, width, 0.6, 1)
        cv2.putText(canvas, line, (TEXT_X, y + 32 * i), FONT, size, ink, 1, cv2.LINE_AA)
    if note:
        cv2.rectangle(canvas, (0, 0), (530, 30), (20, 20, 20), -1)
        cv2.putText(canvas, note, (10, 21), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    # the photo to match
    x0 = 545
    if hint.target is not None:
        cv2.putText(canvas, hint.target_label, (x0, 26), FONT, 0.65, TEXT, 1, cv2.LINE_AA)
        photo = cv2.resize(hint.target, (288, 216), interpolation=cv2.INTER_AREA)
        canvas[40:256, x0 : x0 + 288] = photo
        cv2.rectangle(canvas, (x0 - 3, 37), (x0 + 291, 259), colour, 3)

    # status
    x1 = 850
    for i, (text, tone) in enumerate(status):
        size = fitted(text, PANEL_W - x1 - 8, 0.6 if i < 3 else 0.55, 1)
        cv2.putText(canvas, text, (x1, 28 + 30 * i), FONT, size, tone, 1, cv2.LINE_AA)
    return canvas


def fitted(text: str, width: int, scale: float, thickness: int) -> float:
    """The largest font scale up to ``scale`` at which ``text`` fits in ``width`` pixels."""
    (w, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    return scale if w <= width else scale * width / w


def draw_arrow(canvas: np.ndarray, hint: Hint, box: tuple[int, int, int, int], ink) -> None:
    """A big arrow for the instruction: straight up / down for driving (tilted to bear),
    curved for a turn, a circle for looking around, a check mark when lined up."""
    x0, y0, x1, y1 = box
    cx, cy, r = (x0 + x1) // 2, (y0 + y1) // 2, (x1 - x0) // 2
    if hint.kind in ("forward", "backward"):
        tilt = np.radians(np.clip(hint.turn, -20.0, 20.0) * 1.5)  # + = left
        dx, dy = -np.sin(tilt) * r, -np.cos(tilt) * r
        if hint.kind == "backward":
            dx, dy = -dx, -dy
        tail = (int(cx - dx * 0.8), int(cy - dy * 0.8))
        tip = (int(cx + dx * 0.8), int(cy + dy * 0.8))
        cv2.arrowedLine(canvas, tail, tip, ink, 22, cv2.LINE_AA, tipLength=0.45)
    elif hint.kind in ("turn", "search", "goal"):
        left = hint.turn > 0
        sweep = 300 if hint.kind == "search" else 200
        # an arc over the top, ending with a head on the side to turn to
        start, end = (330 - sweep, 330) if not left else (210, 210 + sweep)
        cv2.ellipse(canvas, (cx, cy), (r - 15, r - 15), 0, start, end, ink, 18, cv2.LINE_AA)
        a = np.radians(end if not left else start)
        hx, hy = cx + (r - 15) * np.cos(a), cy + (r - 15) * np.sin(a)
        down = 1 if not left else 1
        head = np.array(
            [[hx - 30, hy - 5 * down], [hx + 30, hy - 5 * down], [hx, hy + 38 * down]], np.int32
        )
        cv2.fillPoly(canvas, [head], ink, cv2.LINE_AA)
    elif hint.kind == "lined_up":
        pts = np.array([[x0 + 15, cy], [cx - 10, y1 - 30], [x1 - 10, y0 + 25]], np.int32)
        cv2.polylines(canvas, [pts], False, ink, 24, cv2.LINE_AA)
    elif hint.kind == "autopilot":
        cv2.circle(canvas, (cx, cy), r - 20, ink, 14, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 18, ink, -1, cv2.LINE_AA)
        for angle in (90, 210, 330):
            a = np.radians(angle)
            cv2.line(
                canvas,
                (cx, cy),
                (int(cx + (r - 20) * np.cos(a)), int(cy + (r - 20) * np.sin(a))),
                ink,
                12,
                cv2.LINE_AA,
            )
    else:  # lost / confirm: an exclamation mark
        cv2.line(canvas, (cx, y0 + 15), (cx, y1 - 70), ink, 26, cv2.LINE_AA)
        cv2.circle(canvas, (cx, y1 - 30), 16, ink, -1, cv2.LINE_AA)


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", default=None, help="exploration data folder")
    parser.add_argument("--recognizer", choices=RECOGNIZERS, default="vlad", help="fingerprints")
    args = parser.parse_args()
    agent = GuidedAgent(cli.exploration_data(args, args.data), args.recognizer)
    run(agent, cli.challenge(args), **cli.run_options(args))
