"""Driving behaviours. Each mode turns sensor readings into a Command.

Modes never touch hardware directly. The Brain layers safety rules on top
of whatever a mode returns (subsumption-style: higher layers override lower
ones) and then drives the motors.

Conventions: steering negative = left, positive = right (degrees, +-30).
Camera pan positive = right, tilt positive = up. Speeds are percent.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from .gps import Fix, Mission, bearing, haversine, wrap180
from .perception import Detection, Lane
from .settings import Settings
from .vision import Target


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def stopping_distance(cfg: Settings, speed: float) -> float:
    """Speed-dependent minimum gap in cm.

    Inspired by the longitudinal safe distance of Responsibility-Sensitive
    Safety (Shalev-Shwartz et al., 2017): the faster you go, the more room
    you need to stop. PiCar-X brakes within roughly 0.3 cm per % of speed.
    """
    return cfg.danger_distance + 0.3 * abs(speed)


@dataclass
class Sensors:
    now: float
    distance: float | None             # filtered ultrasonic cm, None = nothing in range
    grayscale: list[int]
    line: list[int]                    # [left, centre, right], 1 = on the line
    cliff: bool
    target: Target | None = None
    manual_speed: float = 0.0
    manual_steer: float = 0.0
    manual_pan: float = 0.0
    manual_tilt: float = 0.0
    objects: list[Detection] = field(default_factory=list)
    lane: Lane | None = None
    gps: Fix | None = None
    heading: float | None = None       # deg from north
    closing_speed: float = 0.0         # cm/s towards the obstacle (+ = approaching)


@dataclass
class Command:
    speed: float = 0.0
    steer: float = 0.0
    pan: float | None = None           # None = keep manual camera position
    tilt: float | None = None
    status: str = ""
    event: str | None = None           # one-off message for the log / narrator


@dataclass
class Mode:
    name: str = "base"
    label: str = "Base"
    description: str = ""
    icon: str = "circle"
    vision: str | None = None          # camera target detector this mode needs
    lane: bool = False                 # needs the camera lane detector
    autonomous: bool = True            # traffic rules apply
    cliff_guard: bool = True           # whether the cliff safety layer applies
    hidden: bool = False               # not shown as a selectable mode

    def enter(self, now: float) -> None:  # noqa: D401 - hook
        """Called when the mode becomes active."""

    def step(self, s: Sensors, cfg: Settings) -> Command:
        return Command(status="idle")


# --------------------------------------------------------------------------
@dataclass
class ManualMode(Mode):
    name: str = "manual"
    label: str = "Manual"
    description: str = "You drive. Collision, edge and connection guards stay on."
    icon: str = "joystick"
    autonomous: bool = False

    def step(self, s: Sensors, cfg: Settings) -> Command:
        return Command(s.manual_speed, s.manual_steer,
                       status="driving" if abs(s.manual_speed) > 0 else "ready")


# --------------------------------------------------------------------------
@dataclass
class ObstacleAvoidMode(Mode):
    name: str = "avoid"
    label: str = "Explore"
    description: str = "Roams freely, steering away from obstacles and edges."
    icon: str = "compass"
    state: str = "cruise"
    until: float = 0.0
    turn_dir: int = 1
    last_encounter: float = -99.0

    def enter(self, now: float) -> None:
        self.state, self.until, self.last_encounter = "cruise", 0.0, -99.0

    def _new_encounter(self, now: float) -> None:
        # keep turning the same way after repeated hits, or we oscillate in corners
        if now - self.last_encounter > 3.0:
            self.turn_dir = random.choice((-1, 1))
        self.last_encounter = now

    def step(self, s: Sensors, cfg: Settings) -> Command:
        return self.avoid(s, cfg, cfg.auto_speed) or Command(cfg.auto_speed, 0, status="cruising")

    def avoid(self, s: Sensors, cfg: Settings, spd: float) -> Command | None:
        """Obstacle-avoidance manoeuvre, or None when the way is clear."""
        d, now = s.distance, s.now
        too_close = d is not None and d < stopping_distance(cfg, spd)
        if self.state == "reverse" and now < self.until:
            return Command(-spd, -30 * self.turn_dir, status="backing up")
        # the turn drives forward, so abort it into the reverse manoeuvre below
        # if the obstacle closes in while turning
        if self.state == "turn" and now < self.until and not too_close:
            return Command(spd, 30 * self.turn_dir, status="turning away")
        if too_close:
            self._new_encounter(now)
            self.state, self.until = "reverse", now + 0.7
            return Command(-spd, -30 * self.turn_dir, status=f"too close ({d:.0f} cm)",
                           event=f"Obstacle {d:.0f} cm ahead - backing up")
        if d is not None and d < cfg.safe_distance:
            self._new_encounter(now)
            self.state, self.until = "turn", now + 0.35
            side = "right" if self.turn_dir > 0 else "left"
            return Command(spd, 30 * self.turn_dir, status=f"obstacle at {d:.0f} cm",
                           event=f"Obstacle at {d:.0f} cm - steering {side}")
        self.state = "cruise"
        return None


# --------------------------------------------------------------------------
@dataclass
class LineFollowMode(Mode):
    name: str = "line"
    label: str = "Line follow"
    description: str = "Tracks dark tape with the 3 floor sensors (calibrate first)."
    icon: str = "route"
    cliff_guard: bool = False          # dark tape can look like a cliff
    last_side: str = "centre"
    lost_since: float | None = None

    def enter(self, now: float) -> None:
        self.last_side, self.lost_since = "centre", None

    def step(self, s: Sensors, cfg: Settings) -> Command:
        left, centre, right = s.line
        spd, off = cfg.line_speed, cfg.line_steer
        if left or centre or right:
            self.lost_since = None
            if centre and not (left ^ right):
                self.last_side = "centre"
                return Command(spd, 0, status="on line")
            if left:
                self.last_side = "left"
                return Command(spd, -off if centre else -off * 1.5, status="line drifting left")
            self.last_side = "right"
            return Command(spd, off if centre else off * 1.5, status="line drifting right")

        # line lost: reverse, steering so the nose swings back over it
        if self.lost_since is None:
            self.lost_since = s.now
        if s.now - self.lost_since > 2.5:
            return Command(0, 0, status="line lost - place me on the line")
        steer = {"left": 30, "right": -30}.get(self.last_side, 0)
        return Command(-max(10, spd), steer, status="searching for the line")


# --------------------------------------------------------------------------
class PID:
    def __init__(self, kp: float, ki: float = 0.0, kd: float = 0.0, limit: float = 30.0) -> None:
        self.kp, self.ki, self.kd, self.limit = kp, ki, kd, limit
        self.reset()

    def reset(self) -> None:
        self.i, self.prev, self.t = 0.0, None, None

    def __call__(self, error: float, now: float) -> float:
        dt = 0.05 if self.t is None else max(1e-3, now - self.t)
        self.t = now
        self.i = clamp(self.i + error * dt, -self.limit / max(self.ki, 1e-6), self.limit / max(self.ki, 1e-6)) \
            if self.ki else 0.0
        d = 0.0 if self.prev is None else (error - self.prev) / dt
        self.prev = error
        return clamp(self.kp * error + self.ki * self.i + self.kd * d, -self.limit, self.limit)


@dataclass
class LaneKeepMode(Mode):
    name: str = "lane"
    label: str = "Lane keep"
    description: str = "Camera-based: follows a dark lane line with a PID controller."
    icon: str = "lanes"
    lane: bool = True
    cliff_guard: bool = False
    pid: PID = field(default_factory=lambda: PID(kp=28.0, ki=0.0, kd=4.0))
    lost_since: float | None = None

    def enter(self, now: float) -> None:
        self.pid.reset()
        self.lost_since = None

    def step(self, s: Sensors, cfg: Settings) -> Command:
        tilt = -30.0   # look down at the road
        lane = s.lane
        if lane is None or lane.confidence < 0.2:
            if self.lost_since is None:
                self.lost_since = s.now
            if s.now - self.lost_since > 1.5:
                return Command(0, 0, 0, tilt, "no lane in view")
            return Command(cfg.lane_speed * 0.5, 0, 0, tilt, "lane lost - slowing")
        self.lost_since = None
        # cross-track error from the offset, plus heading error from the line angle
        error = lane.offset + lane.angle / 45.0
        steer = self.pid(error, s.now)
        speed = cfg.lane_speed * (1.0 - min(0.5, abs(steer) / 60))   # slow down in curves
        return Command(speed, steer, 0, tilt, f"lane offset {lane.offset:+.2f}")


# --------------------------------------------------------------------------
@dataclass
class FollowMode(Mode):
    """Track a target with the camera and drive towards it."""
    name: str = "follow_face"
    label: str = "Follow face"
    description: str = "Finds a face, tracks it with the camera and follows."
    icon: str = "face"
    vision: str | None = "face"
    pan: float = 0.0
    tilt: float = 10.0
    lost_since: float | None = None
    scan_dir: int = 1

    def enter(self, now: float) -> None:
        self.pan, self.tilt, self.lost_since = 0.0, 10.0, now

    def step(self, s: Sensors, cfg: Settings) -> Command:
        t = s.target
        if t is not None:
            self.lost_since = None
            # a mirrored image (cam_hflip/cam_vflip) flips the error sign; without
            # this the pan/tilt correction becomes positive feedback
            x = -t.x if getattr(cfg, "cam_hflip", False) else t.x
            y = -t.y if getattr(cfg, "cam_vflip", False) else t.y
            if abs(x) > 0.08:   # small dead-band avoids jitter
                self.pan = clamp(self.pan + x * 8, -70, 70)
            if abs(y) > 0.08:
                self.tilt = clamp(self.tilt - y * 6, -25, 45)
            steer = clamp(self.pan * 0.8, -30, 30)
            blocked = s.distance is not None and s.distance < stopping_distance(cfg, cfg.auto_speed)
            if t.size < cfg.follow_size and not blocked:
                return Command(cfg.auto_speed, steer, self.pan, self.tilt, f"following {t.kind}")
            if t.size > cfg.follow_size * 1.5 and not s.cliff:
                return Command(-cfg.auto_speed * 0.7, -steer, self.pan, self.tilt, "too close - backing off")
            return Command(0, steer, self.pan, self.tilt, "holding distance" if not blocked else "blocked")

        if self.lost_since is None:
            self.lost_since = s.now
        if s.now - self.lost_since < 1.5:
            return Command(0, 0, self.pan, self.tilt, "target lost")
        self.pan += 1.5 * self.scan_dir            # slow scan looking for the target
        if abs(self.pan) >= 60:
            self.pan = 60 * self.scan_dir
            self.scan_dir *= -1
        self.tilt += (10 - self.tilt) * 0.1
        return Command(0, 0, self.pan, self.tilt, "searching")


@dataclass
class ColorFollowMode(FollowMode):
    name: str = "follow_color"
    label: str = "Follow colour"
    description: str = "Chases an object of the chosen colour."
    icon: str = "target"
    vision: str | None = "color"


# --------------------------------------------------------------------------
@dataclass
class NavigateMode(Mode):
    """GPS waypoint navigation with reactive obstacle avoidance.

    Heading control: steer = k * (bearing_to_waypoint - heading). Heading
    comes from the phone compass (if mounted) or GPS course over ground. An
    avoidance behaviour subsumes navigation while something is in the way.
    """
    name: str = "navigate"
    label: str = "Navigate"
    description: str = "Drives to GPS waypoints and saved places (outdoors, open space)."
    icon: str = "nav"
    mission: Mission | None = None
    avoider: ObstacleAvoidMode = field(default_factory=ObstacleAvoidMode)
    wp_status: dict = field(default_factory=dict)

    def enter(self, now: float) -> None:
        self.avoider.enter(now)
        if self.mission:
            self.mission.active = True

    def step(self, s: Sensors, cfg: Settings) -> Command:
        m = self.mission
        wp = m.current() if m else None
        if wp is None:
            self.wp_status = {}
            return Command(0, 0, status="no destination - add waypoints on the map")
        fix = s.gps
        if fix is None:
            return Command(0, 0, status="waiting for a GPS fix")
        if fix.accuracy is not None and fix.accuracy > 25:
            return Command(0, 0, status=f"GPS too inaccurate (+-{fix.accuracy:.0f} m)")

        dist = haversine(fix.lat, fix.lon, wp["lat"], wp["lon"])
        brg = bearing(fix.lat, fix.lon, wp["lat"], wp["lon"])
        self.wp_status = {"name": wp["name"], "distance": round(dist, 1), "bearing": round(brg),
                          "index": m.index, "count": len(m.waypoints)}
        if dist <= cfg.arrive_radius:
            nxt = m.advance()
            if nxt is None:
                return Command(0, 0, status="destination reached", event=f"Arrived at {wp['name']}")
            return Command(0, 0, status=f"heading to {nxt['name']}",
                           event=f"Reached {wp['name']} - continuing to {nxt['name']}")

        spd = cfg.nav_speed
        avoid = self.avoider.avoid(s, cfg, spd)
        if avoid is not None:
            return avoid
        if s.heading is None:
            return Command(spd, 0, status="driving straight to learn my heading")
        err = wrap180(brg - s.heading)
        steer = clamp(err * 0.8, -30, 30)
        speed = spd * (0.6 if abs(err) > 45 else 1.0)
        return Command(speed, steer, status=f"{wp['name']}: {dist:.0f} m, turn {err:+.0f} deg")


# --------------------------------------------------------------------------
@dataclass
class AgentMode(Mode):
    """Timed manoeuvres requested by the AI agent (safety layers still apply)."""
    name: str = "agent"
    label: str = "AI agent"
    hidden: bool = True
    autonomous: bool = False            # agent is supervised like a driver; guards still apply
    speed: float = 0.0
    steer: float = 0.0
    until: float = 0.0

    def enter(self, now: float) -> None:
        self.until = 0.0

    def maneuver(self, speed: float, steer: float, seconds: float) -> None:
        self.speed, self.steer = speed, steer
        self.until = time.monotonic() + seconds

    @property
    def busy(self) -> bool:
        return time.monotonic() < self.until

    def step(self, s: Sensors, cfg: Settings) -> Command:
        if s.now < self.until:
            return Command(self.speed, self.steer, status="executing AI manoeuvre")
        return Command(0, self.steer, status="AI agent in control - standing by")


# --------------------------------------------------------------------------
@dataclass
class VLAMode(Mode):
    """Executes action chunks from the VLA pilot (vla.py) at the loop rate.

    The pilot thread loads a chunk of timed (speed, steer, seconds) steps; this mode plays
    it back against the clock. A new chunk replaces whatever is left of the previous one
    (receding horizon). When the chunk runs out the car stops: no extrapolation.
    """
    name: str = "vla"
    label: str = "VLA pilot"
    description: str = "Drives to a goal you describe, using a vision-language-action model."
    icon: str = "ai"
    hidden: bool = True                # started with an instruction, not from the mode grid
    schedule: list = field(default_factory=list)   # [(t_end, speed, steer)]
    pan: float = 0.0
    tilt: float = -10.0
    note: str = ""

    def enter(self, now: float) -> None:
        self.schedule, self.pan, self.tilt, self.note = [], 0.0, -10.0, "looking"

    def load(self, chunk, now: float) -> None:
        t, sched = now, []
        for speed, steer, secs in chunk.actions:
            t += secs
            sched.append((t, speed, steer))
        self.pan, self.tilt, self.note = chunk.pan, chunk.tilt, chunk.thought
        self.schedule = sched              # one assignment: the brain thread never sees half a chunk

    def hold(self, note: str) -> None:
        """The model failed: stop now instead of playing out the rest of a stale plan."""
        self.note = note
        self.schedule = []

    def current(self, now: float) -> tuple[float, float] | None:
        for t_end, speed, steer in self.schedule:
            if now < t_end:
                return speed, steer
        return None

    def remaining(self, now: float) -> float:
        sched = self.schedule
        return max(0.0, sched[-1][0] - now) if sched else 0.0

    def step(self, s: Sensors, cfg: Settings) -> Command:
        act = self.current(s.now)
        note = self.note or "thinking"
        if act is None:
            return Command(0, 0, self.pan, self.tilt, status=f"VLA: {note}")
        return Command(act[0], act[1], self.pan, self.tilt, status=f"VLA: {note}")


# --------------------------------------------------------------------------
@dataclass
class CalibrateMode(Mode):
    """Holds everything at 0 deg so servo trims can be judged by eye."""
    name: str = "calibrate"
    label: str = "Calibrate"
    hidden: bool = True
    autonomous: bool = False
    cliff_guard: bool = False
    motor_test_until: float = 0.0

    def enter(self, now: float) -> None:
        self.motor_test_until = 0.0

    def step(self, s: Sensors, cfg: Settings) -> Command:
        if s.now < self.motor_test_until:
            return Command(25, 0, 0, 0, "motor test: lift the car - both wheels should spin FORWARD")
        return Command(0, 0, 0, 0, "calibrating - servos held at 0 deg")


# --------------------------------------------------------------------------
@dataclass
class ChargeMode(Mode):
    """Parked while charging: motors off, servos relaxed to centre, vision paused."""
    name: str = "charge"
    label: str = "Charging"
    description: str = "Parked and charging. Motors and vision are off to save power."
    icon: str = "battery"
    hidden: bool = True
    autonomous: bool = False
    cliff_guard: bool = False

    def step(self, s: Sensors, cfg: Settings) -> Command:
        return Command(0, 0, 0, -10, status="charging")


def build_modes(mission: Mission | None = None) -> dict[str, Mode]:
    modes: list[Mode] = [ManualMode(), ObstacleAvoidMode(), LineFollowMode(), LaneKeepMode(),
                         FollowMode(), ColorFollowMode(), NavigateMode(mission=mission),
                         AgentMode(), VLAMode(), CalibrateMode(), ChargeMode()]
    return {m.name: m for m in modes}
