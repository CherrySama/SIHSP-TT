"""Real single-ball return events; no reward or policy observations live here."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

Vector3 = tuple[float, float, float]


def _vector(value: Sequence[float], name: str) -> Vector3:
    if len(value) != 3:
        raise ValueError(f"{name} must have three components")
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{name} must be finite")
    return result[0], result[1], result[2]


@dataclass(frozen=True)
class ReturnEvent:
    """One event in table coordinates (metres, seconds and metres/second)."""

    kind: str
    timestamp: float
    position: Vector3
    velocity: Vector3
    reason: str | None = None
    contact_position: Vector3 | None = None


@dataclass
class ReturnEpisodeTracker:
    """Consume every physical substep, returning only newly emitted events.

    Contact labels are ball contacts: ``paddle`` is the playable racket surface;
    ``robot`` includes every other robot/racket part. ``table`` must identify the
    tabletop, not table legs. ``obstacle`` identifies static table/rail supports.
    Net contact itself never means failure. A new tracker starts a new ball;
    terminal outcomes remain latched.

    ``paddle_release_debounce_s`` is an explicit, uncalibrated separation rule.
    Zero closes the contact episode at its first contact-free sample. Positive
    values require an uninterrupted gap, retaining that first free-flight sample
    as ``outgoing_state``. Events carry detection times, so their order remains
    monotonic even when release confirmation is delayed.
    """

    table_half_length: float = 1.37
    table_half_width: float = 0.7625
    table_z: float = 0.76
    ball_radius: float = 0.02
    net_top_z: float = 0.9125
    net_half_width: float = 0.79
    net_half_thickness: float = 0.006
    surface_tolerance: float = 0.006
    net_height_tolerance: float = 0.0
    paddle_release_debounce_s: float = 0.0
    events: list[ReturnEvent] = field(default_factory=list, init=False)
    own_bounce_time: float | None = field(default=None, init=False)
    hit_time: float | None = field(default=None, init=False)
    outgoing_state: ReturnEvent | None = field(default=None, init=False)
    net_crossing_time: float | None = field(default=None, init=False)
    net_crossing_position: Vector3 | None = field(default=None, init=False)
    net_centre_clearance: float | None = field(default=None, init=False)
    net_contact_seen: bool = field(default=False, init=False)
    done: bool = field(default=False, init=False)
    success: bool = field(default=False, init=False)
    failure_reason: str | None = field(default=None, init=False)
    _previous_time: float | None = field(default=None, init=False, repr=False)
    _previous_position: Vector3 | None = field(default=None, init=False, repr=False)
    _contacts: set[str] = field(default_factory=set, init=False, repr=False)
    _release_candidate: ReturnEvent | None = field(default=None, init=False, repr=False)
    _crossed_centre: bool = field(default=False, init=False, repr=False)
    _pending_crossing: tuple[float, Vector3] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        for name in (
            "table_half_length",
            "table_half_width",
            "table_z",
            "ball_radius",
            "net_top_z",
            "net_half_width",
            "net_half_thickness",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("surface_tolerance", "net_height_tolerance", "paddle_release_debounce_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")

    def observe(
        self,
        timestamp: float,
        ball_position: Sequence[float],
        ball_velocity: Sequence[float],
        contacts: set[str],
        *,
        table_contact_position: Sequence[float] | None = None,
    ) -> tuple[ReturnEvent, ...]:
        """Validate a sample atomically and emit each newly detected event once.

        The net centre-plane test uses centre height (with an explicit solver
        tolerance), not full-ball clearance: a real net-top brush is permitted.
        Full passage is completed at ``net_half_thickness + ball_radius``.
        ``net_centre_clearance`` separately records ball-bottom clearance.

        Runtime callers supply the solved table contact patch. Its coordinates
        determine table bounds and half, independently of the integrated ball
        centre. Omitting the patch retains centre-based synthetic-test behavior.
        """
        now = float(timestamp)
        if not math.isfinite(now) or now < 0:
            raise ValueError("timestamp must be finite and non-negative")
        if self._previous_time is not None and now <= self._previous_time:
            raise ValueError("timestamp must increase on every physical substep")
        position = _vector(ball_position, "ball_position")
        velocity = _vector(ball_velocity, "ball_velocity")
        table_patch = (
            None
            if table_contact_position is None
            else _vector(table_contact_position, "table_contact_position")
        )
        labels = {"table", "net", "floor", "paddle", "handle", "robot", "net_post", "obstacle"}
        if not isinstance(contacts, set) or not contacts <= labels:
            raise ValueError("contacts must contain known ball-contact labels")
        if self.done:
            return ()
        count = len(self.events)
        previous, previous_time = self._previous_position, self._previous_time
        started = contacts - self._contacts
        self._previous_time, self._previous_position = now, position
        self._contacts = contacts.copy()

        if "net" in started:
            self.net_contact_seen = True
            self._emit("net_contact", now, position, velocity)
        illegal = contacts & {"handle", "robot", "net_post", "floor", "obstacle"}
        if illegal:
            # Deterministic precedence for an unordered simultaneous contact set.
            reason = next(
                label
                for label in ("floor", "net_post", "obstacle", "handle", "robot")
                if label in illegal
            )
            self._fail(f"{reason}_contact", now, position, velocity)
        elif {"table", "paddle"} <= started:
            self._fail("ambiguous_simultaneous_table_paddle", now, position, velocity)
        else:
            self._observe_paddle(now, position, velocity, contacts)
            if not self.done and previous is not None and previous_time is not None:
                self._observe_crossing(now, position, velocity, previous_time, previous)
            if not self.done and self.outgoing_state is not None and self._pending_crossing:
                self.net_crossing_time = self._pending_crossing[0]
                self.net_crossing_position = self._pending_crossing[1]
                self._emit("net_crossing", now, position, velocity)
                self._pending_crossing = None
            if not self.done and "table" in started:
                self._observe_table(now, position, velocity, table_patch)
        return tuple(self.events[count:])

    def _observe_paddle(
        self,
        now: float,
        position: Vector3,
        velocity: Vector3,
        contacts: set[str],
    ) -> None:
        if "paddle" in contacts:
            self._release_candidate = None
            if self.outgoing_state is None and self._pending_crossing is not None:
                self._fail("unconfirmed_release_before_recross_contact", now, position, velocity)
                return
            if self.hit_time is None:
                if self.own_bounce_time is None:
                    self._fail("paddle_before_own_bounce", now, position, velocity)
                else:
                    self.hit_time = now
                    self._emit("paddle_hit", now, position, velocity)
            elif self.outgoing_state is not None:
                self._fail("second_paddle_hit", now, position, velocity)
        elif self.hit_time is not None and self.outgoing_state is None:
            if self._release_candidate is None:
                if contacts:
                    self._fail("ambiguous_release_with_external_contact", now, position, velocity)
                    return
                self._release_candidate = ReturnEvent("outgoing_state", now, position, velocity)
            if now - self._release_candidate.timestamp >= self.paddle_release_debounce_s:
                self.outgoing_state = self._release_candidate
                self._emit("paddle_release", now, position, velocity)

    def _observe_crossing(
        self,
        now: float,
        position: Vector3,
        velocity: Vector3,
        previous_time: float,
        previous: Vector3,
    ) -> None:
        if self.hit_time is None or position[0] <= previous[0]:
            return
        if previous[0] <= 0 < position[0] and not self._crossed_centre:
            fraction = -previous[0] / (position[0] - previous[0])
            y = previous[1] + fraction * (position[1] - previous[1])
            z = previous[2] + fraction * (position[2] - previous[2])
            if abs(y) > self.net_half_width - self.ball_radius:
                self._fail("around_net", now, position, velocity)
                return
            if z < self.net_top_z - self.net_height_tolerance:
                self._fail("below_net", now, position, velocity)
                return
            self._crossed_centre = True
            self.net_centre_clearance = z - self.ball_radius - self.net_top_z
        edge = self.net_half_thickness + self.ball_radius
        if (
            self.net_crossing_time is None
            and self._pending_crossing is None
            and previous[0] < edge <= position[0]
        ):
            if not self._crossed_centre:
                self._fail("net_centre_not_observed", now, position, velocity)
                return
            if self.outgoing_state is None and self._release_candidate is None:
                self._fail("crossing_during_paddle_contact", now, position, velocity)
                return
            fraction = (edge - previous[0]) / (position[0] - previous[0])
            crossing_time = previous_time + fraction * (now - previous_time)
            crossing_position = (
                edge,
                previous[1] + fraction * (position[1] - previous[1]),
                previous[2] + fraction * (position[2] - previous[2]),
            )
            self._pending_crossing = crossing_time, crossing_position

    def _observe_table(
        self, now: float, position: Vector3, velocity: Vector3, contact_position: Vector3 | None
    ) -> None:
        table_position = position if contact_position is None else contact_position
        if contact_position is None:
            on_surface = self._on_surface(position)
        else:
            on_surface = (
                abs(contact_position[0]) <= self.table_half_length
                and abs(contact_position[1]) <= self.table_half_width
                and abs(contact_position[2] - self.table_z) <= self.surface_tolerance
            )
        if not on_surface:
            self._fail("table_out_of_bounds", now, position, velocity, contact_position)
        elif self.own_bounce_time is None:
            if table_position[0] >= 0:
                self._fail(
                    "opponent_bounce_before_own_bounce", now, position, velocity, contact_position
                )
            else:
                self.own_bounce_time = now
                self._emit("own_bounce", now, position, velocity, contact_position=contact_position)
        elif table_position[0] <= 0:
            reason = "own_bounce_after_hit" if self.hit_time is not None else "own_second_bounce"
            self._fail(reason, now, position, velocity, contact_position)
        elif self.outgoing_state is None or self.net_crossing_time is None:
            self._fail(
                "opponent_bounce_before_valid_return", now, position, velocity, contact_position
            )
        else:
            self.success = self.done = True
            self._emit("success", now, position, velocity, contact_position=contact_position)

    def _emit(
        self,
        kind: str,
        timestamp: float,
        position: Vector3,
        velocity: Vector3,
        reason: str | None = None,
        contact_position: Vector3 | None = None,
    ) -> None:
        self.events.append(
            ReturnEvent(kind, timestamp, position, velocity, reason, contact_position)
        )

    def _fail(
        self,
        reason: str,
        now: float,
        position: Vector3,
        velocity: Vector3,
        contact_position: Vector3 | None = None,
    ) -> None:
        self.done = True
        self.failure_reason = reason
        self._emit("failure", now, position, velocity, reason, contact_position)

    def _on_surface(self, position: Vector3) -> bool:
        return (
            abs(position[0]) <= self.table_half_length
            and abs(position[1]) <= self.table_half_width
            and position[2] >= self.table_z + self.ball_radius - self.surface_tolerance
        )
