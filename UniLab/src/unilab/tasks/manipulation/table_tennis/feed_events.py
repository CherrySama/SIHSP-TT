"""Incoming-feed geometry and contact history for offline physical labels."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field


def _vector(value: Sequence[float], name: str) -> tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError(f"{name} must have three components")
    result = tuple(float(component) for component in value)
    if not all(math.isfinite(component) for component in result):
        raise ValueError(f"{name} must be finite")
    return result[0], result[1], result[2]


@dataclass
class IncomingFeedTracker:
    """Observe a direct feed crossing the net and first landing on the receiver side.

    Inputs are real contacts on each physics substep in the table frame.
    Continuous contact counts once; failures remain latched. Geometry matches
    the Panthera scene. No policy, return outcome, or reward is represented.
    """

    table_half_length: float = 1.37
    table_half_width: float = 0.7625
    table_z: float = 0.76
    ball_radius: float = 0.02
    net_top_z: float = 0.9125
    net_half_width: float = 0.79
    net_half_thickness: float = 0.006
    receiver_bounced: bool = field(default=False, init=False)
    done: bool = field(default=False, init=False)
    failure_reason: str | None = field(default=None, init=False)
    incoming_crossing_time: float | None = field(default=None, init=False)
    receiver_bounce_time: float | None = field(default=None, init=False)
    receiver_bounce_position: tuple[float, float, float] | None = field(default=None, init=False)
    _previous_time: float | None = field(default=None, init=False, repr=False)
    _previous_position: tuple[float, float, float] | None = field(
        default=None, init=False, repr=False
    )
    _contacts: set[str] = field(default_factory=set, init=False, repr=False)

    def observe(
        self,
        timestamp: float,
        ball_position: Sequence[float],
        ball_velocity: Sequence[float],
        contacts: set[str],
    ) -> None:
        if self.done:
            return
        now = float(timestamp)
        if not math.isfinite(now) or now < 0.0:
            raise ValueError("timestamp must be finite and non-negative")
        if self._previous_time is not None and now <= self._previous_time:
            raise ValueError("timestamp must increase on every physical substep")
        position = _vector(ball_position, "ball_position")
        velocity = _vector(ball_velocity, "ball_velocity")
        if not isinstance(contacts, set) or not contacts <= {"table", "net", "floor"}:
            raise ValueError("contacts must be a set of table, net, or floor labels")
        started = contacts - self._contacts
        previous, previous_time = self._previous_position, self._previous_time
        self._previous_time = now
        self._previous_position = position
        self._contacts = contacts.copy()

        if "floor" in contacts:
            self._fail("missed_ball")
            return
        if "net" in contacts:
            self._fail("incoming_net_contact")
            return
        edge = -self.net_half_thickness - self.ball_radius
        if previous is not None and previous[0] > edge >= position[0]:
            fraction = (edge - previous[0]) / (position[0] - previous[0])
            crossing_y = previous[1] + fraction * (position[1] - previous[1])
            crossing_z = previous[2] + fraction * (position[2] - previous[2])
            if abs(crossing_y) > self.net_half_width - self.ball_radius:
                self._fail("around_net")
                return
            if crossing_z < self.net_top_z + self.ball_radius:
                self._fail("below_net")
                return
            assert previous_time is not None
            self.incoming_crossing_time = previous_time + fraction * (now - previous_time)

        if "table" in started:
            if not self._on_playing_surface(position):
                self._fail("out_of_bounds")
                return
            if position[0] > 0:
                self._fail("direct_feed_opponent_bounce")
                return
            if position[0] == 0:
                self._fail("invalid_serve_bounce")
                return
            if self.incoming_crossing_time is None:
                self._fail("receiver_bounce_before_net")
                return
            if self.receiver_bounced:
                self._fail("receiver_second_bounce")
                return
            self.receiver_bounced = True
            self.receiver_bounce_time = now
            self.receiver_bounce_position = position

        if (
            position[2] < self.table_z
            and velocity[2] <= 0
            and (
                abs(position[0]) > self.table_half_length + self.ball_radius
                or abs(position[1]) > self.table_half_width + self.ball_radius
            )
        ):
            self._fail("missed_ball")

    def _on_playing_surface(self, position: tuple[float, float, float]) -> bool:
        return (
            abs(position[0]) <= self.table_half_length
            and abs(position[1]) <= self.table_half_width
            and position[2] >= self.table_z + self.ball_radius - 0.006
        )

    def _fail(self, reason: str) -> None:
        self.done = True
        self.failure_reason = reason
