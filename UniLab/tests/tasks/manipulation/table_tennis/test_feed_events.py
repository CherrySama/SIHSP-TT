"""Incoming-only contact history, independent of a policy or return rewards."""

import pytest

from unilab.tasks.manipulation.table_tennis.feed_events import IncomingFeedTracker


def test_complete_sphere_crossing_and_continuous_first_bounce():
    feed = IncomingFeedTracker()
    feed.observe(0.0, (0.1, 0.2, 1.0), (-1, 0, 0), set())
    feed.observe(0.2, (-0.1, 0.2, 1.0), (-1, 0, -1), set())
    assert feed.incoming_crossing_time == pytest.approx(0.126)
    feed.observe(0.3, (-0.4, 0.2, 0.78), (-1, 0, -2), {"table"})
    assert feed.receiver_bounce_time == 0.3
    assert feed.receiver_bounce_position == (-0.4, 0.2, 0.78)
    feed.observe(0.31, (-0.41, 0.2, 0.78), (-1, 0, 1), {"table"})
    assert feed.receiver_bounced and not feed.done
    assert feed.receiver_bounce_time == 0.3
    feed.observe(0.32, (-0.42, 0.2, 0.80), (-1, 0, 1), set())
    feed.observe(0.5, (-0.6, 0.2, 0.78), (-1, 0, -1), {"table"})
    assert feed.done and feed.failure_reason == "receiver_second_bounce"
    feed.observe(0.6, (-1.5, 0.2, 0.0), (-1, 0, -2), {"floor"})
    assert feed.failure_reason == "receiver_second_bounce"


@pytest.mark.parametrize(
    "position,contacts,reason",
    [
        ((0.4, 0, 0.78), {"table"}, "direct_feed_opponent_bounce"),
        ((-0.4, 0, 0.78), {"table"}, "receiver_bounce_before_net"),
        ((0, 0, 0.78), {"table"}, "invalid_serve_bounce"),
        ((-1.5, 0, 0.78), {"table"}, "out_of_bounds"),
        ((0, 0, 0.9), {"net"}, "incoming_net_contact"),
        ((-1.5, 0, 0.0), {"floor"}, "missed_ball"),
    ],
)
def test_invalid_incoming_contacts_are_latched(position, contacts, reason):
    feed = IncomingFeedTracker()
    feed.observe(0.0, position, (-2.9, 0, -1), contacts)
    assert feed.done and feed.failure_reason == reason
    assert not feed.receiver_bounced


@pytest.mark.parametrize("y,z,reason", [(0.8, 1.0, "around_net"), (0, 0.9, "below_net")])
def test_crossing_requires_full_ball_height_and_playing_width(y, z, reason):
    feed = IncomingFeedTracker()
    feed.observe(0.0, (0.1, y, z), (-1, 0, 0), set())
    feed.observe(0.2, (-0.1, y, z), (-1, 0, -1), set())
    assert feed.failure_reason == reason
    assert feed.incoming_crossing_time is None


def test_invalid_samples_do_not_advance_capture_history():
    feed = IncomingFeedTracker()
    feed.observe(0.0, (0.1, 0, 1.0), (-1, 0, 0), set())
    with pytest.raises(ValueError, match="increase"):
        feed.observe(0.0, (-0.1, 0, 1.0), (-1, 0, -1), set())
    with pytest.raises(ValueError, match="finite"):
        feed.observe(0.1, (-0.1, float("nan"), 1.0), (-1, 0, -1), set())
    with pytest.raises(ValueError, match="contacts"):
        feed.observe(0.1, (-0.1, 0, 1.0), (-1, 0, -1), {"paddle"})
    feed.observe(0.2, (-0.1, 0, 1.0), (-1, 0, -1), set())
    assert feed.incoming_crossing_time == pytest.approx(0.126)
