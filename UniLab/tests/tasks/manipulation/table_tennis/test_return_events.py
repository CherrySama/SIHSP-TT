"""Physical event order and terminal outcomes, without a trained policy."""

import pytest

from unilab.tasks.manipulation.table_tennis.return_events import ReturnEpisodeTracker


def _bounced(tracker=None):
    tracker = tracker or ReturnEpisodeTracker()
    tracker.observe(0.0, (-0.3, 0, 0.9), (-3, 0, -1), set())
    tracker.observe(0.01, (-0.4, 0, 0.78), (-3, 0, 2), {"table"})
    tracker.observe(0.02, (-0.5, 0, 0.8), (-3, 0, 2), {"table"})
    tracker.observe(0.03, (-0.6, 0, 0.9), (-3, 0, 2), set())
    return tracker


def _hit(tracker=None):
    tracker = _bounced(tracker)
    tracker.observe(0.04, (-0.7, 0, 1.1), (4, 0, 0), {"paddle"})
    tracker.observe(0.05, (-0.69, 0, 1.1), (4, 0, 0), {"paddle"})
    return tracker


def _released(tracker=None):
    tracker = _hit(tracker)
    tracker.observe(0.06, (-0.6, 0, 1.1), (4, 0, 0), set())
    return tracker


def test_single_return_pulses_and_full_ball_passage_are_latched():
    tracker = _released()
    assert [event.kind for event in tracker.events] == [
        "own_bounce",
        "paddle_hit",
        "paddle_release",
    ]
    assert tracker.outgoing_state.timestamp == 0.06
    assert tracker.outgoing_state.velocity == (4, 0, 0)
    tracker.observe(0.10, (0.01, 0, 1.1), (4, 0, -1), set())
    assert tracker.net_crossing_time is None  # Centre passed, trailing sphere has not.
    pulses = tracker.observe(0.11, (0.04, 0, 1.1), (4, 0, -1), set())
    assert [event.kind for event in pulses] == ["net_crossing"]
    assert tracker.net_crossing_time == pytest.approx(0.10533333333333333)
    pulses = tracker.observe(0.20, (0.5, 0.2, 0.78), (4, 0, 2), {"table"})
    assert [event.kind for event in pulses] == ["success"]
    assert tracker.done and tracker.success
    assert tracker.observe(0.21, (0.51, 0.2, 0.78), (4, 0, 1), {"table"}) == ()
    assert tracker.observe(0.22, (0.6, 0.2, 0), (4, 0, 0), {"floor"}) == ()
    assert tracker.success and tracker.failure_reason is None


def test_actual_net_brush_then_lower_far_side_and_landing_is_success():
    tracker = _released()
    tracker.observe(0.08, (-0.01, 0, 0.925), (4, 0, -1), {"net"})
    tracker.observe(0.09, (0.01, 0, 0.925), (4, 0, -1), {"net"})
    assert tracker.net_contact_seen and not tracker.done
    assert tracker.net_centre_clearance == pytest.approx(-0.0075)
    tracker.observe(0.10, (0.04, 0, 0.915), (4, 0, -1), set())
    tracker.observe(0.20, (0.3, 0, 0.78), (4, 0, 2), {"table"})
    assert tracker.success
    assert sum(event.kind == "net_contact" for event in tracker.events) == 1


@pytest.mark.parametrize("y,z,reason", [(0.78, 1.1, "around_net"), (0, 0.8, "below_net")])
def test_invalid_net_route_cannot_become_success(y, z, reason):
    tracker = _released()
    tracker.observe(0.07, (-0.1, y, z), (4, 0, 0), set())
    tracker.observe(0.08, (0.1, y, z), (4, 0, 0), set())
    assert tracker.done and tracker.failure_reason == reason
    tracker.observe(0.09, (0.5, 0, 0.78), (4, 0, 1), {"table"})
    assert not tracker.success


def test_net_height_tolerance_is_explicit_and_not_far_side_clearance():
    tracker = _released(ReturnEpisodeTracker(net_height_tolerance=0.001))
    tracker.observe(0.07, (-0.01, 0, 0.912), (4, 0, 0), {"net"})
    tracker.observe(0.08, (0.04, 0, 0.912), (4, 0, 0), set())
    assert tracker.net_crossing_time is not None and not tracker.done
    strict = _released()
    strict.observe(0.07, (-0.01, 0, 0.912), (4, 0, 0), {"net"})
    strict.observe(0.08, (0.04, 0, 0.912), (4, 0, 0), set())
    assert strict.failure_reason == "below_net"


@pytest.mark.parametrize("label", ["handle", "robot", "net_post", "floor", "obstacle"])
def test_illegal_contacts_are_individually_identified(label):
    tracker = _released()
    tracker.observe(0.07, (-0.4, 0, 1), (3, 0, 0), {label})
    assert tracker.failure_reason == f"{label}_contact"
    assert not tracker.success


def test_first_bounce_and_first_hit_order_cannot_be_reversed():
    tracker = ReturnEpisodeTracker()
    tracker.observe(0, (-0.5, 0, 1), (-3, 0, 0), {"paddle"})
    assert tracker.failure_reason == "paddle_before_own_bounce"
    tracker = ReturnEpisodeTracker()
    tracker.observe(0, (-0.5, 0, 0.78), (-3, 0, 0), {"paddle", "table"})
    assert tracker.failure_reason == "ambiguous_simultaneous_table_paddle"
    assert tracker.hit_time is None


def test_opponent_table_before_own_bounce_is_not_a_return():
    tracker = ReturnEpisodeTracker()
    tracker.observe(0, (0.5, 0, 0.78), (3, 0, 0), {"table"})
    assert tracker.failure_reason == "opponent_bounce_before_own_bounce"


def test_continuous_contacts_count_once_and_new_contact_episode_is_second_hit():
    tracker = _hit()
    assert sum(event.kind == "paddle_hit" for event in tracker.events) == 1
    tracker.observe(0.06, (-0.6, 0, 1), (3, 0, 0), set())
    tracker.observe(0.07, (-0.5, 0, 1), (3, 0, 0), {"paddle"})
    assert tracker.failure_reason == "second_paddle_hit"
    assert sum(event.kind == "paddle_hit" for event in tracker.events) == 1


def test_debounce_gap_is_merged_until_confirmed_but_outgoing_sample_is_first_free():
    tracker = _hit(ReturnEpisodeTracker(paddle_release_debounce_s=0.005))
    tracker.observe(0.060, (-0.6, 0, 1), (3, 0, 0), set())
    assert tracker.outgoing_state is None
    tracker.observe(0.062, (-0.59, 0, 1), (3, 0, 0), {"paddle"})
    assert tracker.failure_reason is None
    tracker.observe(0.070, (-0.5, 0, 1), (4, 0, 0), set())
    tracker.observe(0.076, (-0.48, 0, 1), (4, 0, -0.1), set())
    assert tracker.outgoing_state.timestamp == 0.070
    assert tracker.outgoing_state.velocity == (4, 0, 0)
    assert tracker.events[-1].timestamp == 0.076
    tracker.observe(0.077, (-0.47, 0, 1), (4, 0, 0), {"paddle"})
    assert tracker.failure_reason == "second_paddle_hit"


def test_crossing_during_release_confirmation_preserves_substep_events():
    tracker = _hit(ReturnEpisodeTracker(paddle_release_debounce_s=0.005))
    tracker.observe(0.060, (-0.01, 0, 1), (4, 0, 0), set())
    tracker.observe(0.062, (0.04, 0, 1), (4, 0, 0), set())
    assert tracker.net_crossing_time is None
    pulses = tracker.observe(0.066, (0.05, 0, 1), (4, 0, 0), set())
    assert [event.kind for event in pulses] == ["paddle_release", "net_crossing"]
    assert tracker.net_crossing_time == pytest.approx(0.06144)
    tracker.observe(0.067, (0.4, 0, 0.78), (4, 0, 1), {"table"})
    assert tracker.success


def test_holding_ball_across_net_does_not_get_crossing_or_success():
    tracker = _hit()
    tracker.observe(0.06, (-0.01, 0, 1), (4, 0, 0), {"paddle"})
    tracker.observe(0.07, (0.04, 0, 1), (4, 0, 0), {"paddle"})
    assert tracker.failure_reason == "crossing_during_paddle_contact"


def test_recontact_during_pending_crossing_cannot_reuse_old_release_candidate():
    tracker = _hit(ReturnEpisodeTracker(paddle_release_debounce_s=0.005))
    tracker.observe(0.060, (-0.01, 0, 1), (4, 0, 0), set())
    tracker.observe(0.062, (0.04, 0, 1), (4, 0, 0), set())
    tracker.observe(0.063, (0.05, 0, 1), (4, 0, 0), {"paddle"})
    assert tracker.failure_reason == "unconfirmed_release_before_recross_contact"
    assert tracker.outgoing_state is None and tracker.net_crossing_time is None


@pytest.mark.parametrize("contact", ["table", "net"])
def test_first_separation_sample_already_in_other_contact_is_not_free_outgoing(contact):
    tracker = _hit()
    tracker.observe(0.06, (-0.6, 0, 1), (4, 0, 0), {contact})
    assert tracker.failure_reason == "ambiguous_release_with_external_contact"
    assert tracker.outgoing_state is None


def test_contact_after_free_sample_does_not_corrupt_cached_outgoing_during_debounce():
    tracker = _hit(ReturnEpisodeTracker(paddle_release_debounce_s=0.005))
    tracker.observe(0.060, (-0.03, 0, 0.925), (4, 0, -1), set())
    tracker.observe(0.062, (-0.01, 0, 0.925), (3, 0, 0.3), {"net"})
    tracker.observe(0.066, (0.04, 0, 0.925), (3, 0, -0.3), set())
    assert tracker.outgoing_state.timestamp == 0.060
    assert tracker.outgoing_state.velocity == (4, 0, -1)
    assert tracker.net_crossing_position == pytest.approx((0.026, 0, 0.925))
    assert not tracker.done


@pytest.mark.parametrize("after_hit", [False, True])
def test_own_second_bounce_fails_before_and_after_hit(after_hit):
    tracker = _released() if after_hit else _bounced()
    tracker.observe(0.1, (-0.8, 0, 0.78), (-3, 0, -1), {"table"})
    assert tracker.failure_reason == ("own_bounce_after_hit" if after_hit else "own_second_bounce")


@pytest.mark.parametrize("position", [(0.5, 0.8, 0.78), (1.5, 0, 0.78), (0.5, 0, 0.7)])
def test_side_and_underside_table_contacts_do_not_succeed(position):
    tracker = _released()
    tracker.observe(0.07, (0.1, 0, 1), (4, 0, 0), set())
    tracker.observe(0.08, position, (4, 0, -1), {"table"})
    assert tracker.failure_reason == "table_out_of_bounds"


def test_solved_table_patch_inside_is_valid_when_integrated_ball_centre_is_outside():
    # Actual 4 kHz MuJoCo edge-contact reproduction: solved patch belongs to
    # the previous pose, while qpos has already advanced beyond the tabletop.
    tracker = ReturnEpisodeTracker(table_half_length=0.1, table_half_width=0.1)
    tracker.observe(0, (-0.0999, 0, 0.779), (-5, 0, -1), set())
    centre = (-0.10114123, 0, 0.77875816)
    patch = (-0.0999, 0, 0.7595)
    pulses = tracker.observe(0.00025, centre, (-5, 0, -1), {"table"}, table_contact_position=patch)
    assert tracker.own_bounce_time == 0.00025 and not tracker.done
    assert pulses[0].position == centre
    assert pulses[0].contact_position == patch


def test_opponent_patch_not_post_integration_centre_determines_success():
    tracker = _released()
    tracker.observe(0.07, (0.1, 0, 1), (4, 0, 0), set())
    centre, patch = (1.371, 0, 0.78), (1.3699, 0, 0.7595)
    pulses = tracker.observe(0.08, centre, (4, 0, 1), {"table"}, table_contact_position=patch)
    assert tracker.success
    assert pulses[-1].kind == "success"
    assert pulses[-1].position == centre and pulses[-1].contact_position == patch


@pytest.mark.parametrize(
    "patch",
    [(1.371, 0, 0.76), (0.5, 0.763, 0.76), (0.5, 0, 0.735), (0.5, 0, 0.71)],
)
def test_outside_side_and_underside_patch_fail_even_with_legal_ball_centre(patch):
    tracker = _released()
    tracker.observe(0.07, (0.1, 0, 1), (4, 0, 0), set())
    pulses = tracker.observe(
        0.08, (0.5, 0, 0.78), (4, 0, 1), {"table"}, table_contact_position=patch
    )
    assert tracker.failure_reason == "table_out_of_bounds"
    assert pulses[-1].contact_position == patch


def test_patch_half_not_ball_centre_half_determines_table_event():
    tracker = ReturnEpisodeTracker()
    tracker.observe(
        0,
        (-0.001, 0, 0.78),
        (-1, 0, 0),
        {"table"},
        table_contact_position=(0.001, 0, 0.76),
    )
    assert tracker.failure_reason == "opponent_bounce_before_own_bounce"


def test_nonfinite_table_patch_does_not_consume_substep_or_change_state():
    tracker = _released()
    before = tuple(tracker.events)
    with pytest.raises(ValueError, match="table_contact_position must be finite"):
        tracker.observe(
            0.07,
            (0.1, 0, 1),
            (4, 0, 0),
            {"table"},
            table_contact_position=(0.1, float("nan"), 0.76),
        )
    assert tuple(tracker.events) == before
    assert tracker.observe(0.07, (0.1, 0, 1), (4, 0, 0), set())[-1].kind == "net_crossing"


def test_invalid_inputs_are_atomic_and_do_not_break_event_order():
    tracker = _released()
    before = tuple(tracker.events)
    with pytest.raises(ValueError, match="increase"):
        tracker.observe(0.06, (0.1, 0, 1), (4, 0, 0), set())
    with pytest.raises(ValueError, match="finite"):
        tracker.observe(0.07, (float("nan"), 0, 1), (4, 0, 0), set())
    with pytest.raises(ValueError, match="contacts"):
        tracker.observe(0.07, (0.1, 0, 1), (4, 0, 0), {"unknown"})
    assert tuple(tracker.events) == before
    tracker.observe(0.07, (0.1, 0, 1), (4, 0, 0), set())
    assert [event.timestamp for event in tracker.events] == sorted(
        event.timestamp for event in tracker.events
    )


@pytest.mark.parametrize(
    "kwargs",
    [{"paddle_release_debounce_s": -1}, {"net_height_tolerance": float("nan")}, {"ball_radius": 0}],
)
def test_invalid_geometry_and_debounce_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ReturnEpisodeTracker(**kwargs)
