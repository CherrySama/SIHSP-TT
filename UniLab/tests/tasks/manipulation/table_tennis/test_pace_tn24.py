"""Partial TN coverage and research-asset isolation, without local weights."""

import xml.etree.ElementTree as ET

import numpy as np

from unilab.assets import ASSETS_ROOT_PATH
from unilab.tasks.manipulation.table_tennis.pace_actuators import PaceTN24Envelope


def test_partial_tn_does_not_extrapolate_or_assume_reverse_symmetry():
    envelope = PaceTN24Envelope([-21, -36, -36, -21, -10, -10], [21, 36, 36, 21, 10, 10])
    velocity = np.array([[4.0] * 6, [-4.0] * 6, [0.0] * 6, [100.0] * 6])
    lower, upper = envelope.bounds(velocity, np.full((4, 6), 100.0))
    np.testing.assert_allclose(upper[0], [15.85, 22.47, 22.47, 15.82, 9.05, 9.05], atol=0.1)
    np.testing.assert_array_equal(upper[1:], [envelope.upper] * 3)
    np.testing.assert_array_equal(lower, [envelope.lower] * 4)
    np.testing.assert_array_equal(envelope.last_covered, [[True] * 6, *[[False] * 6] * 3])
    envelope.bounds(velocity, np.full((4, 6), -100.0))
    assert not envelope.last_covered.any()  # Braking is not claimed covered.


def _structure(element):
    return element.tag, sorted(element.attrib.items()), [_structure(child) for child in element]


def test_tn_robot_variant_changes_only_explicit_actuator_routing_and_flags():
    root = ASSETS_ROOT_PATH / "robots/panthera"
    old = ET.parse(root / "panthera.xml").getroot()
    new = ET.parse(root / "panthera_tn24.xml").getroot()
    new.set("model", old.get("model"))
    for joint in new.findall(".//joint"):
        if joint.get("name") in [f"joint{i}" for i in range(1, 7)]:
            assert joint.attrib.pop("actuatorgravcomp") == "true"
    for actuator in new.findall("./actuator/position"):
        assert actuator.get("ctrllimited") == actuator.get("forcelimited") == "false"
        actuator.set("ctrllimited", "true")
        actuator.set("forcelimited", "true")
    assert _structure(old) == _structure(new)


def test_tn_scene_preserves_original_forehand_scene_physics_and_keyframes():
    root = ASSETS_ROOT_PATH / "robots/panthera"
    expected = ET.parse(root / "pace_scene.xml").getroot()
    forehand = ET.parse(root / "pace_forehand_scene.xml").getroot()
    expected.append(forehand.find("contact"))
    expected.find("keyframe").extend(forehand.find("keyframe"))
    actual = ET.parse(root / "pace_tn24_scene.xml").getroot()
    actual.set("model", expected.get("model"))
    assert actual.find("include").get("file") == "panthera_tn24.xml"
    actual.find("include").set("file", "panthera.xml")
    rail_beam = actual.find(".//geom[@name='rail_beam']")
    assert rail_beam is not None and rail_beam.get("pos") == "-1.53 0 0.639"
    rail_beam.set("pos", "-1.53 0 0.64")
    assert _structure(actual) == _structure(expected)
