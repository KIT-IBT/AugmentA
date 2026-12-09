from types import SimpleNamespace

import pytest

from Atrial_LDRBM.Generate_Boundaries.orifice_landmarks import OrificeLandmarks, name_rings_by_landmarks, \
    RA_RING_NAMES, RING_DISTANCE_MARGIN

VEIN_RADIUS = 7.5
VALVE_RADIUS = 17.5
RA_CENTRES_BY_ORIFICE_NAME = {
    "tricuspid valve": (0.0, 0.0, 0.0),
    "inferior vena cava": (40.0, 0.0, 0.0),
    "superior vena cava": (0.0, 40.0, 0.0),
    "coronary sinus": (20.0, -20.0, 0.0),
}
SMALL_OFFSET = 1.0


def _landmarks(centres_by_orifice_name=None) -> OrificeLandmarks:
    return OrificeLandmarks.from_orifice_names(centres_by_orifice_name or RA_CENTRES_BY_ORIFICE_NAME,
                                               VEIN_RADIUS, VALVE_RADIUS)


def _ring(center):
    return SimpleNamespace(center=center, name="")


def _rings_near(centres, offset=SMALL_OFFSET):
    return [_ring((x + offset, y, z)) for x, y, z in centres]


def test_maps_orifice_names_to_ring_names():
    assert set(_landmarks().centres) == set(RA_RING_NAMES)


def test_rejects_unknown_orifice_name():
    with pytest.raises(ValueError, match="Unknown orifice names"):
        _landmarks({"left atrial appendage": (0.0, 0.0, 0.0)})


def test_restricted_to_other_atrium_is_none():
    assert _landmarks().restricted_to(("MV", "LIPV", "LSPV", "RIPV", "RSPV")) is None


def test_restricted_to_rejects_incomplete_atrium():
    partial = {name: centre for name, centre in RA_CENTRES_BY_ORIFICE_NAME.items() if name != "coronary sinus"}

    with pytest.raises(ValueError, match="missing \\['CS'\\]"):
        _landmarks(partial).restricted_to(RA_RING_NAMES)


def test_names_equal_sized_rings_by_position():
    # IVC and CS are cut with the same radius, so only their positions can tell them apart
    rings = _rings_near(reversed(list(RA_CENTRES_BY_ORIFICE_NAME.values())))

    name_rings_by_landmarks(rings, _landmarks(), "RA")

    assert [ring.name for ring in rings] == ["CS", "SVC", "IVC", "TV"]


def test_leaves_extra_rings_unlabelled():
    rings = _rings_near(RA_CENTRES_BY_ORIFICE_NAME.values()) + [_ring((100.0, 100.0, 100.0))]

    name_rings_by_landmarks(rings, _landmarks(), "RA")

    assert rings[-1].name == ""


def test_rejects_fewer_rings_than_orifices():
    rings = _rings_near(list(RA_CENTRES_BY_ORIFICE_NAME.values())[:3])

    with pytest.raises(ValueError, match="found 3 rings but 4 orifices"):
        name_rings_by_landmarks(rings, _landmarks(), "RA")


def test_rejects_ring_beyond_cutting_radius_and_margin():
    rings = _rings_near(RA_CENTRES_BY_ORIFICE_NAME.values())
    rings[1] = _ring((40.0 + VEIN_RADIUS + RING_DISTANCE_MARGIN + SMALL_OFFSET, 0.0, 0.0))

    with pytest.raises(ValueError, match="IVC centre is .* more than its cutting radius of 7.5 mm plus"):
        name_rings_by_landmarks(rings, _landmarks(), "RA")


def test_accepts_lopsided_ring_just_beyond_cutting_radius():
    # The cut leaves ring points outside the cutting sphere, so an off-centre cut puts the ring centre past the radius
    rings = _rings_near(RA_CENTRES_BY_ORIFICE_NAME.values())
    rings[1] = _ring((40.0 + VEIN_RADIUS + SMALL_OFFSET, 0.0, 0.0))

    name_rings_by_landmarks(rings, _landmarks(), "RA")

    assert rings[1].name == "IVC"


def test_valve_allows_valve_cutting_radius():
    rings = _rings_near(RA_CENTRES_BY_ORIFICE_NAME.values())
    rings[0] = _ring((VEIN_RADIUS + SMALL_OFFSET, 0.0, 0.0))

    name_rings_by_landmarks(rings, _landmarks(), "RA")

    assert rings[0].name == "TV"
