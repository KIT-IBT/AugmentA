import numpy as np
import pytest
import pyvista as pv

from Atrial_LDRBM.Generate_Boundaries.ring_detector import RingDetector

TV_CENTER = (0.0, -20.0, 0.0)
POINTS_PER_ARC = 6
TV_SIDE_ARC_IDS = np.arange(100, 100 + POINTS_PER_ARC)
FAR_ARC_IDS = np.arange(200, 200 + POINTS_PER_ARC)


def _arc(y_position: float) -> np.ndarray:
    return np.column_stack([np.linspace(-5.0, 5.0, POINTS_PER_ARC), np.full(POINTS_PER_ARC, y_position),
                            np.zeros(POINTS_PER_ARC)])


def _top_cut_arcs(reverse_point_order: bool) -> pv.PolyData:
    """Two separate polylines with an 'Ids' point array; the point order stands in for the cell winding."""
    points = np.vstack([_arc(-10.0), _arc(10.0)])
    ids = np.concatenate([TV_SIDE_ARC_IDS, FAR_ARC_IDS])
    order = np.arange(len(points))[::-1] if reverse_point_order else np.arange(len(points))
    points, ids = points[order], ids[order]
    first_arc, second_arc = order[:POINTS_PER_ARC], order[POINTS_PER_ARC:]
    position = {original: new for new, original in enumerate(order)}
    lines = [np.r_[POINTS_PER_ARC, [position[i] for i in sorted(arc)]] for arc in (first_arc, second_arc)]
    arcs = pv.PolyData(points, lines=np.concatenate(lines))
    arcs.point_data['Ids'] = ids
    return arcs


@pytest.mark.parametrize('reverse_point_order', [False, True])
def test_top_arc_is_the_one_nearer_the_tv_regardless_of_point_order(reverse_point_order):
    arc_ids = RingDetector._tv_side_arc_ids(_top_cut_arcs(reverse_point_order), TV_CENTER)

    assert sorted(arc_ids) == sorted(TV_SIDE_ARC_IDS)
