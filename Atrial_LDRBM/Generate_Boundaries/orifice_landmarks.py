"""
Ring labelling from picked orifice centres.

When the orifice centres are known (orifice file or manual picking), they name the rings directly instead of the
size and clustering heuristics, which cannot tell apart orifices cut with the same radius (e.g. IVC and CS).
"""
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

Coordinate = Tuple[float, float, float]

RING_NAME_OF_ORIFICE = {
    "mitral valve": "MV",
    "left inferior pulmonary vein": "LIPV",
    "left superior pulmonary vein": "LSPV",
    "right inferior pulmonary vein": "RIPV",
    "right superior pulmonary vein": "RSPV",
    "tricuspid valve": "TV",
    "inferior vena cava": "IVC",
    "superior vena cava": "SVC",
    "coronary sinus": "CS",
}
LA_RING_NAMES = ("MV", "LIPV", "LSPV", "RIPV", "RSPV")
RA_RING_NAMES = ("TV", "IVC", "SVC", "CS")
VALVE_RING_NAMES = ("MV", "TV")
# The cut removes every cell touching the cutting sphere, so ring points lie up to about one edge of the cut mesh
# beyond the radius, and resampling shifts them further (up to 2.1 mm observed). A lopsided ring's centre can
# therefore lie past the radius; this margin tolerates that while other orifices stay well out of reach.
RING_DISTANCE_MARGIN = 3.0


@dataclass(frozen=True)
class OrificeLandmarks:
    """Picked orifice centres keyed by ring name, with the radii the orifices were cut with (mm)."""
    centres: Dict[str, Coordinate]
    vein_cutting_radius: float
    valve_cutting_radius: float

    @classmethod
    def from_orifice_names(cls, centres_by_orifice_name: Dict[str, Coordinate],
                           vein_cutting_radius: float, valve_cutting_radius: float) -> "OrificeLandmarks":
        unknown = sorted(set(centres_by_orifice_name) - set(RING_NAME_OF_ORIFICE))
        if unknown:
            raise ValueError(f"Unknown orifice names {unknown}; expected some of {list(RING_NAME_OF_ORIFICE)}")
        centres = {RING_NAME_OF_ORIFICE[name]: tuple(centre) for name, centre in centres_by_orifice_name.items()}
        return cls(centres, vein_cutting_radius, valve_cutting_radius)

    def restricted_to(self, ring_names: Sequence[str]) -> Optional["OrificeLandmarks"]:
        """
        Landmarks of the given rings (one atrium) only, or None if none of them was picked.
        Picking only some of them is an error, as the remaining rings could not be named reliably.
        """
        centres = {name: centre for name, centre in self.centres.items() if name in ring_names}
        if not centres:
            return None
        missing = [name for name in ring_names if name not in centres]
        if missing:
            raise ValueError(f"Orifice coordinates are incomplete; missing {missing}")
        return OrificeLandmarks(centres, self.vein_cutting_radius, self.valve_cutting_radius)

    def cutting_radius(self, ring_name: str) -> float:
        return self.valve_cutting_radius if ring_name in VALVE_RING_NAMES else self.vein_cutting_radius

    def max_ring_distance(self, ring_name: str) -> float:
        """A cut ring hugs the cutting sphere, so its centre cannot lie much farther from the picked centre."""
        return self.cutting_radius(ring_name) + RING_DISTANCE_MARGIN


def name_rings_by_landmarks(rings: list, landmarks: OrificeLandmarks, atrium: str) -> None:
    """
    Name each picked orifice's ring by a one-to-one nearest assignment of picked centres to ring centres.
    Rings without a picked orifice keep their name (unlabelled).

    :param rings: Ring objects with ``center`` and a writable ``name``
    """
    ring_names = list(landmarks.centres)
    if len(rings) < len(ring_names):
        raise ValueError(
            f"{atrium}: found {len(rings)} rings but {len(ring_names)} orifices were picked ({ring_names}); "
            "some cuts did not produce a separate ring."
        )

    picked_centres = np.array([landmarks.centres[name] for name in ring_names])
    ring_centres = np.array([ring.center for ring in rings])
    distances = np.linalg.norm(picked_centres[:, None, :] - ring_centres[None, :, :], axis=2)
    landmark_indices, ring_indices = linear_sum_assignment(distances)

    for landmark_index, ring_index in zip(landmark_indices, ring_indices):
        ring_name = ring_names[landmark_index]
        distance = distances[landmark_index, ring_index]
        if distance > landmarks.max_ring_distance(ring_name):
            raise ValueError(
                f"{atrium}: closest ring to the picked {ring_name} centre is {distance:.1f} mm away, more than its "
                f"cutting radius of {landmarks.cutting_radius(ring_name)} mm plus {RING_DISTANCE_MARGIN} mm; "
                "check the orifice coordinates."
            )
        rings[ring_index].name = ring_name
