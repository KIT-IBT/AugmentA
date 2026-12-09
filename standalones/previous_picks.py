"""
Reuse of point picks saved by an earlier run (orifice centres, appendage apexes) next to the input mesh.

A found pick file is either shown for confirmation (each old point is preselected; closing the window keeps it)
or, without a display, used silently.
"""
import os
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from vtk_openCARP_methods_ibt.AugmentA_methods.point_selection import pick_point_with_preselection

try:
    from augmentaupgrade.logging_setup import logger
except ImportError:
    from logging_setup import logger

Coordinate = Tuple[float, float, float]

PREVIOUS_PICK_HINT = "white sphere = previous pick, close the window to keep it"


def find_previous_pick_file(candidate_paths: Iterable[str]) -> Optional[str]:
    """Return the first existing file of the candidates, in the given order of preference."""
    return next((path for path in candidate_paths if os.path.isfile(path)), None)


def should_confirm_previous_picks(pick_file: str, input_mesh: str, no_plot: bool) -> bool:
    """
    Decide how a found pick file is used: shown for confirmation, or silently without a display.

    A pick file older than the input mesh may not fit the surface: it is only shown with a warning, and without
    a display nobody can check it, so the run stops.

    :return: True if the old points are to be confirmed in the picking windows, False to use them silently
    :raises RuntimeError: If the pick file is older than the input mesh and no display is available
    """
    is_stale = _is_older_than(pick_file, input_mesh)
    if no_plot:
        if is_stale:
            raise RuntimeError(f"Previous picks in {pick_file} are older than the input mesh {input_mesh}; "
                               f"pass the pick file explicitly or pick again with a display.")
        logger.info(f"Using previous picks without display from: {pick_file}")
        return False
    if is_stale:
        logger.warning(f"Previous picks in {pick_file} are older than the input mesh {input_mesh}; check them.")
    logger.info(f"Showing previous picks from {pick_file} for confirmation")
    return True


def pick_point_keeping_previous(mesh, object_name: str, previous_point: Optional[Sequence[float]]) -> Coordinate:
    """
    Let the user pick a point; a previous pick is preselected and kept if the window is closed without picking.

    :raises RuntimeError: If no point was picked and there is no previous pick
    """
    if previous_point is not None:
        object_name = f"{object_name} ({PREVIOUS_PICK_HINT})"
        previous_point = np.asarray(previous_point, dtype=float)
    try:
        picked_point = pick_point_with_preselection(mesh, object_name, previous_point)
    except ValueError as error:
        raise RuntimeError(f"Picking cancelled or failed for {object_name}") from error
    return tuple(float(value) for value in picked_point)


def _is_older_than(path: str, reference_path: str) -> bool:
    return os.stat(path).st_mtime_ns < os.stat(reference_path).st_mtime_ns
