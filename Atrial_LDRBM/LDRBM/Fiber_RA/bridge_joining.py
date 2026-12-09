"""
Fail-fast building blocks for joining interatrial bridges to the atria.

A pymesh boolean on a bad input can grow memory without bound, so every boolean runs in a child process with a
memory limit and a timeout. The surfaces around the join are checked so a wrong input or result stops the run with
an error naming the bridge instead of producing a broken model.
"""
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pyvista as pv
import vtk
from scipy.spatial import cKDTree

from Atrial_LDRBM.LDRBM.normal_orientation import normals_point_inward
from config_types import BridgeConfig

BOOLEAN_SCRIPT = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'pymesh_boolean.py')
BYTES_PER_GB = 1024 ** 3
NO_MEMORY_LIMIT = 0
MEMORY_LIMIT_PLATFORM = 'linux'  # RLIMIT_AS is enforced on Linux (and so in Docker); elsewhere only the timeout
STDERR_TAIL_LINES = 5
# The earth patch consists of epi cells, so its border points on an orifice rim coincide with rim points
SAME_POINT_TOLERANCE = 1e-6
BRIDGE_POSITION_FIELDS = {
    'middle_posterior_bridge': 'bridges.mpb_position',
    'upper_posterior_bridge': 'bridges.upb_position',
    'coronary_sinus_bridge': 'bridges.cs_tv_offset',
}

JOIN_LIKELY_CAUSE = "a degenerate earth patch, or one facing the wrong way"
TUBE_LIKELY_CAUSE = "a degenerate bridge tube or end sphere"


class BridgeJoiningError(RuntimeError):
    """A bridge could not be built or joined to the atria."""


@dataclass
class BridgeBoolean:
    """One pymesh boolean between two .obj files, written to output_path."""
    bridge_name: str
    first_path: str
    second_path: str
    operation: str
    engine: str
    output_path: str
    likely_cause: str


def run_limited_boolean(boolean: BridgeBoolean, limits: BridgeConfig) -> None:
    """Run the boolean in a child process within the configured limits; raise BridgeJoiningError if it fails."""
    command = [sys.executable, BOOLEAN_SCRIPT, boolean.first_path, boolean.second_path, boolean.operation,
               boolean.engine, boolean.output_path, str(_memory_limit_bytes(limits))]
    if os.path.exists(boolean.output_path):
        os.remove(boolean.output_path)
    try:
        child = subprocess.run(command, capture_output=True, text=True, timeout=limits.boolean_timeout_s)
    except subprocess.TimeoutExpired:
        raise BridgeJoiningError(_failure_message(
            boolean, f"timed out after {limits.boolean_timeout_s} s", 'bridges.boolean_timeout_s'))
    if child.returncode != 0 or not os.path.exists(boolean.output_path):
        raise BridgeJoiningError(_failure_message(
            boolean, f"crashed or exceeded the memory limit of {limits.boolean_memory_limit_gb} GB "
                     f"(exit code {child.returncode})",
            'bridges.boolean_memory_limit_gb') + _stderr_tail(child.stderr))


def check_epi_faces_inward(epi_surface: vtk.vtkPolyData, atrium: str) -> None:
    """The earth patch–bridge difference assumes inward epi normals; stop before any boolean otherwise."""
    if not normals_point_inward(epi_surface):
        raise BridgeJoiningError(f"{atrium} epi normals point outward; bridges can only be joined to atria whose "
                                 f"normals point inward")


def orifice_rims(epi_surface: pv.PolyData) -> pv.PolyData:
    """The open borders of the (bilayer) epi surfaces, i.e. the rims of the cut orifices."""
    return _border_edges(epi_surface.clean())


def check_earth_patch_clear_of_orifices(bridge_name: str, earth_patch: pv.PolyData, rims: pv.PolyData,
                                        orifice_centres: Dict[str, np.ndarray]) -> None:
    """
    A bridge ending on an orifice rim gets an earth patch cut open by the orifice, so the patch no longer caps the
    bridge end and the join comes out empty; stop with the orifice named instead.
    """
    border_points = _border_edges(earth_patch.clean()).points
    if rims.n_points == 0 or len(border_points) == 0:
        return
    gaps, _ = cKDTree(rims.points).query(border_points)
    points_on_rim = border_points[gaps < SAME_POINT_TOLERANCE]
    if len(points_on_rim) == 0:
        return

    orifice = _nearest_orifice(points_on_rim.mean(axis=0), orifice_centres)
    position_hint = (f" or move the bridge with {BRIDGE_POSITION_FIELDS[bridge_name]} in the AugmentA config"
                     if bridge_name in BRIDGE_POSITION_FIELDS else "")
    raise BridgeJoiningError(f"Bridge {bridge_name} ends on the rim of the {orifice} orifice, which cuts into its "
                             f"earth patch so the bridge cannot be joined. Check the {orifice} orifice "
                             f"coordinate{position_hint}.")


def _nearest_orifice(point: np.ndarray, orifice_centres: Dict[str, np.ndarray]) -> str:
    return min(orifice_centres, key=lambda name: np.linalg.norm(np.asarray(orifice_centres[name]) - point))


def check_joined_bridge(bridge_name: str, joined_bridge_path: str, earth_patch_path: str) -> None:
    """A joined bridge must be one piece without non-manifold edges and keep the open borders of its earth patch."""
    joined_bridge = pv.read(joined_bridge_path).clean()
    pieces = _count_pieces(joined_bridge)
    non_manifold_edges = _non_manifold_edge_count(joined_bridge)
    borders = _count_pieces(_border_edges(joined_bridge))
    earth_patch_borders = _count_pieces(_border_edges(pv.read(earth_patch_path).clean()))

    problems = []
    if pieces != 1:
        problems.append(f"{pieces} connected pieces instead of 1")
    if non_manifold_edges:
        problems.append(f"{non_manifold_edges} non-manifold edges")
    if borders != earth_patch_borders:
        problems.append(f"{borders} open borders instead of the {earth_patch_borders} of its earth patch")
    if problems:
        raise BridgeJoiningError(f"Joined bridge {bridge_name} ({joined_bridge_path}) is broken: "
                                 f"{'; '.join(problems)}. Likely cause: {JOIN_LIKELY_CAUSE} ({earth_patch_path})")


def _memory_limit_bytes(limits: BridgeConfig) -> int:
    if not sys.platform.startswith(MEMORY_LIMIT_PLATFORM):
        return NO_MEMORY_LIMIT
    return int(limits.boolean_memory_limit_gb * BYTES_PER_GB)


def _failure_message(boolean: BridgeBoolean, how_it_failed: str, limit_field: str) -> str:
    return (f"Bridge {boolean.bridge_name}: pymesh {boolean.operation} ({boolean.engine}) of {boolean.first_path} "
            f"and {boolean.second_path} {how_it_failed}. Likely cause: {boolean.likely_cause}. "
            f"If the inputs look fine, raise {limit_field} in the AugmentA config.")


def _stderr_tail(stderr: str) -> str:
    tail = stderr.strip().splitlines()[-STDERR_TAIL_LINES:]
    return f"\nChild process output:\n{os.linesep.join(tail)}" if tail else ""


def _border_edges(surface: pv.PolyData) -> pv.PolyData:
    return surface.extract_feature_edges(boundary_edges=True, non_manifold_edges=False, feature_edges=False,
                                         manifold_edges=False)


def _non_manifold_edge_count(surface: pv.PolyData) -> int:
    return surface.extract_feature_edges(boundary_edges=False, non_manifold_edges=True, feature_edges=False,
                                         manifold_edges=False).n_cells


def _count_pieces(mesh: pv.PolyData) -> int:
    if mesh.n_points == 0:
        return 0
    return len(np.unique(mesh.connectivity().point_data['RegionId']))
