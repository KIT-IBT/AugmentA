"""
Inward normal orientation of atrial surfaces.

AugmentA assumes surface normals point into each atrium (endo offset, bridge boolean), while clinical inputs may
come with either orientation per atrium. Orientation is decided per connected part by its signed volume, which is
deterministic and exact for closed parts and a robust majority measure for already opened parts.
"""
import numpy as np
import pyvista as pv
import vtk
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

NORMALS_ARRAY_NAME = 'Normals'


def orient_normals_inward(surface: vtk.vtkPolyData) -> pv.PolyData:
    """
    Return a copy of the triangle surface whose winding is consistent within each connected part and whose normals
    point inward in every part. Points and cell order are kept, as is all point and cell data except stale normals.
    """
    consistent_surface = _make_winding_consistent(surface)
    triangles = _triangles(consistent_surface)
    part_labels = _connected_part_labels(triangles, consistent_surface.n_points)
    outward_triangles = np.isin(part_labels, _outward_parts(consistent_surface.points, triangles, part_labels))
    triangles[outward_triangles] = triangles[outward_triangles, ::-1]

    oriented_surface = consistent_surface.copy()
    oriented_surface.regular_faces = triangles
    return oriented_surface


def normals_point_inward(surface: vtk.vtkPolyData) -> bool:
    """True if no connected part of the triangle surface has an outward signed volume; the surface is not changed."""
    triangle_surface = pv.wrap(surface)
    triangles = _triangles(triangle_surface)
    part_labels = _connected_part_labels(triangles, triangle_surface.n_points)
    return not _outward_parts(triangle_surface.points, triangles, part_labels)


def has_same_winding(surface: vtk.vtkPolyData, other_surface: vtk.vtkPolyData) -> bool:
    """True if both triangle surfaces list the same cells with the same vertex order."""
    return np.array_equal(pv.wrap(surface).regular_faces, pv.wrap(other_surface).regular_faces)


def _make_winding_consistent(surface: vtk.vtkPolyData) -> pv.PolyData:
    # vtkPolyDataNormals only reorders the cells when it computes normals; any normals are stale after flipping.
    consistent_surface = pv.wrap(surface).compute_normals(cell_normals=True, point_normals=False,
                                                          split_vertices=False, consistent_normals=True,
                                                          auto_orient_normals=False)
    for data in (consistent_surface.cell_data, consistent_surface.point_data):
        data.pop(NORMALS_ARRAY_NAME, None)
    return consistent_surface


def _triangles(surface: pv.PolyData) -> np.ndarray:
    if not surface.is_all_triangles:
        raise ValueError("Normal orientation needs a surface made of triangles only")
    return surface.regular_faces


def _connected_part_labels(triangles: np.ndarray, point_count: int) -> np.ndarray:
    """Label of the connected part of every triangle; triangles sharing a point belong to the same part."""
    edge_starts = triangles.ravel()
    edge_ends = np.roll(triangles, -1, axis=1).ravel()
    point_adjacency = coo_matrix((np.ones(edge_starts.size), (edge_starts, edge_ends)),
                                 shape=(point_count, point_count))
    _, point_labels = connected_components(point_adjacency, directed=False)
    return point_labels[triangles[:, 0]]


def _outward_parts(points: np.ndarray, triangles: np.ndarray, part_labels: np.ndarray) -> list:
    return [part for part in np.unique(part_labels)
            if _signed_volume(points[triangles[part_labels == part]]) > 0]


def _signed_volume(triangle_vertices: np.ndarray) -> float:
    """
    Six times the signed volume enclosed by the triangles, as tetrahedra from their centroid to every triangle;
    positive for outward normals.
    """
    centred_vertices = triangle_vertices - triangle_vertices.reshape(-1, 3).mean(axis=0)
    return float(np.linalg.det(centred_vertices).sum())
