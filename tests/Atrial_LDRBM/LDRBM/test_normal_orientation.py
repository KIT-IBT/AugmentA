import numpy as np
import pytest
import pyvista as pv

from Atrial_LDRBM.LDRBM.normal_orientation import has_same_winding, normals_point_inward, orient_normals_inward

SECOND_SPHERE_OFFSET = (10.0, 0.0, 0.0)
OPENING_HEIGHT = 0.3


def _outward_sphere(center=(0.0, 0.0, 0.0)) -> pv.PolyData:
    return pv.Sphere(center=center)


def _flipped(surface: pv.PolyData) -> pv.PolyData:
    flipped_surface = surface.copy()
    flipped_surface.regular_faces = surface.regular_faces[:, ::-1]
    return flipped_surface


def _radial_normal_alignment(surface: pv.PolyData, center) -> np.ndarray:
    """Dot product of every cell normal with the direction from center to the cell; positive means outward."""
    with_normals = surface.compute_normals(cell_normals=True, point_normals=False, consistent_normals=False,
                                           auto_orient_normals=False, split_vertices=False)
    return np.einsum('ij,ij->i', with_normals.cell_data['Normals'], with_normals.cell_centers().points - center)


def _assert_inward(surface: pv.PolyData, center=(0.0, 0.0, 0.0)):
    assert np.all(_radial_normal_alignment(surface, np.asarray(center)) < 0)


def test_outward_sphere_is_flipped_inward():
    _assert_inward(orient_normals_inward(_outward_sphere()))


def test_inward_sphere_is_left_unchanged():
    inward_sphere = _flipped(_outward_sphere())

    assert has_same_winding(orient_normals_inward(inward_sphere), inward_sphere)


def test_each_part_is_oriented_on_its_own():
    biatrial_like = (_outward_sphere() + _flipped(_outward_sphere(SECOND_SPHERE_OFFSET))).clean()

    oriented = orient_normals_inward(biatrial_like)

    parts = oriented.split_bodies()
    assert len(parts) == 2
    for part in parts:
        _assert_inward(part.extract_surface(algorithm='dataset_surface'), part.center)


def test_inconsistent_winding_is_made_consistent_and_inward():
    sphere = _outward_sphere()
    mixed_triangles = sphere.regular_faces.copy()
    mixed_triangles[::2] = mixed_triangles[::2, ::-1]
    sphere.regular_faces = mixed_triangles

    _assert_inward(orient_normals_inward(sphere))


def test_opened_outward_surface_is_flipped_inward():
    opened_sphere = _outward_sphere().clip(normal='z', origin=(0.0, 0.0, OPENING_HEIGHT)).extract_surface(
        algorithm='dataset_surface')

    _assert_inward(orient_normals_inward(opened_sphere))


def test_points_and_point_data_are_kept():
    sphere = _outward_sphere()
    sphere.point_data['Ids'] = np.arange(sphere.n_points)

    oriented = orient_normals_inward(sphere)

    np.testing.assert_array_equal(oriented.points, sphere.points)
    np.testing.assert_array_equal(oriented.point_data['Ids'], sphere.point_data['Ids'])


def test_non_triangle_surface_is_rejected():
    with pytest.raises(ValueError):
        orient_normals_inward(pv.Cube())


def test_outward_surface_is_reported_and_left_unchanged():
    sphere = _outward_sphere()
    original_triangles = sphere.regular_faces.copy()

    assert not normals_point_inward(sphere)
    np.testing.assert_array_equal(sphere.regular_faces, original_triangles)


def test_inward_surface_is_reported_inward():
    assert normals_point_inward(_flipped(_outward_sphere()))
