import os

import pytest
import pyvista as pv

from pipeline import _ensure_obj_available

OLD_TIME_NS = 1_000_000_000_000_000_000
NEW_TIME_NS = 2_000_000_000_000_000_000


def _save_mesh(path, mesh: pv.PolyData, modification_time_ns: int) -> None:
    if str(path).endswith('.obj'):
        pv.save_meshio(str(path), mesh, file_format='obj')
    else:
        mesh.save(str(path))
    os.utime(path, ns=(modification_time_ns, modification_time_ns))


def _point_count(path) -> int:
    return pv.read(str(path)).n_points


def test_missing_obj_is_converted_from_the_source(tmp_path):
    _save_mesh(tmp_path / 'mesh.vtk', pv.Sphere(), NEW_TIME_NS)

    obj_path = _ensure_obj_available(str(tmp_path / 'mesh'))

    assert _point_count(obj_path) == pv.Sphere().n_points


def test_obj_older_than_its_source_is_regenerated(tmp_path):
    _save_mesh(tmp_path / 'mesh.obj', pv.Cube().triangulate(), OLD_TIME_NS)
    _save_mesh(tmp_path / 'mesh.vtk', pv.Sphere(), NEW_TIME_NS)

    obj_path = _ensure_obj_available(str(tmp_path / 'mesh'))

    assert _point_count(obj_path) == pv.Sphere().n_points


def test_obj_newer_than_its_sources_is_reused(tmp_path):
    _save_mesh(tmp_path / 'mesh.vtk', pv.Sphere(), OLD_TIME_NS)
    _save_mesh(tmp_path / 'mesh.obj', pv.Cube().triangulate(), NEW_TIME_NS)

    obj_path = _ensure_obj_available(str(tmp_path / 'mesh'))

    assert os.stat(obj_path).st_mtime_ns == NEW_TIME_NS


def test_obj_is_converted_from_the_newest_source(tmp_path):
    _save_mesh(tmp_path / 'mesh.vtk', pv.Cube().triangulate(), OLD_TIME_NS)
    _save_mesh(tmp_path / 'mesh.ply', pv.Sphere(), NEW_TIME_NS)

    obj_path = _ensure_obj_available(str(tmp_path / 'mesh'), '.ply')

    assert _point_count(obj_path) == pv.Sphere().n_points


def test_dotted_base_name_keeps_its_full_name(tmp_path):
    _save_mesh(tmp_path / '943.img_aligned.vtk', pv.Sphere(), NEW_TIME_NS)

    obj_path = _ensure_obj_available(str(tmp_path / '943.img_aligned'))

    assert obj_path == str(tmp_path / '943.img_aligned.obj')


def test_missing_source_and_obj_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        _ensure_obj_available(str(tmp_path / 'mesh'))
