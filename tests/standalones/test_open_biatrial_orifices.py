import os

import pytest
import pyvista as pv

from standalones.open_biatrial_orifices import open_biatrial_orifices, split_atria, merge_part_orifice_files, \
    BIATRIAL_CUT_FILENAME

LA_CENTER = (0.0, 0.0, 0.0)
RA_CENTER = (50.0, 0.0, 0.0)
SPHERE_RADIUS = 10.0
LAA_APEX = (SPHERE_RADIUS, 0.0, 0.0)
RAA_APEX = (RA_CENTER[0] + SPHERE_RADIUS, 0.0, 0.0)
APEX_COORDINATES = {"LAA": LAA_APEX, "RAA": RAA_APEX}


def _write_biatrial_surface(directory, centers=(LA_CENTER, RA_CENTER)) -> str:
    spheres = [pv.Sphere(radius=SPHERE_RADIUS, center=center) for center in centers]
    path = os.path.join(directory, "biatrial.vtk")
    pv.merge(spheres).extract_surface().save(path)
    return path


def _center_x(path) -> float:
    return pv.read(path).center[0]


def test_split_atria_assigns_parts_by_apex(tmp_path):
    meshpath = _write_biatrial_surface(str(tmp_path))

    part_paths = split_atria(meshpath, APEX_COORDINATES, str(tmp_path / "parts"))

    assert _center_x(part_paths["LA"]) == pytest.approx(LA_CENTER[0], abs=1e-6)
    assert _center_x(part_paths["RA"]) == pytest.approx(RA_CENTER[0], abs=1e-6)


def test_split_atria_requires_both_apexes(tmp_path):
    meshpath = _write_biatrial_surface(str(tmp_path))

    with pytest.raises(ValueError, match="RAA"):
        split_atria(meshpath, {"LAA": LAA_APEX}, str(tmp_path / "parts"))


def test_split_atria_rejects_single_part_surface(tmp_path):
    meshpath = _write_biatrial_surface(str(tmp_path), centers=(LA_CENTER,))

    with pytest.raises(ValueError, match="found 1"):
        split_atria(meshpath, APEX_COORDINATES, str(tmp_path / "parts"))


def test_split_atria_rejects_both_apexes_on_same_part(tmp_path):
    meshpath = _write_biatrial_surface(str(tmp_path))

    with pytest.raises(ValueError, match="same surface part"):
        split_atria(meshpath, {"LAA": LAA_APEX, "RAA": LAA_APEX}, str(tmp_path / "parts"))


def test_merge_part_orifice_files_combines_both_atria(tmp_path):
    meshpath = _write_biatrial_surface(str(tmp_path))
    parts_dir = tmp_path / "biatrial_atria"
    parts_dir.mkdir()
    (parts_dir / "LA_orifices.csv").write_text("orifice_name,x,y,z\nmitral valve,1,2,3\n")
    (parts_dir / "RA_orifices.csv").write_text("orifice_name,x,y,z\ntricuspid valve,4,5,6\n")
    output_path = tmp_path / "biatrial_orifices.csv"

    merge_part_orifice_files(meshpath, str(output_path))

    assert output_path.read_text().splitlines() == [
        "orifice_name,x,y,z", "mitral valve,1,2,3", "tricuspid valve,4,5,6"]


def test_merge_part_orifice_files_keeps_previous_centres_of_atrium_without_part_file(tmp_path):
    meshpath = _write_biatrial_surface(str(tmp_path))
    parts_dir = tmp_path / "biatrial_atria"
    parts_dir.mkdir()
    (parts_dir / "LA_orifices.csv").write_text("orifice_name,x,y,z\nmitral valve,7,8,9\n")
    output_path = tmp_path / "biatrial_orifices.csv"
    output_path.write_text("orifice_name,x,y,z\nmitral valve,1,2,3\ntricuspid valve,4,5,6\n")

    merge_part_orifice_files(meshpath, str(output_path))

    assert sorted(output_path.read_text().splitlines()) == sorted([
        "orifice_name,x,y,z", "mitral valve,7,8,9", "tricuspid valve,4,5,6"])


def test_open_biatrial_orifices_opens_each_atrium_and_merges(tmp_path):
    meshpath = _write_biatrial_surface(str(tmp_path))
    opened_atria = []

    def open_single_atrium(part_meshpath, atrium):
        opened_atria.append(atrium)
        return part_meshpath, 0

    merged_path, apex_id = open_biatrial_orifices(meshpath, APEX_COORDINATES, open_single_atrium)

    assert opened_atria == ["LA", "RA"]
    assert apex_id == -1
    assert os.path.basename(merged_path) == BIATRIAL_CUT_FILENAME
    assert pv.read(merged_path).n_points == pv.read(meshpath).n_points
