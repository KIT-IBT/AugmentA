import os
from argparse import Namespace
from pathlib import Path

import pytest

from pipeline import _manual_orifice_source, _previous_orifice_files, _apex_sources

OLD_TIME_NS = 1_000_000_000_000_000_000
NEW_TIME_NS = 2_000_000_000_000_000_000
APEX_FILE_CONTENT = "atrium,x,y,z\nLAA,1.0,2.0,3.0\n"
ORIFICE_FILE_CONTENT = "orifice_name,x,y,z\nmitral valve,1,2,3\n"


def _args(atrium="LA", no_plot=False, orifice_file=None, apex_file=None):
    return Namespace(atrium=atrium, no_plot=no_plot, orifice_file=orifice_file, apex_file=apex_file)


def _write_file(path: Path, content: str, modified_ns: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    os.utime(path, ns=(modified_ns, modified_ns))
    return path


@pytest.fixture
def input_mesh(tmp_path) -> Path:
    return _write_file(tmp_path / "patient.vtk", "mesh", OLD_TIME_NS)


def test_previous_orifice_file_of_single_atrium_is_next_to_the_mesh(input_mesh):
    assert _previous_orifice_files(input_mesh, "LA", "LA") == [str(input_mesh.parent / "patient_orifices.csv")]


def test_previous_orifice_files_of_biatrial_part_prefer_the_part_file(input_mesh):
    assert _previous_orifice_files(input_mesh, "LA_RA", "RA") == [
        str(input_mesh.parent / "patient_atria" / "RA_orifices.csv"),
        str(input_mesh.parent / "patient_orifices.csv")]


def test_given_orifice_file_is_used_silently(input_mesh):
    assert _manual_orifice_source(_args(orifice_file="given.csv"), input_mesh, "LA") == {
        'orifice_coordinates_file': "given.csv"}


def test_without_previous_orifice_file_everything_is_picked(input_mesh):
    assert _manual_orifice_source(_args(), input_mesh, "LA") == {}


def test_previous_orifice_file_is_confirmed(input_mesh):
    previous_file = _write_file(input_mesh.parent / "patient_orifices.csv", ORIFICE_FILE_CONTENT, NEW_TIME_NS)

    assert _manual_orifice_source(_args(), input_mesh, "LA") == {
        'orifice_coordinates_file': str(previous_file), 'confirm_stored_coordinates': True}


def test_biatrial_part_falls_back_to_the_merged_orifice_file(input_mesh):
    merged_file = _write_file(input_mesh.parent / "patient_orifices.csv", ORIFICE_FILE_CONTENT, NEW_TIME_NS)

    source = _manual_orifice_source(_args(atrium="LA_RA", no_plot=True), input_mesh, "RA")

    assert source == {'orifice_coordinates_file': str(merged_file), 'confirm_stored_coordinates': False}


def test_given_apex_file_is_used_silently(input_mesh):
    assert _apex_sources(_args(apex_file="given.csv"), input_mesh) == ("given.csv", {})


def test_without_previous_apex_file_everything_is_picked(input_mesh):
    assert _apex_sources(_args(), input_mesh) == (None, {})


def test_previous_apexes_are_confirmed(input_mesh):
    _write_file(input_mesh.parent / "patient_apexes.csv", APEX_FILE_CONTENT, NEW_TIME_NS)

    assert _apex_sources(_args(), input_mesh) == (None, {"LAA": (1.0, 2.0, 3.0)})


def test_previous_apex_file_is_used_silently_without_display(input_mesh):
    previous_file = _write_file(input_mesh.parent / "patient_apexes.csv", APEX_FILE_CONTENT, NEW_TIME_NS)

    assert _apex_sources(_args(no_plot=True), input_mesh) == (str(previous_file), {})
