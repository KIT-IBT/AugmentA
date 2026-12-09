import pandas as pd
import pyvista as pv

import standalones.open_orifices_manually as manual_opener
from standalones.open_orifices_manually import orifice_file_of_mesh, _orifice_centre, _save_orifice_centres

STORED_CENTRE = (1.0, 2.0, 3.0)
PICKED_CENTRE = (4.0, 5.0, 6.0)


def _record_picks(monkeypatch):
    calls = []

    def pick(mesh, object_name, previous_point):
        calls.append((object_name, previous_point))
        return PICKED_CENTRE
    monkeypatch.setattr(manual_opener, "pick_point_keeping_previous", pick)
    return calls


def test_orifice_file_of_mesh_lies_next_to_the_mesh():
    assert orifice_file_of_mesh("/data/patient/LA.vtk") == "/data/patient/LA_orifices.csv"


def test_stored_centre_is_used_without_window(monkeypatch):
    calls = _record_picks(monkeypatch)

    assert _orifice_centre(pv.Sphere(), "mitral valve", STORED_CENTRE, confirm_stored_centre=False) == STORED_CENTRE
    assert calls == []


def test_stored_centre_is_preselected_for_confirmation(monkeypatch):
    calls = _record_picks(monkeypatch)

    assert _orifice_centre(pv.Sphere(), "mitral valve", STORED_CENTRE, confirm_stored_centre=True) == PICKED_CENTRE
    assert calls == [("center of the mitral valve", STORED_CENTRE)]


def test_missing_centre_is_picked_without_preselection(monkeypatch):
    calls = _record_picks(monkeypatch)

    assert _orifice_centre(pv.Sphere(), "mitral valve", None, confirm_stored_centre=False) == PICKED_CENTRE
    assert calls == [("center of the mitral valve", None)]


def test_all_centres_are_saved(tmp_path):
    meshpath = str(tmp_path / "LA.vtk")

    _save_orifice_centres({"mitral valve": STORED_CENTRE, "LSPV": PICKED_CENTRE}, meshpath)

    saved = pd.read_csv(orifice_file_of_mesh(meshpath))
    assert saved["orifice_name"].tolist() == ["mitral valve", "LSPV"]
    assert tuple(saved.loc[1, ["x", "y", "z"]]) == PICKED_CENTRE
