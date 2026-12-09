import os

import pytest

import standalones.previous_picks as previous_picks
from standalones.previous_picks import find_previous_pick_file, should_confirm_previous_picks, \
    pick_point_keeping_previous, PREVIOUS_PICK_HINT

OLD_TIME_NS = 1_000_000_000_000_000_000
NEW_TIME_NS = 2_000_000_000_000_000_000
PREVIOUS_POINT = (1.0, 2.0, 3.0)
NEW_POINT = (4.0, 5.0, 6.0)


def _write_file(path, modified_ns):
    path.write_text("content")
    os.utime(path, ns=(modified_ns, modified_ns))
    return str(path)


@pytest.fixture
def input_mesh(tmp_path):
    return _write_file(tmp_path / "mesh.vtk", OLD_TIME_NS)


def test_find_previous_pick_file_returns_first_existing_candidate(tmp_path):
    second = _write_file(tmp_path / "second.csv", NEW_TIME_NS)
    third = _write_file(tmp_path / "third.csv", NEW_TIME_NS)

    assert find_previous_pick_file([str(tmp_path / "missing.csv"), second, third]) == second


def test_find_previous_pick_file_without_existing_candidate_is_none(tmp_path):
    assert find_previous_pick_file([str(tmp_path / "missing.csv")]) is None


def test_fresh_picks_are_confirmed_with_display(tmp_path, input_mesh):
    pick_file = _write_file(tmp_path / "picks.csv", NEW_TIME_NS)

    assert should_confirm_previous_picks(pick_file, input_mesh, no_plot=False)


def test_stale_picks_are_still_confirmed_with_display(tmp_path):
    pick_file = _write_file(tmp_path / "picks.csv", OLD_TIME_NS)
    newer_mesh = _write_file(tmp_path / "mesh.vtk", NEW_TIME_NS)

    assert should_confirm_previous_picks(pick_file, newer_mesh, no_plot=False)


def test_fresh_picks_are_used_silently_without_display(tmp_path, input_mesh):
    pick_file = _write_file(tmp_path / "picks.csv", NEW_TIME_NS)

    assert not should_confirm_previous_picks(pick_file, input_mesh, no_plot=True)


def test_stale_picks_without_display_stop_the_run(tmp_path):
    pick_file = _write_file(tmp_path / "picks.csv", OLD_TIME_NS)
    newer_mesh = _write_file(tmp_path / "mesh.vtk", NEW_TIME_NS)

    with pytest.raises(RuntimeError, match="older than the input mesh"):
        should_confirm_previous_picks(pick_file, newer_mesh, no_plot=True)


def _fake_picker(picked_point, calls):
    def pick(mesh, object_name, current_point):
        calls.append((object_name, current_point))
        return current_point if picked_point is None else picked_point
    return pick


def test_previous_point_is_preselected_with_hint(monkeypatch):
    calls = []
    monkeypatch.setattr(previous_picks, "pick_point_with_preselection", _fake_picker(None, calls))

    assert pick_point_keeping_previous(None, "LAA appendage apex", PREVIOUS_POINT) == PREVIOUS_POINT
    object_name, current_point = calls[0]
    assert PREVIOUS_PICK_HINT in object_name
    assert tuple(current_point) == PREVIOUS_POINT


def test_without_previous_point_no_hint_is_shown(monkeypatch):
    calls = []
    monkeypatch.setattr(previous_picks, "pick_point_with_preselection", _fake_picker(NEW_POINT, calls))

    assert pick_point_keeping_previous(None, "LAA appendage apex", None) == NEW_POINT
    assert calls == [("LAA appendage apex", None)]


def test_closing_without_pick_and_without_previous_point_fails(monkeypatch):
    def pick_nothing(mesh, object_name, current_point):
        raise ValueError("nothing picked")
    monkeypatch.setattr(previous_picks, "pick_point_with_preselection", pick_nothing)

    with pytest.raises(RuntimeError, match="cancelled or failed"):
        pick_point_keeping_previous(None, "LAA appendage apex", None)
