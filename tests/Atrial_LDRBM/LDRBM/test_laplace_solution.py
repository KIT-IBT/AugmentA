import numpy as np
import pytest

from Atrial_LDRBM.LDRBM import laplace_solution
from Atrial_LDRBM.LDRBM.laplace_solution import read_laplace_solution

MESH_POINT_COUNT = 4


class _FakeIGBFile:
    solution = np.array([])

    def __init__(self, path):
        self.path = path

    def data(self):
        return self.solution


@pytest.fixture
def fake_igb(monkeypatch):
    monkeypatch.setattr(laplace_solution.igb, "IGBFile", _FakeIGBFile)
    return _FakeIGBFile


def test_returns_solution_with_one_value_per_point(fake_igb):
    fake_igb.solution = np.linspace(0, 1, MESH_POINT_COUNT)

    solution = read_laplace_solution("/sim/Lp_v", MESH_POINT_COUNT)

    np.testing.assert_array_equal(solution, fake_igb.solution)


def test_rejects_header_only_solution(fake_igb):
    fake_igb.solution = np.array([])

    with pytest.raises(RuntimeError, match="has 0 values, expected 4"):
        read_laplace_solution("/sim/Lp_v", MESH_POINT_COUNT)
