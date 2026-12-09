import numpy as np
import pytest

from Atrial_LDRBM.LDRBM.Fiber_RA.Methods_RA import downsample_step, PathTooShortError

FRACTION = 0.1
PATH_NAME = "first pectinate muscle"
LIKELY_CAUSE = "pick the RAA apex at the appendage tip."


def _path(point_count):
    return np.zeros((point_count, 3))


def test_step_is_the_fraction_of_the_point_count():
    assert downsample_step(_path(57), FRACTION, PATH_NAME, LIKELY_CAUSE) == 5


def test_path_too_short_for_one_point_step_names_path_and_cause():
    with pytest.raises(PathTooShortError, match=f"{PATH_NAME} path has only 1 points.*{LIKELY_CAUSE}"):
        downsample_step(_path(1), FRACTION, PATH_NAME, LIKELY_CAUSE)


def test_shortest_path_with_one_point_step_is_accepted():
    assert downsample_step(_path(10), FRACTION, PATH_NAME, LIKELY_CAUSE) == 1
