import os

import numpy as np
from carputils.carpio import igb

SOLUTION_FILENAME = "phie.igb"


def read_laplace_solution(simulation_dir: str, expected_point_count: int) -> np.ndarray:
    """
    Read the openCARP Laplace solution of one simulation directory.

    openCARP can fail after writing only the IGB header, which would silently yield empty fields downstream,
    so the solution must hold exactly one value per mesh point.
    """
    solution_path = os.path.join(simulation_dir, SOLUTION_FILENAME)
    solution = igb.IGBFile(solution_path).data()
    if np.size(solution) != expected_point_count:
        raise RuntimeError(
            f"Laplace solution '{solution_path}' has {np.size(solution)} values, expected {expected_point_count} "
            f"(one per mesh point). The openCARP solve failed; check its output and "
            f"'{os.path.join(simulation_dir, 'petsc_err_log.txt')}'."
        )
    return solution
