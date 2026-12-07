"""
Runs one real LA Laplace solve at several MPI rank counts: carputils' default solver diverged depending on the
rank count, so the pinned solver must produce a complete solution at each of them.
"""
import os

import pytest
from carputils import settings, tools
from carputils.job import Job

from Atrial_LDRBM.LDRBM.laplace_solution import read_laplace_solution
from Atrial_LDRBM.LDRBM.laplace_solve import solve_laplace

TESTS_DIR = os.path.dirname(os.path.realpath(__file__))
LA_SURFACE_DIR = os.path.join(TESTS_DIR, 'good_results', 'LA_cutted_res_surf')
LA_PARFILE_DIR = os.path.join(TESTS_DIR, '..', 'Atrial_LDRBM', 'LDRBM', 'Fiber_LA', 'Parfiles')
SOLUTION_NAME = 'Lp_v'
RANK_COUNTS = [1, 4]


def _mesh_point_count(mesh_name):
    with open(f'{mesh_name}.pts') as points_file:
        return int(points_file.readline())


@pytest.mark.parametrize('rank_count', RANK_COUNTS)
def test_la_laplace_solution_is_complete(tmp_path, rank_count):
    settings.cli = tools.standard_parser().parse_args(['--np', str(rank_count)])
    job = Job(str(tmp_path))

    solve_laplace(job, os.path.join(LA_PARFILE_DIR, 'la_lps_v.par'), LA_SURFACE_DIR, 'LA', SOLUTION_NAME,
                  ['LPV', 'RPV'])

    read_laplace_solution(os.path.join(job.ID, SOLUTION_NAME),
                          _mesh_point_count(os.path.join(LA_SURFACE_DIR, 'LA')))
