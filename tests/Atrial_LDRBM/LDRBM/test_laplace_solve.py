import pytest
from carputils import settings, tools

from Atrial_LDRBM.LDRBM import laplace_solve
from Atrial_LDRBM.LDRBM.laplace_solve import LAPLACE_ELLIPTIC_OPTIONS_FILE, build_laplace_command, solve_laplace

ELLIPTIC_OPTIONS_FLAG = '-ellip_options_file'
SOLVER_FLAVORS = ['petsc', 'petsc-gamg-agg', 'boomeramg', 'parasails', 'direct']


@pytest.fixture
def carputils_flavor():
    def assign(flavor):
        settings.cli = tools.standard_parser().parse_args(['--flv', flavor])
    return assign


def _option_values(command, flag):
    arguments = list(command)
    return [arguments[index + 1] for index, argument in enumerate(arguments) if argument == flag]


@pytest.mark.parametrize('flavor', SOLVER_FLAVORS)
def test_pinned_options_file_is_the_last_elliptic_options_file(carputils_flavor, flavor):
    carputils_flavor(flavor)

    command = build_laplace_command('la_lps_v.par', '/job/Lp_v', '/mesh_surf/LA', ['/mesh_surf/ids_LPV'])

    assert _option_values(command, ELLIPTIC_OPTIONS_FLAG)[-1] == LAPLACE_ELLIPTIC_OPTIONS_FILE


def test_command_names_simulation_mesh_and_boundaries_in_order(carputils_flavor):
    carputils_flavor('petsc')

    command = build_laplace_command('la_lps_v.par', '/job/Lp_v', '/mesh_surf/LA',
                                    ['/mesh_surf/ids_LPV', '/mesh_surf/ids_RPV'])

    assert _option_values(command, '-simID') == ['/job/Lp_v']
    assert _option_values(command, '-meshname') == ['/mesh_surf/LA']
    assert _option_values(command, '-stim[0].elec.vtx_file') == ['/mesh_surf/ids_LPV']
    assert _option_values(command, '-stim[1].elec.vtx_file') == ['/mesh_surf/ids_RPV']


class _RecordingJob:
    ID = '/job'

    def __init__(self):
        self.commands = []

    def carp(self, command):
        self.commands.append(command)


def test_solve_maps_names_to_paths_in_the_surface_dir(monkeypatch):
    built = {}

    def record_build(par_file, **paths):
        built.update(par_file=par_file, **paths)
        return ['openCARP']

    monkeypatch.setattr(laplace_solve, 'build_laplace_command', record_build)
    job = _RecordingJob()

    solve_laplace(job, 'ra_lps_w.par', '/mesh_surf', 'RA', 'Lp_w', ['TV_S', 'TV_F'])

    assert built == {'par_file': 'ra_lps_w.par',
                     'simulation_dir': '/job/Lp_w',
                     'mesh_name': '/mesh_surf/RA',
                     'boundary_vtx_files': ['/mesh_surf/ids_TV_S', '/mesh_surf/ids_TV_F']}
    assert job.commands == [['openCARP']]
