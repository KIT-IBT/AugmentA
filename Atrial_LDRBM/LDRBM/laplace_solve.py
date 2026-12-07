import os

from carputils import tools

LAPLACE_ELLIPTIC_OPTIONS_FILE = os.path.join(os.path.dirname(os.path.realpath(__file__)), "laplace_ellip_opts")


def build_laplace_command(par_file: str, simulation_dir: str, mesh_name: str, boundary_vtx_files: list) -> list:
    """
    Build the openCARP command for one Laplace solve with Dirichlet boundaries on the given vertex files.

    carputils always adds the elliptic options file of its solver flavor, and openCARP uses the last
    occurrence of an option, so the pinned options file is appended last to override it.
    """
    command = tools.carp_cmd(par_file)
    command += ['-simID', simulation_dir,
                '-meshname', mesh_name]
    for stimulus_index, vtx_file in enumerate(boundary_vtx_files):
        command += [f'-stim[{stimulus_index}].elec.vtx_file', vtx_file]
    command += ['-ellip_options_file', LAPLACE_ELLIPTIC_OPTIONS_FILE]
    return command


def solve_laplace(job, par_file: str, surface_dir: str, atrium: str, solution_name: str, boundary_names: list):
    """
    Run one Laplace solve on the atrium mesh in surface_dir; the solution is written to <job.ID>/<solution_name>.

    boundary_names are the suffixes of the ids_<name> vertex files in surface_dir, in the stimulus order of par_file.
    """
    boundary_vtx_files = [os.path.join(surface_dir, f'ids_{boundary_name}') for boundary_name in boundary_names]
    command = build_laplace_command(par_file,
                                    simulation_dir=os.path.join(job.ID, solution_name),
                                    mesh_name=os.path.join(surface_dir, atrium),
                                    boundary_vtx_files=boundary_vtx_files)
    job.carp(command)
