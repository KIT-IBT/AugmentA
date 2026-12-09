# pipeline.py

# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr 19 14:55:02 2021

@author: Luca Azzolin

Copyright 2021 Luca Azzolin

Licensed to the Apache Software Foundation (ASF) under one
or more contributor license agreements.  See the NOTICE file
distributed with this work for additional information
regarding copyright ownership.  The ASF licenses this file
to you under the Apache License, Version 2.0 (the
"License"); you may not use this file except in compliance
with the License.  You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing,
software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.  See the License for the
specific language governing permissions and limitations
under the License.

"""

# TODO: !!!Done but needs testing!!! Allow appendage point to be provided from a text file instead of manual picking.
# TODO: Enable or disable steps by choice so that we resample first for X amount of meshes, then the user can pick the apex point.

import os
import sys
import traceback
from string import Template
from typing import Callable, Dict, Tuple, Any, Optional
from pathlib import Path

import numpy as np
import pandas as pd
import pyvista as pv
from scipy.spatial import cKDTree
from vtk_openCARP_methods_ibt.vtk_methods.exporting import vtk_polydata_writer
from vtk_openCARP_methods_ibt.vtk_methods.thresholding import get_lower_threshold
from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid

from standalones.function import cut_into_two_parts
from standalones.open_orifices_with_curvature import open_orifices_with_curvature
from standalones.open_orifices_manually import open_orifices_manually, _load_orifice_coordinates, \
    orifice_file_of_mesh
from standalones.open_biatrial_orifices import open_biatrial_orifices, merge_part_orifice_files, ATRIA, \
    APPENDAGE_OF_ATRIUM, PART_ORIFICE_FILE_SUFFIX, part_orifice_file
from standalones.previous_picks import Coordinate, find_previous_pick_file, should_confirm_previous_picks, \
    pick_point_keeping_previous
from standalones.prealign_meshes import prealign_meshes
from standalones.getmarks import get_landmarks
from standalones.create_SSM_instance import create_SSM_instance
from standalones.resample_surf_mesh import resample_surf_mesh

from Atrial_LDRBM.LDRBM.Fiber_LA import la_main
from Atrial_LDRBM.LDRBM.Fiber_RA import ra_main
from Atrial_LDRBM.LDRBM.normal_orientation import has_same_winding, orient_normals_inward

from vtk_openCARP_methods_ibt.AugmentA_methods.point_selection import pick_point, pick_point_with_preselection
from vtk_openCARP_methods_ibt.vtk_methods.filters import apply_vtk_geom_filter, vtk_append
from vtk_openCARP_methods_ibt.vtk_methods.mapper import mapp_ids_for_folder
from vtk_openCARP_methods_ibt.vtk_methods.reader import smart_reader

from Atrial_LDRBM.Generate_Boundaries.atrial_boundary_generator import AtrialBoundaryGenerator
from Atrial_LDRBM.Generate_Boundaries.orifice_landmarks import OrificeLandmarks
from Atrial_LDRBM.Generate_Boundaries.workflow_paths import WorkflowPaths

try:
    from augmentaupgrade.logging_setup import logger, set_log_file
except ImportError:
    from logging_setup import logger, set_log_file

EXAMPLE_DESCRIPTIVE_NAME = 'AugmentA: Patient-specific Augmented Atrial model Generation Tool'
EXAMPLE_AUTHOR = 'Luca Azzolin <luca.azzolin@kit.edu>'

LAA_APEX_ID_FOR_SSM = 6329
RAA_APEX_ID_FOR_SSM = 21685

# Orifice cutting radii in mm, used when not configured: non-valve orifices / valves
DEFAULT_MIN_CUTTING_RADIUS = 7.5
DEFAULT_MAX_CUTTING_RADIUS = 17.5
APEX_COORDINATE_COLUMNS = ['atrium', 'x', 'y', 'z']
# Apex coordinates picked on an input mesh are saved as '<input mesh basename>_apexes.csv' next to it
APEX_FILE_SUFFIX = '_apexes.csv'
OBJ_EXTENSION = '.obj'
OBJ_SOURCE_EXTENSIONS = ('.vtk', '.ply')

# Configuration for test data capture behavior
OVERWRITE_TEST_DATA = True  # Set to False to prevent overwriting existing test data files

pv.set_plot_theme('dark')

# Determine number of CPU cores for parallel processing
n_cpu = os.cpu_count()
if n_cpu is not None and n_cpu % 2 == 0:
    n_cpu = int(n_cpu / 2)


# --- Helper Functions ---
def _load_apex_ids(csv_base: str) -> Tuple[Optional[int], Optional[int]]:
    """
    Loads LAA and RAA IDs from '<csv_base>_mesh_data.csv'.
    :param csv_base: Base path (without extension) used to form '<csv_base>_mesh_data.csv'
    :return: Tuple containing (laa_id, raa_id). Each is an integer if found or None if missing.
    """
    csv_path = f"{csv_base}_mesh_data.csv"
    if not os.path.exists(csv_path):
        return None, None

    try:
        df = pd.read_csv(csv_path)
        laa = int(df["LAA_id"][0]) if "LAA_id" in df.columns and pd.notna(df["LAA_id"][0]) else None
        raa = int(df["RAA_id"][0]) if "RAA_id" in df.columns and pd.notna(df["RAA_id"][0]) else None
        return laa, raa
    except FileNotFoundError:
        return None, None
    except pd.errors.EmptyDataError:
        return None, None
    except (ValueError, KeyError, IndexError):
        return None, None


def _load_apex_ids_from_file(filepath: str) -> Dict[str, int]:
    """
    Reads a CSV file to load appendage apex IDs. The CSV file must have 'atrium' and 'id' columns.
    :param filepath: Path to the CSV file.
    :return: A dictionary mapping atrium names ('LAA', 'RAA') to integer IDs.
    """
    if not isinstance(filepath, str) or not filepath:
        raise ValueError("filepath must be a non-empty string.")
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Apex ID file not found: {filepath}")

    try:
        df = pd.read_csv(filepath)
        if "atrium" not in df.columns or "id" not in df.columns:
            raise ValueError("CSV must contain 'atrium' and 'id' columns.")

        # Set 'atrium' column as index and convert the 'id' column to a dictionary
        apex_ids = df.set_index('atrium')['id'].to_dict()

        # Ensure IDs are integers
        for key, value in apex_ids.items():
            apex_ids[key] = int(value)

        return apex_ids
    except Exception as e:
        raise RuntimeError(f"Error parsing apex file {filepath}: {e}")


def _load_apex_coordinates_from_file(filepath: str) -> Dict[str, Tuple[float, float, float]]:
    """
    Reads a CSV file to load appendage apex coordinates. The CSV file must have 'atrium', 'x', 'y', 'z' columns.
    :param filepath: Path to the CSV file.
    :return: A dictionary mapping atrium names ('LAA', 'RAA') to coordinate tuples.
    """
    if not isinstance(filepath, str) or not filepath:
        raise ValueError("filepath must be a non-empty string.")
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Apex coordinate file not found: {filepath}")

    try:
        df = pd.read_csv(filepath)
        if not all(col in df.columns for col in ['atrium', 'x', 'y', 'z']):
            raise ValueError("CSV must contain 'atrium', 'x', 'y', and 'z' columns.")

        apex_coords = {}
        for _, row in df.iterrows():
            apex_coords[row['atrium']] = (float(row['x']), float(row['y']), float(row['z']))

        return apex_coords
    except Exception as e:
        raise RuntimeError(f"Error parsing apex coordinate file {filepath}: {e}")


def _save_apex_ids(csv_base: str, ids: Dict[str, int]) -> None:
    """
    Saves apex IDs to '<csv_base>_mesh_data.csv'.
    :param csv_base: Base path (without extension) where '<csv_base>_mesh_data.csv' will be written
    :param ids: Dictionary with keys 'LAA_id' and/or 'RAA_id' mapping to integer IDs
    :return: None
    """
    df = pd.DataFrame(ids)
    df.to_csv(f"{csv_base}_mesh_data.csv", float_format="%.2f", index=False)


def _save_apex_coordinates(csv_base: str, coords: Dict[str, Tuple[float, float, float]]) -> None:
    """
    Saves apex coordinates to '<csv_base>_mesh_data.csv'.
    :param csv_base: Base path (without extension) where '<csv_base>_mesh_data.csv' will be written
    :param coords: Dictionary with keys 'LAA' and/or 'RAA' mapping to (x, y, z) tuples
    :return: None
    """
    data = {'atrium': [], 'x': [], 'y': [], 'z': []}
    for atrium, coord in coords.items():
        data['atrium'].append(atrium)
        data['x'].append(coord[0])
        data['y'].append(coord[1])
        data['z'].append(coord[2])

    df = pd.DataFrame(data)
    df.to_csv(f"{csv_base}_mesh_data.csv", float_format="%.6f", index=False)


def _save_apex_coordinates_to_file(filepath: str, coords: Dict[str, Tuple[float, float, float]]) -> None:
    """
    Saves apex coordinates to a CSV file in the format expected by _load_apex_coordinates_from_file.

    :param filepath: Full path to the output CSV file (e.g., '/path/to/LA_cutted_apexes.csv')
    :param coords: Dictionary with keys 'LAA' and/or 'RAA' mapping to (x, y, z) tuples
    :return: None
    """
    data = {'atrium': [], 'x': [], 'y': [], 'z': []}
    for atrium, coord in coords.items():
        data['atrium'].append(atrium)
        data['x'].append(float(coord[0]))
        data['y'].append(float(coord[1]))
        data['z'].append(float(coord[2]))

    df = pd.DataFrame(data)
    df.to_csv(filepath, index=False, float_format="%.6f")


def _save_orifice_coordinates_to_csv(csv_path: str, orifice_coords: dict) -> None:
    """
    Save orifice coordinates to CSV file.

    Args:
        csv_path: Full path to the CSV file to create
        orifice_coords: Dictionary mapping orifice names to (x, y, z) tuples
    """
    import pandas as pd

    if not orifice_coords:

        logger.warning(f"No orifice coordinates to save at {csv_path}")
        return

    data = {'orifice_name': [], 'x': [], 'y': [], 'z': []}

    for orifice_name, coords in orifice_coords.items():
        data['orifice_name'].append(orifice_name)
        data['x'].append(float(coords[0]))
        data['y'].append(float(coords[1]))
        data['z'].append(float(coords[2]))

    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False, float_format="%.6f")

    logger.info(f"File: {csv_path}")
    for name, coords in orifice_coords.items():
        logger.info(f"{name}: ({coords[0]:.6f}, {coords[1]:.6f}, {coords[2]:.6f})")


def _ensure_obj_available(base_path_no_ext: str, original_extension: str = ".vtk") -> str:
    """
    Ensure an up-to-date .obj file exists for the given base path (without extension) and return its path.

    An existing .obj is reused only if no source mesh (original extension, .vtk or .ply) is newer; otherwise it is
    converted from the newest source, so a rerun in the same directory never picks up a mesh of an earlier run.
    """
    obj_path = Path(f"{base_path_no_ext}{OBJ_EXTENSION}")
    source_paths = _existing_mesh_sources(base_path_no_ext, original_extension, obj_path)
    if obj_path.exists() and not _any_newer(source_paths, obj_path):
        return str(obj_path)
    if not source_paths:
        raise FileNotFoundError(f"Cannot ensure OBJ file: {obj_path}. No source mesh found for base "
                                f"'{base_path_no_ext}'.")

    newest_source = max(source_paths, key=lambda source_path: source_path.stat().st_mtime_ns)
    logger.info(f"Converting {newest_source} to {obj_path}")
    try:
        pv.save_meshio(str(obj_path), pv.read(str(newest_source)), file_format="obj")
    except Exception as e:
        raise RuntimeError(f"Failed to convert {newest_source} to OBJ: {e}") from e
    return str(obj_path)


def _existing_mesh_sources(base_path_no_ext: str, original_extension: str, obj_path: Path) -> list:
    # Concatenate instead of Path.with_suffix, which would cut dotted names like '943.img_aligned'.
    candidates = {Path(f"{base_path_no_ext}{extension}")
                  for extension in (original_extension, *OBJ_SOURCE_EXTENSIONS)}
    return [path for path in candidates if path.is_file() and path != obj_path]


def _any_newer(paths: list, reference_path: Path) -> bool:
    reference_time = reference_path.stat().st_mtime_ns
    return any(path.stat().st_mtime_ns > reference_time for path in paths)


def _setup(args) -> Tuple[WorkflowPaths, AtrialBoundaryGenerator]:
    """Initializes and returns the path and boundary generator objects."""
    paths = WorkflowPaths(initial_mesh_path=args.mesh, atrium=args.atrium)
    args.SSM_file = os.path.abspath(args.SSM_file)
    args.SSM_basename = os.path.abspath(args.SSM_basename)

    mesh = convert_mesh_to_polydata(args, paths)
    if not args.closed_surface:
        _orient_input_inward(mesh, paths.initial_mesh)

    generator = AtrialBoundaryGenerator(
        mesh_path=str(paths.initial_mesh),
        la_apex=getattr(args, "LAA", None),
        ra_apex=getattr(args, "RAA", None),
        la_base=getattr(args, "LAA_base", None),
        ra_base=getattr(args, "RAA_base", None),
        debug=bool(args.debug)
    )
    return paths, generator


def _orient_input_inward(mesh, mesh_path: Path) -> None:
    """Overwrite the input mesh with inward normals in every part; untouched if they already point inward."""
    oriented_mesh = orient_normals_inward(mesh)
    if has_same_winding(oriented_mesh, mesh):
        return
    logger.info(f"Orienting normals of {mesh_path} inward")
    oriented_mesh.save(str(mesh_path))


def convert_mesh_to_polydata(args, paths: WorkflowPaths) -> Any:
    mesh = smart_reader(str(paths.initial_mesh))
    if type(mesh) is vtkUnstructuredGrid:
        mesh = apply_vtk_geom_filter(mesh)
        vtk_polydata_writer(args.mesh, mesh)
    return mesh


def _select_orifice_opener(args) -> Callable[..., Tuple[str, int]]:
    """Choose the single-atrium orifice opener from the CLI options."""
    if not args.use_curvature_to_open:
        return open_orifices_manually
    return open_orifices_with_curvature if args.MRI else _cut_voltage_map


def _orifice_opener_params(args, opener: Callable, meshpath: str, atrium: str,
                           apex_coordinate: Optional[Tuple[float, float, float]],
                           input_mesh: Path) -> Dict[str, Any]:
    """Build the keyword arguments for one call of a single-atrium orifice opener."""
    params = {'meshpath': meshpath,
              'atrium': atrium,
              'MRI': args.MRI,
              'scale': args.scale,
              'min_cutting_radius': getattr(args, 'min_cutting_radius', DEFAULT_MIN_CUTTING_RADIUS),
              'max_cutting_radius': getattr(args, 'max_cutting_radius', DEFAULT_MAX_CUTTING_RADIUS),
              'debug': args.debug}
    if opener is open_orifices_manually:
        params.update(_manual_orifice_source(args, input_mesh, atrium))
    # Without a known apex the curvature opener asks for it interactively
    if opener is open_orifices_with_curvature and apex_coordinate is not None:
        params['apex_coordinate'] = apex_coordinate
    return params


def _manual_orifice_source(args, input_mesh: Path, atrium: str) -> Dict[str, Any]:
    """
    Orifice file arguments of the manual opener: a given orifice file is used silently; otherwise the centres an
    earlier run picked are shown for confirmation, or used silently without a display.
    """
    if getattr(args, 'orifice_file', None):
        return {'orifice_coordinates_file': args.orifice_file}

    previous_file = find_previous_pick_file(_previous_orifice_files(input_mesh, args.atrium, atrium))
    if previous_file is None:
        return {}
    return {'orifice_coordinates_file': previous_file,
            'confirm_stored_coordinates': should_confirm_previous_picks(previous_file, str(input_mesh),
                                                                        _has_no_display(args))}


def _previous_orifice_files(input_mesh: Path, input_atrium: str, atrium: str) -> list:
    """Orifice files an earlier run may have saved for one atrium, most specific first."""
    input_mesh_orifice_file = orifice_file_of_mesh(str(input_mesh))
    if input_atrium != "LA_RA":
        return [input_mesh_orifice_file]
    return [part_orifice_file(str(input_mesh), atrium), input_mesh_orifice_file]


def _has_no_display(args) -> bool:
    return bool(getattr(args, 'no_plot', False))


def _open_orifices(args, paths: WorkflowPaths,
                   apex_coordinates: Dict[str, Tuple[float, float, float]]) -> Tuple[str, int]:
    """Open the orifices of the input surface; a biatrial surface is opened atrium by atrium."""
    opener = _select_orifice_opener(args)
    logger.info(f"Opening orifices with {opener.__name__} for mesh='{args.mesh}', atrium='{args.atrium}'...")

    def open_single_atrium(meshpath: str, atrium: str) -> Tuple[str, int]:
        apex_coordinate = apex_coordinates.get(APPENDAGE_OF_ATRIUM[atrium])
        return opener(**_orifice_opener_params(args, opener, meshpath, atrium, apex_coordinate, paths.initial_mesh))

    if args.atrium == "LA_RA":
        return open_biatrial_orifices(str(paths.initial_mesh), apex_coordinates, open_single_atrium)
    return open_single_atrium(str(paths.initial_mesh), args.atrium)


def _orifice_landmarks_after_opening(args, paths: WorkflowPaths) -> Optional[OrificeLandmarks]:
    """
    Orifice centres used for manual opening, to name the rings later. Only the manual opener has them:
    from the orifice file, or picked in this run (saved as '<input mesh>_orifices.csv').
    """
    if _select_orifice_opener(args) is not open_orifices_manually:
        return None

    orifice_file = getattr(args, 'orifice_file', None)
    if not orifice_file:
        orifice_file = str(paths.initial_mesh.with_name(paths.initial_mesh.stem + PART_ORIFICE_FILE_SUFFIX))
        if args.atrium == "LA_RA":
            merge_part_orifice_files(str(paths.initial_mesh), orifice_file)

    centres = _load_orifice_coordinates(orifice_file)
    if not centres:
        logger.warning("No orifice coordinates available; rings are named by size and clustering heuristics.")
        return None

    logger.info(f"Rings will be named by the orifice coordinates in: {orifice_file}")
    return OrificeLandmarks.from_orifice_names(
        centres,
        vein_cutting_radius=getattr(args, 'min_cutting_radius', DEFAULT_MIN_CUTTING_RADIUS),
        valve_cutting_radius=getattr(args, 'max_cutting_radius', DEFAULT_MAX_CUTTING_RADIUS))


def _apex_sources(args, input_mesh: Path) -> Tuple[Optional[str], Dict[str, Coordinate]]:
    """
    Where apex coordinates come from: a given apex file is used silently; otherwise the apexes an earlier run
    picked are shown for confirmation, or used silently without a display.

    :return: Apex file to use silently (or None), and previous apex coordinates to confirm in the picking windows
    """
    if args.apex_file:
        return args.apex_file, {}

    previous_file = find_previous_pick_file([str(_apex_file_of_mesh(input_mesh))])
    if previous_file is None:
        return None, {}
    if should_confirm_previous_picks(previous_file, str(input_mesh), _has_no_display(args)):
        return None, _load_apex_coordinates_from_file(previous_file)
    return previous_file, {}


def _apex_file_of_mesh(input_mesh: Path) -> Path:
    return input_mesh.with_name(input_mesh.stem + APEX_FILE_SUFFIX)


def _apex_coordinates_before_opening(args, paths: WorkflowPaths, apex_file: Optional[str],
                                     previous_apexes: Dict[str, Coordinate]
                                     ) -> Tuple[Dict[str, Coordinate], Dict[str, Coordinate]]:
    """
    Determine the appendage apex coordinates known before orifice opening.

    They come from a coordinate apex file. A biatrial surface additionally needs both apexes to tell LA from RA,
    so missing ones are picked interactively on the input surface, with previous apexes preselected.

    :return: All known apex coordinates, and the subset that was picked interactively
    """
    coordinates = _apex_coordinates_from_file_if_available(apex_file)
    if args.atrium != "LA_RA":
        return coordinates, {}

    missing_appendages = [APPENDAGE_OF_ATRIUM[atrium] for atrium in ATRIA
                          if APPENDAGE_OF_ATRIUM[atrium] not in coordinates]
    if not missing_appendages:
        return coordinates, {}

    input_surface = pv.PolyData(apply_vtk_geom_filter(smart_reader(str(paths.initial_mesh))))
    picked = _pick_apex_coordinates(input_surface, missing_appendages, previous_apexes)
    return {**coordinates, **picked}, picked


def _apex_coordinates_from_file_if_available(apex_file: Optional[str]) -> Dict[str, Tuple[float, float, float]]:
    """Load apex coordinates from a coordinate apex file; ID apex files and no file yield no coordinates."""
    if not apex_file:
        return {}
    columns = pd.read_csv(apex_file, nrows=0).columns
    if not all(column in columns for column in APEX_COORDINATE_COLUMNS):
        return {}
    return _load_apex_coordinates_from_file(apex_file)


def _pick_apex_coordinates(mesh_pv: pv.PolyData, appendages: list,
                           previous_apexes: Dict[str, Coordinate]) -> Dict[str, Coordinate]:
    """Let the user pick the apex of each given appendage ('LAA', 'RAA') on the mesh, previous apexes preselected."""
    return {appendage: pick_point_keeping_previous(mesh_pv, f"{appendage} appendage apex",
                                                   previous_apexes.get(appendage))
            for appendage in appendages}


def _map_apex_coordinates_to_ids(coordinates: Dict[str, Tuple[float, float, float]], mesh_pv: pv.PolyData,
                                 appendages: list) -> Dict[str, int]:
    """Map the apex coordinate of each given appendage to the closest point ID on the mesh."""
    apex_ids = {}
    for appendage in appendages:
        apex_ids[appendage] = int(mesh_pv.find_closest_point(coordinates[appendage]))
        logger.info(f"{appendage} apex at coordinate {coordinates[appendage]} mapped to point ID {apex_ids[appendage]}")
    return apex_ids


def _prepare_surface(paths: WorkflowPaths, generator: AtrialBoundaryGenerator, args) -> int:
    """
    Handle all surface preparation steps: epi/endo separation,
    orifice opening, and THEN apex picking on the final geometry.
    This unifies the manual and automated workflows.
    """
    apex_id_for_resampling = -1
    apex_coordinates_before_opening = {}
    # Apex coordinates picked interactively, saved at the end for test automation
    apex_coordinates_picked = {}
    apex_file, previous_apexes = _apex_sources(args, paths.initial_mesh)

    # --- Step 1: Prepare Surface Geometry (Cut or Separate) ---
    if args.closed_surface:
        generator.load_element_tags(csv_filepath=args.tag_csv)
        generator.separate_epi_endo(tagged_volume_mesh_path=str(paths.initial_mesh), atrium=args.atrium)
        paths._update_stage('epi_separated', base_path=str(paths.closed_surface_epi_mesh))

    elif args.open_orifices:
        apex_coordinates_before_opening, apex_coordinates_picked = _apex_coordinates_before_opening(
            args, paths, apex_file, previous_apexes)

        # open_orifices_with_curvature may return a valid apex ID; the other openers return -1.
        cut_path, returned_apex_id = _open_orifices(args, paths, apex_coordinates_before_opening)

        if cut_path is None or not Path(cut_path).exists():
            raise FileNotFoundError(f"Orifice opening failed: Invalid cut_path '{cut_path}'")

        generator.orifice_landmarks = _orifice_landmarks_after_opening(args, paths)

        paths._update_stage('cut', base_path=str(Path(cut_path).with_suffix('')))
        logger.info(f"Mesh after orifice cutting: {cut_path}")
        # If the function was curvature-based, it found the apex for us.
        if returned_apex_id != -1:
            apex_id_for_resampling = returned_apex_id

    # --- Step 2: Determine Apex on the FINAL Geometry ---
    # This block now runs AFTER the mesh has been cut or separated.
    # It handles both automated (file-based) and manual apex picking.

    apex_ids_determined = {}

    # Only perform apex picking if the orifice function didn't already provide it.
    if apex_id_for_resampling == -1:
        logger.info("--- Determining Apex on Final Mesh ---")
        # Load the final mesh for apex determination
        final_mesh_path = paths.active_mesh_base.with_suffix('.vtk')
        if not final_mesh_path.exists():
            raise FileNotFoundError(f"Final mesh not found at {final_mesh_path}")

        final_mesh_polydata = apply_vtk_geom_filter(smart_reader(str(final_mesh_path)))
        final_mesh_pv = pv.PolyData(final_mesh_polydata)

        if args.atrium == "LA":
            atria_to_process = ["LAA"]
        elif args.atrium == "RA":
            atria_to_process = ["RAA"]
        elif args.atrium == "LA_RA":
            atria_to_process = ["LAA", "RAA"]
        else:
            raise ValueError(f"Unknown atrium type: {args.atrium}")

        if all(atrium_key in apex_coordinates_before_opening for atrium_key in atria_to_process):
            logger.info("Using the apex coordinates determined before orifice opening")
            apex_ids_determined = _map_apex_coordinates_to_ids(
                apex_coordinates_before_opening, final_mesh_pv, atria_to_process)

        elif apex_file:
            logger.info(f"Loading apex coords from file: {apex_file}")
            # Check if file contains coordinates (x,y,z) or IDs
            try:
                df = pd.read_csv(apex_file)
            except Exception as e:
                raise RuntimeError(f"Failed to read apex file {apex_file}: {e}")

            # Determine file format
            has_coordinates = all(col in df.columns for col in ['atrium', 'x', 'y', 'z'])
            has_ids = all(col in df.columns for col in ['atrium', 'id'])

            if has_coordinates:
                logger.info("Detected coordinate-based apex file format")
                apex_coords_dict = _load_apex_coordinates_from_file(apex_file)

                for atrium_key in atria_to_process:
                    if atrium_key not in apex_coords_dict:
                        raise ValueError(f"Apex file does not contain coordinates for {atrium_key}")

                apex_ids_determined = _map_apex_coordinates_to_ids(apex_coords_dict, final_mesh_pv, atria_to_process)
            elif has_ids:
                logger.warning("Detected ID-based apex file format")
                logger.warning("Point IDs may be invalid if mesh topology changed during processing")
                apex_ids_from_file = _load_apex_ids_from_file(apex_file)

                for atrium_key in atria_to_process:
                    if atrium_key not in apex_ids_from_file:
                        raise ValueError(f"Apex file does not contain ID for {atrium_key}")

                    proposed_apex_id = apex_ids_from_file[atrium_key]

                    # Bounds check
                    if proposed_apex_id < final_mesh_polydata.GetNumberOfPoints():
                        logger.warning(f"Using apex ID {proposed_apex_id} for {atrium_key} from file")
                        logger.warning("This ID was valid on original mesh but may point to wrong location")
                        if args.debug:
                            coord_at_id = final_mesh_polydata.GetPoint(proposed_apex_id)
                            logger.debug(f"Point ID {proposed_apex_id} is at coordinate: {coord_at_id}")
                        apex_ids_determined[atrium_key] = proposed_apex_id

                    else:
                        logger.error(f"Apex ID {proposed_apex_id} for {atrium_key} is out of bounds")
                        logger.error("Falling back to interactive picking")

                        apex_coord = pick_point(final_mesh_pv, f"{atrium_key} appendage apex")

                        if apex_coord is None:
                            raise RuntimeError(f"Apex picking for {atrium_key} cancelled or failed.")

                        apex_ids_determined[atrium_key] = int(final_mesh_pv.find_closest_point(apex_coord))

            else:
                raise ValueError(
                    f"Apex file format not recognized. Expected either:\n"
                    f"  - Coordinate format: columns 'atrium', 'x', 'y', 'z'\n"
                    f"  - ID format: columns 'atrium', 'id'\n"
                    f"Found columns: {df.columns.tolist()}")

        else:  # Manual interactive picking
            logger.info("No apex file provided. Starting interactive point picking on final mesh...")
            apex_coordinates_picked = _pick_apex_coordinates(final_mesh_pv, atria_to_process, previous_apexes)
            apex_ids_determined = _map_apex_coordinates_to_ids(apex_coordinates_picked, final_mesh_pv, atria_to_process)

        # Set the determined apex IDs on the generator
        if "LAA" in apex_ids_determined:
            generator.la_apex = apex_ids_determined["LAA"]
            apex_id_for_resampling = apex_ids_determined["LAA"]  # For return value
        if "RAA" in apex_ids_determined:
            generator.ra_apex = apex_ids_determined["RAA"]
            if apex_id_for_resampling == -1:  # Only set if LAA wasn't processed
                apex_id_for_resampling = apex_ids_determined["RAA"]

    # --- Step 3: Update State and Save Apex Info ---
    if apex_id_for_resampling == -1:
        raise ValueError("Failed to determine a valid apex ID.")

    if args.atrium == "LA":
        generator.la_apex = apex_id_for_resampling
    elif args.atrium == "RA":
        generator.ra_apex = apex_id_for_resampling

    # Save the determined apex ID for subsequent steps
    csv_data_to_save = {}
    if generator.la_apex is not None:
        csv_data_to_save["LAA_id"] = [generator.la_apex]
    if generator.ra_apex is not None:
        csv_data_to_save["RAA_id"] = [generator.ra_apex]

    if csv_data_to_save:
        _save_apex_ids(str(paths.active_mesh_base), csv_data_to_save)
        logger.info(f"Saved final apex ID to {paths.active_mesh_base}_mesh_data.csv")

    # Save apex coordinates to input-mesh-named CSV for test automation
    if apex_coordinates_picked:
        apex_csv_for_testing = _apex_file_of_mesh(paths.initial_mesh)
        _save_apex_coordinates_to_file(str(apex_csv_for_testing), apex_coordinates_picked)

        logger.info("--- Saving Apex Coordinates for Testing... ---")
        logger.info(f"File: {apex_csv_for_testing}")

        for atrium, coord in apex_coordinates_picked.items():

            logger.info(f"{atrium}: ({coord[0]:.6f}, {coord[1]:.6f}, {coord[2]:.6f})")
        if getattr(args, 'save_test_data', False):

            logger.info( "Will be automatically copied to tests/test_data/ at pipeline at the end of the execution of the program.")
        else:
            logger.info("Copy this file to tests/test_data/ for automated tests")

    return apex_id_for_resampling


def _ensure_ssm_base_landmarks_exist(args: Any) -> None:
    """
    Check for SSM base landmarks and generate them if missing.

    :param args: Arguments object with attributes:
        - SSM_basename: Base path for the SSM model
        - debug: Debug flag (optional)
    :return: None
    """
    ssm_base_landmarks_file = Path(f"{args.SSM_basename}_surf") / "landmarks.json"
    if ssm_base_landmarks_file.is_file():
        logger.info(f"Found existing SSM base landmarks: {ssm_base_landmarks_file}")
        return

    logger.info("SSM base landmarks not found. Generating...")
    ssm_basename_obj = _ensure_obj_available(args.SSM_basename,
                                             original_extension=".vtk")

    try:
        ssm_base_generator = AtrialBoundaryGenerator(mesh_path=str(ssm_basename_obj),
                                                     la_apex=LAA_APEX_ID_FOR_SSM,
                                                     ra_apex=RAA_APEX_ID_FOR_SSM,
                                                     debug=getattr(args, "debug", False))

        ssm_base_generator.extract_rings(surface_mesh_path=str(ssm_basename_obj),
                                         output_dir=str(ssm_base_landmarks_file.parent))

        get_landmarks(args.SSM_basename, 0, 1)
        logger.info(f"SSM base landmarks generated in {ssm_base_landmarks_file.parent}/")

    except Exception as e:
        raise RuntimeError(f"Error during ring extraction for SSM base '{ssm_basename_obj}': {e}")


def _generate_target_mesh_landmarks(paths: WorkflowPaths, args: Any) -> None:
    """
    Pre-align and generate landmarks for the target mesh.

    :param paths: WorkflowPaths tracking file paths for each stage
    :param args:  Arguments object with attributes:
                  - SSM_basename: Base name of the SSM model
                  - atrium:       'LA', 'RA', or 'LA_RA'
    :return:       None
    """
    # Step 1: Pre-align the cut mesh to the SSM base
    try:
        logger.info(f"Pre-aligning target '{paths.cut_mesh}' to SSM base '{args.SSM_basename}'.")

        prealign_meshes(str(paths.cut_mesh), args.SSM_basename, args.atrium, 0)
    except Exception as e:
        raise RuntimeError(f"Pre-alignment failed for '{paths.cut_mesh}': {e}")

    # Step 2: Generate landmarks on the pre-aligned mesh
    try:
        logger.info(f"Generating landmarks for target '{paths.cut_mesh}'.")
        get_landmarks(str(paths.cut_mesh), prealigned=1, scale=1)
    except Exception as e:
        raise RuntimeError(f"Landmark generation failed for '{paths.cut_mesh}': {e}")


def _cut_voltage_map(meshpath, atrium, MRI, scale, min_cutting_radius,
                     max_cutting_radius, debug):
    mesh = smart_reader(meshpath)
    point_data = mesh.GetPointData()

    cut_array_names = [point_data.GetArrayName(i) for i in range(point_data.GetNumberOfArrays())]
    candidates = ["valve", "cutoutMask"]

    selected = next((name for name in candidates if name in cut_array_names), None)
    thresholded_unst_grid = get_lower_threshold(mesh, 0.5, "vtkDataObject::FIELD_ASSOCIATION_POINTS",
                                                selected).GetOutput()
    poly_mesh = apply_vtk_geom_filter(thresholded_unst_grid)
    path_no_ext = os.path.splitext(meshpath)[0]
    cut_path = path_no_ext + "_cut.vtk"
    vtk_polydata_writer(cut_path, poly_mesh)
    return cut_path, -1


def _create_ssm_registration_script(paths: WorkflowPaths, args: Any) -> None:
    """
    Create the SSM fitting algorithm script from a template.

    :param paths: WorkflowPaths tracking file paths for each stage
    :param args: Arguments object with attributes:
        - SSM_file: Path to the SSM H5 file
        - SSM_basename: Base name for the SSM model directory
    :return: None
    """
    os.makedirs(str(paths.ssm_target_dir), exist_ok=True)

    template_path = 'template/Registration_ICP_GP_template.txt'

    # Read the template file
    try:
        with open(template_path, 'r') as f:
            template_string = f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"Required template file missing: {template_path}")

    # Substitute variables into the template
    try:
        template = Template(template_string)
        script_content = template.substitute(
            SSM_file=args.SSM_file,
            SSM_dir=f"{args.SSM_basename}_surf",
            target_dir=str(paths.ssm_target_dir)
        )
    except Exception as e:
        raise RuntimeError(f"Template substitution failed: {e}")

    # Write the filled-in script to disk
    script_path = paths.ssm_target_dir / 'Registration_ICP_GP.txt'
    try:
        with open(script_path, 'w') as f:
            f.write(script_content)
        logger.info(f"SSM Fitting script written to '{script_path}'.")
    except Exception as e:
        raise RuntimeError(f"Failed to write registration script '{script_path}': {e}")


def _resample_ssm_output_if_needed(args: Any, paths: WorkflowPaths, apex_id_for_resampling: int) -> None:
    """
    If requested, resamples the newly fitted SSM mesh.

    :param args:                   Arguments object with resampling flags and parameters
    :param paths:                  WorkflowPaths tracking mesh file paths
    :param apex_id_for_resampling: Apex ID to use for resampling
    :return:                       None
    """
    if not getattr(args, 'resample_input', False):
        return

    try:
        resample_surf_mesh(
            meshname=str(paths.active_mesh_base),  # The active mesh is now the 'fit' mesh
            target_mesh_resolution=args.target_mesh_resolution,
            find_apex_with_curv=1,
            scale=args.scale,
            apex_id=apex_id_for_resampling,
            atrium=args.atrium
        )
        paths._update_stage('resampled', base_path=str(paths.resampled_mesh))
    except Exception as e:
        raise RuntimeError(f"SSM output resampling failed for '{paths.active_mesh_base}': {e}")


def _create_ssm_instance_from_coeffs(paths: WorkflowPaths, args: Any) -> None:
    """
    Creates a new mesh instance from the SSM using a coefficients file.

    :param paths: WorkflowPaths tracking file paths for each stage
    :param args: Arguments object with attributes:
        - SSM_file: Base path to the SSM H5 file
    :return: None
    """
    coeffs_file = paths.ssm_target_dir / "coefficients.txt"
    if not coeffs_file.is_file():
        raise FileNotFoundError(
            f"Coefficients file not found: {coeffs_file}. Run the external SSM fitting process first.")

    try:
        create_SSM_instance(
            f"{args.SSM_file}.h5",
            str(coeffs_file),
            str(paths.fit_mesh.with_suffix(".obj"))
        )
    except Exception as e:
        raise RuntimeError(f"Failed to create SSM instance from coefficients: {e}")


def _run_final_labeling_and_fibers_for_ssm(args: Any, paths: WorkflowPaths, generator: AtrialBoundaryGenerator,
                                           n_cpu: int) -> None:
    """
    Handle the final steps of labeling and fiber generation for the SSM output.

    :param args:       Arguments object with flags and parameters
    :param paths:      WorkflowPaths tracking file paths for each stage
    :param generator:  AtrialBoundaryGenerator for ring extraction
    :param n_cpu:      Number of CPU cores for fiber scripts
    :return:           None
    """
    mesh_base = paths.active_mesh_base
    laa_id, raa_id = _load_apex_ids(str(mesh_base))
    generator.la_apex = laa_id
    generator.ra_apex = raa_id
    logger.info(f"Generator apex IDs for final processing: LAA={generator.la_apex}, RAA={generator.ra_apex}")

    if getattr(args, "resample_input", False):
        source_ext = ".ply"
    else:
        source_ext = ".obj"
    path_for_labeling_obj = _ensure_obj_available(str(mesh_base), source_ext)

    try:
        generator.extract_rings(surface_mesh_path=path_for_labeling_obj, output_dir=str(paths.surf_dir))
        logger.info(f"Final ring extraction on SSM result '{mesh_base.name}' complete.")
    except Exception as e:
        raise RuntimeError(f"Final ring extraction failed: {e}")

    fiber_main = la_main if args.atrium == "LA" else ra_main
    try:
        fiber_main.run([
            "--mesh", str(mesh_base),
            "--np", str(n_cpu),
            "--ofmt", args.ofmt,
            "--debug", str(args.debug),
            "--overwrite-behaviour", "append"
        ])
    except Exception as e:
        raise RuntimeError(f"Fiber generation script failed: {e}")


def _run_ssm_fitting(paths: WorkflowPaths, generator: AtrialBoundaryGenerator, args: Any, apex_id_for_resampling: int,
                     n_cpu: int) -> None:
    """
    Orchestrate the SSM fitting workflow by calling modular sub-steps.

    :param paths: WorkflowPaths tracking file paths for each stage
    :param generator: AtrialBoundaryGenerator used for ring extraction
    :param args: Arguments object with flags and parameters
    :param apex_id_for_resampling: Apex ID to use if resampling is required
    :param n_cpu: Number of CPU cores for parallel tasks
    :return: None
    """

    # Stage 1: Prepare landmarks
    _ensure_ssm_base_landmarks_exist(args)
    _generate_target_mesh_landmarks(paths, args)

    # Stage 2: Create the registration script for the external fitting tool
    _create_ssm_registration_script(paths, args)

    # Stage 3: Instantiate mesh from the fitting coefficients
    _create_ssm_instance_from_coeffs(paths, args)
    paths._update_stage('fit', base_path=str(paths.fit_mesh))

    # Stage 4: Resample the new instance if requested
    _resample_ssm_output_if_needed(args, paths, apex_id_for_resampling)

    # Stage 5: Run final labeling and fiber generation on the result
    _run_final_labeling_and_fibers_for_ssm(args, paths, generator, n_cpu)


def _resample_mesh_if_needed(args: Any, paths: WorkflowPaths):
    """
    If requested, resamples the mesh and updates the pipeline path.

    :param args: Workflow arguments containing resample flags and parameters
    :param paths: WorkflowPaths object tracking mesh file paths
    :return: None
    """
    if not args.resample_input:
        logger.info("No resampling requested (resample_input=0).")
        return

    # Check if apex information is available from any source
    apex_available = False
    apex_source = "unknown"

    # Check if apex was provided via file
    if args.apex_file:
        apex_available = True
        apex_source = "apex file"

    # Check if interactive selection is enabled
    elif args.find_appendage:
        apex_available = True
        apex_source = "interactive selection"

    # Check if apex IDs were already saved from a previous step
    else:
        laa_id, raa_id = _load_apex_ids(str(paths.active_mesh_base))
        if laa_id is not None or raa_id is not None:
            apex_available = True
            apex_source = "previously saved IDs"

    if not apex_available:
        logger.warning("Resampling requested but no apex information available.")
        logger.warning(
            "Provide apex via --apex-file, enable --find_appendage=1, or ensure apex IDs were saved in a previous step.")

        return

    logger.info(f"Resampling requested and apex information available from {apex_source}.")

    laa_id, raa_id = _load_apex_ids(str(paths.active_mesh_base))
    apex_id_to_pass = -1
    ra_apex_id_to_pass = -1
    if args.atrium in ("LA", "LA_RA") and laa_id is not None:
        apex_id_to_pass = laa_id
    elif args.atrium == "RA" and raa_id is not None:
        apex_id_to_pass = raa_id
    if args.atrium == "LA_RA" and raa_id is not None:
        ra_apex_id_to_pass = raa_id

    # This is a safeguard. In your test, this condition should not be met.
    if apex_id_to_pass == -1 and not args.find_appendage:
        raise ValueError("Could not load a valid apex ID for automated resampling.")

    mesh_base = paths.active_mesh_base
    logger.info(f"Resampling mesh: '{mesh_base.name}'")

    # Ensure an OBJ exists for meshtool, converting from the original extension if needed
    source_ext = mesh_base.suffix or paths.initial_mesh_ext
    _ensure_obj_available(str(mesh_base), original_extension=source_ext)

    # Perform the resampling operation
    try:
        resample_surf_mesh(meshname=str(paths.active_mesh_base),
                           target_mesh_resolution=args.target_mesh_resolution,
                           find_apex_with_curv=0,
                           scale=args.scale,
                           apex_id=apex_id_to_pass,
                           # Use the loaded apex id instead of -1 if apex_file enabled(-1 means pick them by hand)
                           atrium=args.atrium,
                           ra_apex_id=ra_apex_id_to_pass)
    except Exception as e:
        raise RuntimeError(f"Mesh resampling failed for '{paths.active_mesh_base}': {e}")

    try:
        paths._update_stage(stage_name='resampled', base_path=str(paths.resampled_mesh))
    except Exception as e:
        raise RuntimeError(f"Failed to update workflow path after resampling: {e}")

    logger.info(f"Resampling complete. Active mesh is now: {paths.active_mesh_base.name}")


def _update_generator_with_apex_ids(paths: WorkflowPaths, generator: AtrialBoundaryGenerator) -> None:
    """
    Load the correct apex IDs for the active mesh and set them on the generator.

    :param paths: WorkflowPaths tracking file paths for each pipeline stage
    :param generator: AtrialBoundaryGenerator instance to update with apex IDs
    :return: None
    """
    laa_id, raa_id = _load_apex_ids(str(paths.active_mesh_base))

    if laa_id is not None:
        generator.la_apex = laa_id
    if raa_id is not None:
        generator.ra_apex = raa_id

    logger.info(
        f"Final apex IDs after resampling for '{paths.active_mesh_base.name}': LAA={generator.la_apex}, RAA={generator.ra_apex}")


def _execute_labeling_and_fiber_generation(args: Any, paths: WorkflowPaths, generator: AtrialBoundaryGenerator,
                                           n_cpu: int) -> None:
    """
    Run the final ring extraction and execute the external fiber scripts.

    :param args: Command-line arguments or config object
    :param paths: WorkflowPaths tracking input/output mesh paths
    :param generator: AtrialBoundaryGenerator for ring extraction
    :param n_cpu: Number of CPU cores for fiber scripts
    :return: None
    """
    # Ensure the mesh is in OBJ format for labeling
    path_for_labeling_obj = _ensure_obj_available(str(paths.active_mesh_base), paths.active_mesh_base.suffix)
    if args.debug:
        logger.debug(f"Ensuring OBJ for final labeling exists at: {path_for_labeling_obj}")

    try:
        if args.atrium == "LA_RA":
            try:
                # Ring extraction for combined LA and RA
                generator.extract_rings(surface_mesh_path=path_for_labeling_obj, output_dir=str(paths.surf_dir))
                logger.info(f"Ring extraction for LA_RA on {path_for_labeling_obj} complete.")

            except FileNotFoundError as e:
                raise FileNotFoundError(
                    f"Mesh file not found for LA_RA ring extraction: {path_for_labeling_obj}") from e
            except PermissionError as e:
                raise PermissionError(f"Cannot write LA_RA rings to: {paths.surf_dir}") from e
            except Exception as e:
                raise RuntimeError(f"LA_RA ring extraction failed: {e}") from e

            # Run fiber generation for both atria
            logger.info(f"Running LA fibers for LA_RA on mesh: {str(paths.active_mesh_base)}")
            args.atrium = "LA"
            la_main.run(
                ["--mesh", str(paths.active_mesh_base),
                 "--np", str(n_cpu),
                 "--ofmt", args.ofmt,
                 "--debug", str(args.debug),
                 "--overwrite-behaviour",
                 "append"]
            )

            logger.info(f"Running RA fibers for LA_RA on mesh: {str(paths.active_mesh_base)}")
            args.atrium = "RA"
            ra_main.run(
                ["--mesh", str(paths.active_mesh_base),
                 "--add_bridges", str(args.add_bridges),
                 "--np", str(n_cpu),
                 "--ofmt", args.ofmt,
                 "--debug", str(args.debug),
                 "--overwrite-behaviour",
                 "append"]
            )

            # Scale and convert the final LA_RA output
            args.atrium = "LA_RA"
            scale_val = 1000 * float(args.scale)
            input_mesh_carp_txt = str(paths.final_bilayer_mesh('').with_suffix(''))  # Get base path without extension
            output_mesh_carp_txt_um = f"{input_mesh_carp_txt}_um"
            cmd1 = (f"meshtool convert "
                    f"-imsh={input_mesh_carp_txt} "
                    f"-ifmt=carp_txt "
                    f"-omsh={output_mesh_carp_txt_um} "
                    f"-ofmt=carp_txt "
                    f"-scale={scale_val}")

            cmd2 = (f"meshtool convert "
                    f"-imsh={output_mesh_carp_txt_um} "
                    f"-ifmt=carp_txt "
                    f"-omsh={output_mesh_carp_txt_um} "
                    f"-ofmt=vtk")

            os.system(cmd1)
            os.system(cmd2)

        elif args.atrium == "LA":
            logger.info(f"LA path is underway (non-SSM). Labeling and preparing fibers for: {path_for_labeling_obj}")
            logger.info(f"Using LAA: {generator.la_apex} for labeling.")

            try:
                generator.extract_rings(surface_mesh_path=path_for_labeling_obj,
                                        output_dir=str(paths.surf_dir))
                logger.info(f"Ring extraction for LA_RA on {path_for_labeling_obj} complete.")
            except FileNotFoundError as e:
                raise FileNotFoundError(
                    f"Mesh file not found for LA_RA ring extraction: {path_for_labeling_obj}") from e
            except PermissionError as e:
                raise PermissionError(f"Cannot write LA_RA rings to: {paths.surf_dir}") from e
            except Exception as e:
                raise RuntimeError(f"LA_RA ring extraction failed: {e}") from e

            if args.closed_surface:
                # Generate volumetric mesh from combined wall
                combined_wall_path = paths.initial_mesh_base.with_name(
                    f"{paths.initial_mesh_base.name}_{args.atrium}.vtk")
                generator.generate_mesh(input_surface_path=str(combined_wall_path))

                volumetric_mesh_path_vtk = str(
                    paths.closed_surface_vol_mesh.with_suffix('.vtk'))  # Output of generate_mesh

                logger.info(f"Surface ID generation for LA volumetric mesh: {volumetric_mesh_path_vtk}")
                generator.generate_surf_id(
                    volumetric_mesh_path=volumetric_mesh_path_vtk,
                    atrium=args.atrium,
                    resampled=args.resample_input
                )

                # The active mesh for fiber generation is now the volumetric one.
                paths._update_stage(stage_name='volumetric', base_path=str(paths.closed_surface_vol_mesh))

                # This logic for mapping IDs from a resampled surf dir to the new vol surf dir is preserved.
                resampled_suffix_for_map = "_res" if args.resample_input else ""
                old_surf_dir = paths.active_mesh_base.with_name(
                    f"{paths.closed_surface_epi_mesh.name}{resampled_suffix_for_map}_surf")
                new_surf_dir = paths.surf_dir  # The surf_dir for the volumetric mesh

                la_main.run(
                    ["--mesh", str(paths.active_mesh_base),
                     "--np", str(n_cpu),
                     "--mesh_type", "vol",
                     "--ofmt", args.ofmt,
                     "--debug", str(args.debug),
                     "--overwrite-behaviour",
                     "append"]
                )

            else:
                la_main.run(
                    ["--mesh", str(paths.active_mesh_base),
                     "--np", str(n_cpu),
                     "--ofmt", args.ofmt,
                     "--debug", str(args.debug),
                     "--overwrite-behaviour",
                     "append"]
                )

                scale_val_la = 1000 * float(args.scale)
                input_mesh_carp_txt_LA = str(paths.final_bilayer_mesh('').with_suffix(''))
                output_mesh_carp_txt_um_LA = f"{input_mesh_carp_txt_LA}_um"

                cmd1_la = (f"meshtool convert "
                           f"-imsh={input_mesh_carp_txt_LA} "
                           f"-ifmt=carp_txt "
                           f"-omsh={output_mesh_carp_txt_um_LA} "
                           f"-ofmt=carp_txt "
                           f"-scale={scale_val_la}")

                cmd2_la = (f"meshtool convert "
                           f"-imsh={output_mesh_carp_txt_um_LA} "
                           f"-ifmt=carp_txt "
                           f"-omsh={output_mesh_carp_txt_um_LA} "
                           f"-ofmt=vtk")

                os.system(cmd1_la)
                os.system(cmd2_la)

        elif args.atrium == "RA":
            try:
                if args.closed_surface:
                    generator.extract_rings_top_epi_endo(
                        surface_mesh_path=str(paths.active_mesh_base),
                        output_dir=str(paths.surf_dir)
                    )
                else:
                    generator.extract_rings(
                        surface_mesh_path=str(paths.active_mesh_base),
                        output_dir=str(paths.surf_dir)
                    )
            except Exception as e:
                raise RuntimeError(f"RA ring extraction failed: {e}") from e

            if args.closed_surface:
                combined_wall_path = paths.initial_mesh_base.with_name(
                    f"{paths.initial_mesh_base.name}_{args.atrium}.vtk")
                generator.generate_mesh(input_surface_path=str(combined_wall_path))

                volumetric_mesh_path_vtk = str(paths.closed_surface_vol_mesh.with_suffix('.vtk'))
                generator.generate_surf_id(
                    volumetric_mesh_path=volumetric_mesh_path_vtk,
                    atrium=args.atrium,
                    resampled=False  # `resampled` is always False for RA in original code
                )

                paths._update_stage(stage_name='volumetric', base_path=str(paths.closed_surface_vol_mesh))

                ra_main.run(
                    ["--mesh", str(paths.active_mesh_base),
                     "--add_bridges", str(args.add_bridges),
                     "--np", str(n_cpu),
                     "--mesh_type", "vol",
                     "--ofmt", args.ofmt,
                     "--debug", str(args.debug),
                     "--overwrite-behaviour", "append"]
                )
            else:  # RA, not closed_surface
                ra_main.run(
                    ["--mesh", str(paths.active_mesh_base),
                     "--add_bridges", str(args.add_bridges),
                     "--np", str(n_cpu),
                     "--ofmt", args.ofmt,
                     "--debug", str(args.debug),
                     "--overwrite-behaviour", "append"]
                )

        else:
            raise ValueError(f"Unknown atrium type: {args.atrium}")

    except Exception as e:
        raise RuntimeError(f"Labeling and fiber generation failed: {e}") from e


def _run_fiber_generation(paths: WorkflowPaths, generator: AtrialBoundaryGenerator, args: Any, n_cpu: int) -> None:
    """
    Orchestrates the non-SSM fiber generation workflow by calling modular sub-steps.

    :param paths: WorkflowPaths object tracking mesh file paths for each stage
    :param generator: AtrialBoundaryGenerator instance for ring extraction and labeling
    :param args: Command-line arguments or config with flags and parameters
    :param n_cpu: Number of CPU cores to use for parallel fiber generation
    :return: None
    """
    # Step 1: Resample the surface if requested by the user.
    _resample_mesh_if_needed(args, paths)

    # Step 2: Load the apex IDs for the current mesh (which may have been resampled).
    _update_generator_with_apex_ids(paths, generator)

    # Step 3: Run the final labeling, ring extraction, and external fiber scripts.
    _execute_labeling_and_fiber_generation(args, paths, generator, n_cpu)


def _plot_debug_results(paths: WorkflowPaths, args) -> None:
    """
    Handle final debug plotting of the resulting mesh with fibers.

    :param paths: WorkflowPaths tracking file paths for each stage
    :param args:  Command-line arguments including flags and formats
    :return:      None
    """
    no_plot_flag = getattr(args, 'no_plot', False)
    if no_plot_flag:
        logger.info("Plotting disabled (--no-plot flag set)")
        return

    # Determine if the final active mesh was a volumetric one.
    is_volumetric_plot = "_vol" in paths.active_mesh_base.name

    # The `paths` methods will correctly build the final file path based on the active stage
    # and will automatically handle the special subdirectory logic for the LA_RA case.
    try:
        if is_volumetric_plot:
            path_to_plot_file = paths.final_volumetric_mesh(args.ofmt)
        else:
            # In LA_RA case, fibers for RA part were in result_RA, and args.atrium was LA_RA for path construction
            path_to_plot_file = paths.final_bilayer_mesh(args.ofmt)
    except Exception as e:
        logger.error(f"Failed to determine plot file path: {e}")
        return

    if not path_to_plot_file.exists():
        logger.error(f"Cannot plot. File not found: {path_to_plot_file}")
        # Exit the function cleanly if the expected output file doesn't exist
        return

    logger.info(f"Debug plotting... Reading file: {path_to_plot_file}")

    # Load the mesh data
    try:
        bil = pv.read(path_to_plot_file)
    except Exception as e:
        logger.error(f"Failed to read mesh file {path_to_plot_file}: {e}")
        return

    # Process element tags for visualization
    scalar_viz_key = None
    tag_data_array = None
    try:
        # Find element tag data in either point or cell data
        if 'elemTag' in bil.point_data:
            tag_data_array = bil.point_data['elemTag']
        elif 'elemTag' in bil.cell_data:
            bil = bil.cell_data_to_point_data(pass_cell_data=True)
            if 'elemTag' in bil.point_data:
                tag_data_array = bil.point_data['elemTag']

        if tag_data_array is not None:
            # Process tags for visualization
            processed_tags_for_viz = tag_data_array.copy()

            # Apply tag processing rules
            processed_tags_for_viz[processed_tags_for_viz > 99] = 0
            processed_tags_for_viz[processed_tags_for_viz > 80] = 20
            processed_tags_for_viz[processed_tags_for_viz > 10] -= 10
            processed_tags_for_viz[processed_tags_for_viz > 50] -= 50

            bil.point_data['elemTag_visualized'] = processed_tags_for_viz
            scalar_viz_key = 'elemTag_visualized'
        else:
            logger.warning("'elemTag' not found in mesh for plotting.")

    except Exception as e:
        logger.error(f"Failed to process element tags: {e}")
        return

    # Create the plotter
    try:
        p = pv.Plotter(notebook=False, off_screen=no_plot_flag)

        if not args.closed_surface:
            # Add fiber glyphs if fiber data exists
            if 'fiber' in bil.point_data:
                try:
                    geom = pv.Line()

                    if scalar_viz_key and scalar_viz_key in bil.point_data:
                        scale_glyph_by = scalar_viz_key
                    else:
                        scale_glyph_by = None

                    fibers = bil.glyph(orient="fiber", factor=0.5, geom=geom, scale=scale_glyph_by)
                    p.add_mesh(
                        fibers,
                        show_scalar_bar=False,
                        cmap='tab20',
                        line_width=10,
                        render_lines_as_tubes=True
                    )

                except Exception as e_glyph:
                    logger.warning(f"Could not create fiber glyphs: {e_glyph}")

            else:
                logger.warning("'fiber' data not found for glyphing.")

            # Add the main mesh
            p.add_mesh(bil, scalars=scalar_viz_key, show_scalar_bar=False, cmap='tab20')
        else:
            # For closed surface, just add the main mesh
            p.add_mesh(bil, scalars=scalar_viz_key, show_scalar_bar=False, cmap='tab20')

        # Interactive display only (NO SCREENSHOT in regular mode)
        logger.info("Opening interactive plot window (close it to continue)...")

        try:
            # Use interactive=True to ensure the window blocks until closed
            p.show(interactive=True, auto_close=False)
            logger.info("Interactive plot window closed.")

        except Exception as show_err:

            logger.error(f"Interactive show failed: {show_err}")
            logger.error("This usually means X11 display is not configured in your Docker container.")
            logger.error(
                "Make sure you have X11 forwarding enabled: docker run -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix ...")


    except Exception as e:
        logger.exception(f"Error during debug plotting: {e}")
        traceback.print_exc()


def _capture_test_data(paths: WorkflowPaths, args) -> None:
    """
    Automatically save test data for regression testing.
    Copies results, input mesh, and coordinate files to test directories.

    Controlled by OVERWRITE_TEST_DATA constant at top of file.
    """
    if not getattr(args, 'save_test_data', False):
        return

    import shutil

    # Define test directories
    test_data_dir = Path("tests/test_data")
    good_results_dir = Path("tests/good_results")

    # Create directories if they don't exist
    test_data_dir.mkdir(parents=True, exist_ok=True)
    good_results_dir.mkdir(parents=True, exist_ok=True)

    # Extract input mesh basename for naming CSVs
    input_mesh_basename = paths.initial_mesh.stem  # e.g., "LA_MRI"
    input_mesh_dir = paths.initial_mesh.parent

    # Track what was captured
    captured_files = []
    skipped_files = []

    # 1. Copy input mesh to test_data
    test_mesh_dest = test_data_dir / paths.initial_mesh.name
    if test_mesh_dest.exists() and not OVERWRITE_TEST_DATA:
        skipped_files.append(f"Input mesh (already exists): {test_mesh_dest}")
    else:
        shutil.copy2(paths.initial_mesh, test_mesh_dest)
        captured_files.append(f"Input mesh: {test_mesh_dest}")

    # 2. Copy apex coordinates if they exist
    apex_csv_source = input_mesh_dir / f"{input_mesh_basename}_apexes.csv"
    if apex_csv_source.exists():
        apex_csv_dest = test_data_dir / f"{input_mesh_basename}_apexes.csv"
        if apex_csv_dest.exists() and not OVERWRITE_TEST_DATA:
            skipped_files.append(f"Apex coords (already exists): {apex_csv_dest}")
        else:
            shutil.copy2(apex_csv_source, apex_csv_dest)
            captured_files.append(f"Apex coords: {apex_csv_dest}")
    else:
        logger.warning(f"Apex CSV not found at {apex_csv_source}")

    # 3. Copy orifice coordinates if they exist
    orifice_csv_source = input_mesh_dir / f"{input_mesh_basename}_orifices.csv"
    if orifice_csv_source.exists():
        orifice_csv_dest = test_data_dir / f"{input_mesh_basename}_orifices.csv"
        if orifice_csv_dest.exists() and not OVERWRITE_TEST_DATA:
            skipped_files.append(f"Orifice coords (already exists): {orifice_csv_dest}")
        else:
            shutil.copy2(orifice_csv_source, orifice_csv_dest)
            captured_files.append(f"Orifice coords: {orifice_csv_dest}")
    else:
        logger.warning(f"Orifice CSV not found at {orifice_csv_source}")

    # 4. Copy output results to good_results
    if paths.surf_dir.exists():
        results_dest = good_results_dir / paths.surf_dir.name
        if results_dest.exists():
            if OVERWRITE_TEST_DATA:
                shutil.rmtree(results_dest)
                shutil.copytree(paths.surf_dir, results_dest)
                captured_files.append(f"Results: {results_dest}")
            else:
                skipped_files.append(f"Results (already exists): {results_dest}")
        else:
            shutil.copytree(paths.surf_dir, results_dest)
            captured_files.append(f"Results: {results_dest}")
    else:
        logger.warning(f"Output surf directory not found: {paths.surf_dir}")

    # Print summary

    logger.info("CAPTURED FILES:")
    for item in captured_files:
        logger.info(f"  • {item}")

    if skipped_files:
        logger.info(f"SKIPPED (OVERWRITE_TEST_DATA={OVERWRITE_TEST_DATA}):")
        for item in skipped_files:
            logger.info(f"  • {item}")


def AugmentA(args):
    try:
        logger.info("--- Initializing Pipeline ---")
        paths, generator = _setup(args)
        paths.log_current_stage()

        logger.info("--- Preparing Surface ---")
        apex_id = _prepare_surface(paths=paths, generator=generator, args=args)
        paths.log_current_stage()

        if args.SSM_fitting and not args.closed_surface:
            logger.info("--- Running SSM Fitting ---")
            _run_ssm_fitting(paths=paths, generator=generator, args=args, apex_id_for_resampling=apex_id)
            paths.log_current_stage()
        elif not args.SSM_fitting:
            logger.info("--- Running Fiber Generation ---")
            _run_fiber_generation(paths, generator, args, n_cpu)
            paths.log_current_stage()

        if args.debug:
            logger.info("--- Plotting Debug Results ---")
            _plot_debug_results(paths, args)

        _capture_test_data(paths, args)

        logger.info("--- Pipeline Finished ---")

    except Exception as e:

        logger.exception("FATAL ERROR: Pipeline failed with full traceback")
        logger.error(f"Error summary: {type(e).__name__}: {e}")
        tr = traceback.extract_tb(e.__traceback__)

        if tr:
            logger.error(f"FATAL ERROR: Pipeline failed: {e} in {tr[-1].name} at line {tr[-1].lineno}")

        sys.exit(1)
