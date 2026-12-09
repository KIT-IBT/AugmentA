#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys
from typing import Any, Dict, Tuple, List, Optional, Union

import pymeshfix
import pyvista as pv
import vtk

from vtk_openCARP_methods_ibt.vtk_methods.exporting import vtk_polydata_writer
from vtk_openCARP_methods_ibt.vtk_methods.finder import find_closest_point
from vtk_openCARP_methods_ibt.vtk_methods.helper_methods import cut_mesh_with_radius
from vtk_openCARP_methods_ibt.vtk_methods.mapper import point_array_mapper
from vtk_openCARP_methods_ibt.vtk_methods.reader import smart_reader
from vtk_openCARP_methods_ibt.AugmentA_methods.vtk_operations import extract_largest_region

from standalones.previous_picks import Coordinate, pick_point_keeping_previous

try:
    from augmentaupgrade.logging_setup import logger, set_log_file
except ImportError:
    from logging_setup import logger, set_log_file

# Use dark theme for PyVista plots
pv.set_plot_theme("dark")

ORIFICE_FILE_SUFFIX = "_orifices.csv"


def _save_orifice_coordinates(coords_list, output_path):
    """
    Save picked coordinates to CSV for future automated use.

    Args:
        coords_list: List of coordinate dictionaries with keys: orifice_name, x, y, z
        output_path: Path where CSV file will be saved
    """
    import csv

    try:
        with open(output_path, 'w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=['orifice_name', 'x', 'y', 'z'])
            writer.writeheader()

            for coord in coords_list:
                writer.writerow(coord)


        logger.info(f"Saved orifice coordinates to: {output_path}")


    except Exception as e:
        logger.warning(f"Could not save orifice coordinates to {output_path}: {e}")



def _load_orifice_coordinates(filepath: str) -> dict:
    """
    Load orifice coordinates from CSV file.

    Args:
        filepath: Path to the CSV file containing orifice coordinates

    Returns:
        Dictionary mapping orifice names to (x, y, z) coordinates
    """
    import pandas as pd

    if not os.path.exists(filepath):
        logger.warning(f"Orifice file {filepath} does not exist")
        return {}

    try:
        if os.path.getsize(filepath) == 0:
            logger.warning(f"Orifice file {filepath} is empty")
            return {}

        df = pd.read_csv(filepath)

        # Check if required columns exist
        required_cols = ['orifice_name', 'x', 'y', 'z']
        if not all(col in df.columns for col in required_cols):
            logger.warning(f"Orifice file {filepath} missing required columns: {required_cols}")
            return {}

        if df.empty:
            logger.warning(f"Orifice file {filepath} has no data rows")
            return {}

    except pd.errors.EmptyDataError:
        logger.warning(f"Orifice file {filepath} has no columns to parse (likely empty or malformed)")
        return {}
    except pd.errors.ParserError:
        logger.warning(f"Orifice file {filepath} contains malformed data")
        return {}
    except Exception as error:
        logger.warning(f"Could not read orifice file {filepath}: {error}")
        return {}

    coords = {}
    for _, row in df.iterrows():
        coords[row['orifice_name']] = (row['x'], row['y'], row['z'])

    return coords


def orifice_file_of_mesh(meshpath: str) -> str:
    """Path of the orifice centres picked on a mesh: '<mesh dir>/<mesh basename>_orifices.csv'."""
    return f"{os.path.splitext(meshpath)[0]}{ORIFICE_FILE_SUFFIX}"


def _stored_orifice_centres(orifice_coordinates_file: Optional[str]) -> Dict[str, Coordinate]:
    if not orifice_coordinates_file or not os.path.exists(orifice_coordinates_file):
        return {}
    centres = _load_orifice_coordinates(orifice_coordinates_file)
    logger.info(f"Loaded {len(centres)} orifice coordinates from {orifice_coordinates_file}")
    return centres


def _orifice_centre(mesh_vtk, orifice_name: str, stored_centre: Optional[Coordinate],
                    confirm_stored_centre: bool) -> Coordinate:
    """Centre of one orifice: the stored one as is, or picked by the user with the stored one preselected."""
    if stored_centre is not None and not confirm_stored_centre:
        logger.info(f"Using stored coordinate for {orifice_name}: {stored_centre}")
        return stored_centre

    mesh_pv = pv.PolyData(mesh_vtk)
    if mesh_pv.n_points == 0:
        raise RuntimeError(f"Mesh empty before picking {orifice_name}")
    return pick_point_keeping_previous(mesh_pv, f"center of the {orifice_name}", stored_centre)


def _save_orifice_centres(centres: Dict[str, Coordinate], meshpath: str) -> None:
    orifice_csv_path = orifice_file_of_mesh(meshpath)
    rows = [{'orifice_name': name, 'x': float(centre[0]), 'y': float(centre[1]), 'z': float(centre[2])}
            for name, centre in centres.items()]
    _save_orifice_coordinates(rows, orifice_csv_path)

    logger.info(f"File: {orifice_csv_path}")
    for row in rows:
        logger.info(f"{row['orifice_name']}: ({row['x']:.6f}, {row['y']:.6f}, {row['z']:.6f})")
    logger.info("Note: If using --save-test-data=1, this data will be auto-copied to tests/test_data/")


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Cut veins manually')
    parser.add_argument('--orifice-file', type=str, default=None, help='CSV with saved orifice centers')
    parser.add_argument('--mesh', type=str, default="", help='path to mesh')
    parser.add_argument('--atrium', type=str, default="", help='write LA or RA')
    parser.add_argument('--min_cutting_radius', type=float, default=7.5, help='radius to cut veins/valves in mm')
    parser.add_argument('--max_cutting_radius', type=float, default=17.5, help='radius to cut veins/valves in mm')
    parser.add_argument('--scale', type=float, default=1.0, help='scaling factor (if mesh units != mm)')
    parser.add_argument('--MRI', type=int, default=0, help='set to 1 if the input is an MRI segmentation')
    parser.add_argument('--debug', type=int, default=0, help='debug flag')
    return parser


def _clean_mesh(meshpath: str, atrium: str) -> Tuple[str, str]:
    """
    Clean the mesh from holes and self-intersecting triangles.

    :param meshpath: Path to the input mesh file (must exist)
    :param atrium: 'LA' or 'RA', used to name output files
    :return: Tuple of:
             - Directory containing the original mesh
             - Path to the cleaned VTK file
    """
    if not isinstance(meshpath, str) or not meshpath:
        raise ValueError("meshpath must be a non-empty string.")
    if not isinstance(atrium, str) or not atrium:
        raise ValueError("atrium must be a non-empty string.")
    if not os.path.isfile(meshpath):
        raise FileNotFoundError(f"Mesh file not found: {meshpath}")

    # Directory of the input mesh and base for cleaned filenames
    mesh_dir = os.path.dirname(meshpath)
    clean_base = os.path.join(mesh_dir, f"{atrium}_clean")
    clean_path_vtk = clean_base + ".vtk"
    clean_path_obj = clean_base + ".obj"

    try:
        meshin = pv.read(meshpath)
    except Exception as error:
        raise RuntimeError(f"Failed to read mesh file {meshpath}: {error}")

    if meshin.n_points == 0 or meshin.n_cells == 0:
        raise ValueError("Loaded mesh is empty or invalid.")

    # Read and repair mesh
    try:
        meshfix = pymeshfix.MeshFix(meshin)
        meshfix.repair()
    except Exception as e:
        raise RuntimeError(f"Mesh repair failed: {e}")

    if meshfix.mesh.n_points == 0 or meshfix.mesh.n_cells == 0:
        raise RuntimeError("Repaired mesh is empty or invalid.")

    try:
        # Save the repaired mesh as VTK
        meshfix.mesh.save(clean_path_vtk)

        # Also save an OBJ version for compatibility
        pv.save_meshio(clean_path_obj, meshfix.mesh, "obj")
    except PermissionError:
        raise RuntimeError(f"Permission denied when saving cleaned mesh to {clean_path_vtk}")
    except Exception as e:
        raise RuntimeError(f"Failed to save cleaned mesh: {e}")

    return mesh_dir, clean_path_vtk  # Return path to VTK


def _map_mesh(meshpath: str, clean_path: str) -> Any:
    """
    Map point data from the original mesh to the cleaned mesh.

    :param meshpath:  Path to the original mesh (with data arrays)
    :param clean_path: Path to the cleaned mesh (to receive data arrays)
    :return: Cleaned mesh polydata with mapped point data
    """
    if not isinstance(meshpath, str) or not meshpath:
        raise ValueError("meshpath must be a non-empty string.")
    if not isinstance(clean_path, str) or not clean_path:
        raise ValueError("clean_path must be a non-empty string.")
    if not os.path.isfile(meshpath):
        raise FileNotFoundError(f"Original mesh file not found: {meshpath}")
    if not os.path.isfile(clean_path):
        raise FileNotFoundError(f"Cleaned mesh file not found: {clean_path}")

    logger.info(f"Mapping data from {meshpath} to {clean_path}")

    try:
        # Read both original and cleaned meshes
        mesh_with_data = smart_reader(meshpath)
        mesh_clean = smart_reader(clean_path)
    except Exception as e:
        raise RuntimeError(f"Failed to read mesh files: {e}")

    try:
        # Transfer all point data arrays from mesh_with_data to mesh_clean
        mapped_mesh = point_array_mapper(mesh_with_data, mesh_clean, "all")
        return mapped_mesh
    except Exception as e:
        raise RuntimeError(f"Data mapping failed: {e}")


def _get_orifices(atrium: str) -> List[str]:
    """
    Return the list of orifices for the given atrium.

    :param atrium: 'LA', 'RA', or 'LA_RA'
    :return: List of orifice names
    """
    if atrium == "LA":
        orifices = [
            "mitral valve",
            "left inferior pulmonary vein",
            "left superior pulmonary vein",
            "right inferior pulmonary vein",
            "right superior pulmonary vein"
        ]
    elif atrium == "RA" or atrium == "LA_RA":
        orifices = [
            "tricuspid valve",
            "inferior vena cava",
            "superior vena cava",
            "coronary sinus"
        ]
    else:
        raise ValueError(f"Unknown/Unsupported atrium type for orifices: {atrium}")

    return orifices


def open_orifices_manually(
        meshpath: str,
        atrium: str,
        MRI: Union[int, bool],
        scale: float = 1.0,
        size: float = 30,
        min_cutting_radius: float = 7.5,
        max_cutting_radius: float = 17.5,
        LAA: Union[str, int] = "",
        RAA: Union[str, int] = "",
        debug: int = 0,
        apex_coordinate: tuple = None,
        orifice_coordinates_file: str = None,
        confirm_stored_coordinates: bool = False
) -> Tuple[str, int]:
    """
    Open atrial orifices manually by cleaning the mesh, mapping data,
    letting user pick points, cutting holes, and identifying apex.

    :param meshpath: Path to the input mesh file
    :param atrium: 'LA', 'RA', or 'LA_RA'
    :param MRI: 1 if input is an MRI segmentation, else 0
    :param scale: Scaling factor if mesh units are not mm
    :param size: Compatibility placeholder (unused)
    :param min_cutting_radius: Radius for non-valve orifices in mm
    :param max_cutting_radius: Radius for valves in mm
    :param LAA: Placeholder for LAA apex ID (unused)
    :param RAA: Placeholder for RAA apex ID (unused)
    :param debug: Debug flag (0 or 1)
    :param orifice_coordinates_file: CSV with stored orifice centres; orifices missing in it are picked
    :param confirm_stored_coordinates: Show each stored centre preselected in a picking window instead of using it
        silently. Whenever a window was shown, all final centres are saved to '<mesh>_orifices.csv'.
    :return: Tuple of:
        - Path to the cut VTK file
        - Apex point ID on the cut mesh
    """
    if not isinstance(meshpath, str) or not meshpath:
        raise ValueError("mesh_path must be a non-empty string.")
    if not os.path.isfile(meshpath):
        raise FileNotFoundError(f"Mesh file not found: {meshpath}")
    if min_cutting_radius <= 0:
        raise ValueError(f"min_cutting_radius must be positive, got: {min_cutting_radius}")
    if max_cutting_radius <= 0:
        raise ValueError(f"max_cutting_radius must be positive, got: {min_cutting_radius}")
    if min_cutting_radius > max_cutting_radius:
        raise ValueError(f"min_cutting_radius ({min_cutting_radius}) cannot be greater than max_cutting_radius ({max_cutting_radius})")

    logger.info(f"\n--- Starting Manual Orifice Opening for {atrium} ---")

    # Clean the mesh and obtain the cleaned VTK file
    try:
        full_path, clean_path = _clean_mesh(meshpath, atrium)
    except Exception as e:
        raise RuntimeError(f"Mesh cleaning failed: {e}")

    # Map data from the original mesh onto the cleaned mesh
    try:
        mesh_mapped = _map_mesh(meshpath, clean_path)
    except Exception as e:
        raise RuntimeError(f"Mesh mapping failed: {e}")

    current_mesh_vtk = mesh_mapped

    # Process each orifice by user point picking and cutting
    try:
        orifices = _get_orifices(atrium)
    except Exception as e:
        raise RuntimeError(f"Orifice list error: {e}")

    stored_centres = _stored_orifice_centres(orifice_coordinates_file)
    any_window_shown = confirm_stored_coordinates or any(name not in stored_centres for name in orifices)
    final_centres = {}

    for r_idx, r_name in enumerate(orifices):
        logger.info(f"Processing orifice {r_idx + 1}/{len(orifices)}: {r_name}")
        try:
            picked_pt = _orifice_centre(current_mesh_vtk, r_name, stored_centres.get(r_name),
                                        confirm_stored_coordinates)
        except Exception as e:
            raise RuntimeError(f"Point picking failed for {r_name}: {e}")
        final_centres[r_name] = picked_pt

        # Determine radius based on orifice type
        if 'valve' in r_name.lower():
            selected_radius = max_cutting_radius
        else:
            selected_radius = min_cutting_radius
        logger.info(f"Cutting '{r_name}' with radius of {selected_radius} at {picked_pt}")

        # Cutting the hole
        try:
            current_mesh_vtk = cut_mesh_with_radius(current_mesh_vtk, picked_pt, selected_radius)
            if current_mesh_vtk is None or current_mesh_vtk.GetNumberOfPoints() == 0:
                raise RuntimeError("Mesh empty after cutting.")
        except Exception as e:
            raise RuntimeError(f"Cutting failed for {r_name}: {e}")

    # The complete set is saved, so a later run can confirm or reuse every centre, not just the newly picked ones
    if any_window_shown:
        _save_orifice_centres(final_centres, meshpath)

    try:
        model_final_vtk = extract_largest_region(current_mesh_vtk)
        if model_final_vtk is None or model_final_vtk.GetNumberOfPoints() == 0:
            raise RuntimeError("Mesh empty after extracting largest region.")
    except Exception as e:
        raise RuntimeError(f"Largest region extraction failed: {e}")

    # Define final output path
    cutted_path = os.path.join(full_path, f"{atrium}_cutted.vtk")
    logger.info(f"Saving final cut mesh to: {cutted_path}")
    try:
        vtk_polydata_writer(cutted_path, model_final_vtk)
    except Exception as e:
        raise RuntimeError(f"Failed to save cut mesh: {e}")

    return cutted_path, -1


def run_standalone():
    args = parser().parse_args()
    try:
        cut_mesh, final_apex_id = open_orifices_manually(
            args.mesh,
            args.atrium,
            args.MRI,
            args.scale,
            30,
            args.min_cutting_radius,
            args.max_cutting_radius,
            "",
            "",
            args.debug,
            orifice_coordinates_file = args.orifice_file
        )
        logger.info(f"Standalone run complete. Cut mesh: {cut_mesh}, Apex ID: {final_apex_id}")
    except Exception:
        logger.exception("Standalone execution failed")
        sys.exit(1)


if __name__ == '__main__':
    run_standalone()
