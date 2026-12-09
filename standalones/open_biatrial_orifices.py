"""
Open the orifices of a closed biatrial surface (LA and RA as two separate closed surfaces).

The single-atrium orifice openers only handle one atrium at a time, so the biatrial surface is split
into its LA and RA parts, each part is opened on its own, and the opened parts are merged again.
"""
import os
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd
import pyvista as pv

from standalones.open_orifices_manually import ORIFICE_FILE_SUFFIX

try:
    from augmentaupgrade.logging_setup import logger
except ImportError:
    from logging_setup import logger

ATRIA = ("LA", "RA")
APPENDAGE_OF_ATRIUM = {"LA": "LAA", "RA": "RAA"}
BIATRIAL_PART_COUNT = 2
BIATRIAL_CUT_FILENAME = "LA_RA_cutted.vtk"
# Name the manual opener gives the picked orifice centres of a part mesh: <part basename>_orifices.csv
PART_ORIFICE_FILE_SUFFIX = ORIFICE_FILE_SUFFIX
ORIFICE_NAME_COLUMN = "orifice_name"

Coordinate = Tuple[float, float, float]
SingleAtriumOpener = Callable[[str, str], Tuple[str, int]]


def open_biatrial_orifices(meshpath: str,
                           apex_coordinates: Dict[str, Coordinate],
                           open_single_atrium: SingleAtriumOpener) -> Tuple[str, int]:
    """
    Split a closed biatrial surface into LA and RA, open each with ``open_single_atrium`` and merge the results.

    :param meshpath: Path to the closed biatrial surface
    :param apex_coordinates: Appendage apex coordinates keyed 'LAA' and 'RAA'; used to tell LA from RA
    :param open_single_atrium: Callable (part_meshpath, atrium) -> (cut_path, apex_id) opening one atrium
    :return: Path to the merged open biatrial surface and -1, as apex IDs refer to the parts, not the merged mesh
    """
    parts_dir = _parts_directory(meshpath)
    part_paths = split_atria(meshpath, apex_coordinates, parts_dir)

    cut_paths = []
    for atrium in ATRIA:
        logger.info(f"Opening orifices of the {atrium} part: {part_paths[atrium]}")
        cut_path, _ = open_single_atrium(part_paths[atrium], atrium)
        cut_paths.append(cut_path)

    merged_path = os.path.join(os.path.dirname(meshpath), BIATRIAL_CUT_FILENAME)
    _merge_surfaces(cut_paths).save(merged_path)
    logger.info(f"Saved open biatrial surface to: {merged_path}")
    return merged_path, -1


def split_atria(meshpath: str, apex_coordinates: Dict[str, Coordinate], output_dir: str) -> Dict[str, str]:
    """
    Split a biatrial surface into its LA and RA parts and save each as '<output_dir>/<atrium>.vtk'.

    :return: Mapping of 'LA' and 'RA' to the saved part paths
    """
    missing = [APPENDAGE_OF_ATRIUM[atrium] for atrium in ATRIA if APPENDAGE_OF_ATRIUM[atrium] not in apex_coordinates]
    if missing:
        raise ValueError(f"Appendage apex coordinates required to tell LA from RA; missing: {missing}")

    parts = _split_into_parts(pv.read(meshpath))
    part_index_of_atrium = {atrium: _closest_part_index(parts, apex_coordinates[APPENDAGE_OF_ATRIUM[atrium]])
                            for atrium in ATRIA}
    if part_index_of_atrium["LA"] == part_index_of_atrium["RA"]:
        raise ValueError("LAA and RAA apexes lie on the same surface part; check the apex coordinates.")

    os.makedirs(output_dir, exist_ok=True)
    part_paths = {}
    for atrium, part_index in part_index_of_atrium.items():
        part_paths[atrium] = os.path.join(output_dir, f"{atrium}.vtk")
        parts[part_index].save(part_paths[atrium])
    return part_paths


def merge_part_orifice_files(meshpath: str, output_path: str) -> None:
    """
    Combine the orifice centres picked on the LA and RA parts into one orifice file for the biatrial mesh,
    so later runs can pass it as orifice file instead of picking again. Does nothing if no part was picked.

    Centres already in the output file are kept unless a part file has the same orifice, so an atrium whose part
    file is missing (its centres came from the output file) is not dropped.
    """
    part_files = [part_orifice_file(meshpath, atrium) for atrium in ATRIA]
    picked_files = [path for path in part_files if os.path.isfile(path)]
    if not picked_files:
        return
    previous_files = [output_path] if os.path.isfile(output_path) else []
    merged = pd.concat([pd.read_csv(path) for path in previous_files + picked_files])
    merged.drop_duplicates(subset=ORIFICE_NAME_COLUMN, keep="last").to_csv(output_path, index=False)
    logger.info(f"Saved biatrial orifice coordinates to: {output_path}")


def part_orifice_file(meshpath: str, atrium: str) -> str:
    """Orifice file the manual opener writes for one atrium part of a biatrial mesh."""
    return os.path.join(_parts_directory(meshpath), f"{atrium}{PART_ORIFICE_FILE_SUFFIX}")


def _parts_directory(meshpath: str) -> str:
    mesh_base = os.path.splitext(meshpath)[0]
    return f"{mesh_base}_atria"


def _split_into_parts(mesh: pv.PolyData) -> list:
    parts = [body.extract_surface() for body in mesh.split_bodies()]
    if len(parts) != BIATRIAL_PART_COUNT:
        raise ValueError(
            f"Expected a biatrial surface with {BIATRIAL_PART_COUNT} separate parts (LA and RA), "
            f"found {len(parts)}."
        )
    return parts


def _closest_part_index(parts: list, coordinate: Coordinate) -> int:
    distances = [np.linalg.norm(part.points - np.asarray(coordinate), axis=1).min() for part in parts]
    return int(np.argmin(distances))


def _merge_surfaces(paths: list) -> pv.PolyData:
    surfaces = [pv.read(path) for path in paths]
    return pv.merge(surfaces).extract_surface()
