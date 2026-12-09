#!/usr/bin/env python3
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
import argparse
import os

import numpy as np
import pandas as pd
import pymeshfix
import pymeshlab
import pyvista as pv
import vtk
from scipy.spatial import cKDTree

from Atrial_LDRBM.LDRBM.Fiber_RA.Methods_RA import find_elements_around_path_within_radius
from vtk_openCARP_methods_ibt.AugmentA_methods.point_selection import pick_point_with_preselection, pick_point
from vtk_openCARP_methods_ibt.vtk_methods.converters import vtk_to_numpy
from vtk_openCARP_methods_ibt.vtk_methods.exporting import vtk_obj_writer
from vtk_openCARP_methods_ibt.vtk_methods.filters import apply_vtk_geom_filter, clean_polydata, get_cells_with_ids, \
    get_feature_edges, vtk_append
from vtk_openCARP_methods_ibt.vtk_methods.init_objects import init_connectivity_filter, ExtractionModes

try:
    from augmentaupgrade.logging_setup import logger, set_log_file
except ImportError:
    from logging_setup import logger, set_log_file
pv.set_plot_theme('dark')
vtk_version = vtk.vtkVersion.GetVTKSourceVersion().split()[-1].split('.')[0]

BIATRIAL_CHAMBER_COUNT = 2
# Cells within this distance (mm, before scaling) of an original orifice boundary are taken as filled in by MeshFix
ORIFICE_REOPENING_RADIUS = 0.5


def parser():
    parser = argparse.ArgumentParser(description='Generate boundaries.')
    parser.add_argument('--mesh',
                        type=str,
                        default="",
                        help='path to meshname')
    parser.add_argument('--scale',
                        type=int,
                        default=1,
                        help='normal unit is mm, set scaling factor if different')
    parser.add_argument('--size',
                        type=float,
                        default=30,
                        help='patch radius in mesh units for curvature estimation')
    parser.add_argument('--target_mesh_resolution',
                        type=float,
                        default=0.4,
                        help='target mesh resolution in mm')
    parser.add_argument('--find_apex_with_curv',
                        type=int,
                        default=0,
                        help='set to 1 to predict location of the appendage apex using max curvature, else pick manually')

    return parser


def resample_surf_mesh(meshname, target_mesh_resolution=0.4, find_apex_with_curv=0, scale=1, size=30, apex_id=-1,
                       atrium='LA', ra_apex_id=-1):
    """
    Resample a surface mesh to the target resolution and map the appendage apexes onto the resampled mesh.

    apex_id is the LAA apex for 'LA' and 'LA_RA' and the RAA apex for 'RA'; ra_apex_id is the RAA apex for 'LA_RA'.
    An apex ID of -1 means the apex is picked interactively.
    """
    import random
    import numpy as np
    random.seed(42)
    np.random.seed(42)

    try:
        vtk.vtkRandomSequence.SetGlobalSeed(42)
    except:
        pass

    mesh_data = dict()

    ms = pymeshlab.MeshSet()

    ms.load_new_mesh(f'{meshname}.obj')
    # ms.apply_filter('turn_into_a_pure_triangular_mesh')  # if polygonal mesh
    # ms.save_current_mesh('{}.obj'.format(meshname))

    ms.compute_selection_by_self_intersections_per_face()

    m = ms.current_mesh()

    if apex_id > -1:
        apex = m.vertex_matrix()[apex_id, :]
    ra_apex = m.vertex_matrix()[ra_apex_id, :] if ra_apex_id > -1 else None

    self_intersecting_faces = m.selected_face_number()

    if self_intersecting_faces:
        mesh_data["vol"] = [repair_self_intersections(meshname, atrium, scale)]

        ms = pymeshlab.MeshSet()

        ms.load_new_mesh(f'{meshname}_cleaned.obj')

    else:

        ms = pymeshlab.MeshSet()

        ms.load_new_mesh(f'{meshname}.obj')

    # compute the geometric measures of the current mesh
    # and save the results in the out_dict dictionary
    out_dict = ms.get_geometric_measures()

    tgt_edge_length = (target_mesh_resolution * scale) + 0.1

    out_dict = resample_mesh_set(ms, out_dict, scale, target_mesh_resolution, tgt_edge_length)

    #second run of resampling to be smoother for laplacian generation
    tgt_edge_length = tgt_edge_length - 0.1
    out_dict = resample_mesh_set(ms, out_dict, scale, target_mesh_resolution, tgt_edge_length)

    mesh_data["avg_edge_length"] = [out_dict['avg_edge_length']]
    mesh_data["surf"] = [out_dict['surface_area']]

    # Better to save as .ply
    ms.save_current_mesh(f'{meshname}_res.ply', save_vertex_color=False, save_vertex_normal=False,
                         save_face_color=False, save_wedge_texcoord=False, save_wedge_normal=False)
    meshin = pv.read(f'{meshname}_res.ply')

    if find_apex_with_curv and apex_id == -1:
        if self_intersecting_faces:
            os.system(f"meshtool query curvature -msh={meshname}_cleaned.obj -size={size * scale}")
            curv = np.loadtxt(f'{meshname}_cleaned.curv.dat')
            mesh_curv = pv.read(f'{meshname}_cleaned.obj')
        else:
            os.system(f"meshtool query curvature -msh={meshname}.obj -size={size * scale}")
            curv = np.loadtxt(f'{meshname}.curv.dat')
            mesh_curv = pv.read(f'{meshname}.obj')

        apex = mesh_curv.points[np.argmax(curv), :]
        s_atrium = "LA" if atrium == "LA_RA" else atrium
        apex = pick_point_with_preselection(meshin, f"{s_atrium} appendage apex", apex)
        logger.info(f"Apex coordinates: {apex}")


    elif find_apex_with_curv == 0 and apex_id == -1:
        s_atrium = "LA" if atrium == "LA_RA" else atrium
        apex = pick_point(meshin, f"{s_atrium} appendage apex")
        logger.info(f"Apex coordinates: {apex}")


    tree = cKDTree(meshin.points.astype(np.double))
    dist, apex_id = tree.query(apex)

    if atrium == 'LA_RA':
        mesh_data["LAA_id"] = [apex_id]  # change accordingly
    else:
        mesh_data[f"{atrium}A_id"] = [apex_id]  # change accordingly

    if atrium == 'LA_RA':
        atrium = 'RA'

        apex = ra_apex if ra_apex is not None else pick_point(meshin, "RA appendage apex")
        logger.info(f"Apex coordinates: {apex}")


        tree = cKDTree(meshin.points.astype(np.double))
        dist, apex_id = tree.query(apex)

        mesh_data[f"{atrium}A_id"] = [apex_id]  # change accordingly

        reader = vtk.vtkPLYReader()
        reader.SetFileName(f'{meshname}_res.ply')
        reader.Update()

        Mass = vtk.vtkMassProperties()
        Mass.SetInputData(reader.GetOutput())
        Mass.Update()

        logger.info(f"Volume = {Mass.GetVolume()}")
        logger.info(f"Surface = {Mass.GetSurfaceArea()}")
        mesh_data["vol_bi"] = Mass.GetVolume()  # Biatrial volume

    fname = f'{meshname}_res_mesh_data.csv'
    df = pd.DataFrame(mesh_data)
    df.to_csv(fname, float_format="%.2f", index=False)



def repair_self_intersections(meshname, atrium, scale) -> float:
    """
    Repair holes and self-intersections of <meshname>.obj and write the reopened result to <meshname>_cleaned.obj.
    MeshFix keeps only the largest component, so each chamber is repaired on its own; otherwise a biatrial mesh
    would lose its smaller atrium.

    :return: Total volume of the repaired, closed chambers
    """
    chamber_count = BIATRIAL_CHAMBER_COUNT if atrium == "LA_RA" else 1
    chambers = _largest_components(pv.read(f'{meshname}.obj'), chamber_count)
    closed_chambers = [_close_and_repair(chamber) for chamber in chambers]
    reopened_chambers = [_reopen_orifices(closed, _boundary_points(chamber), scale)
                         for chamber, closed in zip(chambers, closed_chambers)]

    vtk_obj_writer(f'{meshname}_cleaned.obj', clean_polydata(apply_vtk_geom_filter(vtk_append(reopened_chambers))))
    return sum(closed.volume for closed in closed_chambers)


def _largest_components(mesh: pv.PolyData, count: int) -> list:
    region_count = mesh.connectivity('all')['RegionId'].max() + 1
    if region_count < count:
        raise ValueError(f"Expected {count} separate chambers but the mesh has {region_count} connected components")
    # Regions are numbered by descending size
    return [mesh.connectivity('specified', region_ids=[region_id]) for region_id in range(count)]


def _close_and_repair(chamber: pv.PolyData) -> pv.PolyData:
    """Fill the orifices and remove self-intersections; MeshFix drops all but the largest component."""
    meshfix = pymeshfix.MeshFix(chamber)
    meshfix.repair()
    logger.info(f"Repaired chamber: volume = {meshfix.mesh.volume}, surface = {meshfix.mesh.area}")
    return meshfix.mesh


def _boundary_points(mesh: vtk.vtkPolyData) -> np.ndarray:
    boundary_edges = get_feature_edges(mesh, boundary_edges_on=True, feature_edges_on=False,
                                       manifold_edges_on=False, non_manifold_edges_on=False)
    return vtk_to_numpy(boundary_edges.GetPoints().GetData())


def _reopen_orifices(closed_chamber: vtk.vtkPolyData, boundary_pts: np.ndarray, scale) -> vtk.vtkPolyData:
    """Remove the cells MeshFix filled in, i.e. those near the original orifice boundaries."""
    filled_cell_ids = find_elements_around_path_within_radius(closed_chamber, boundary_pts,
                                                              ORIFICE_REOPENING_RADIUS * scale)
    kept_cell_ids = set(range(closed_chamber.GetNumberOfCells())) - filled_cell_ids
    reopened = apply_vtk_geom_filter(get_cells_with_ids(closed_chamber, kept_cell_ids))

    return init_connectivity_filter(clean_polydata(reopened), ExtractionModes.LARGEST_REGION).GetOutput()


def resample_mesh_set(mesh_set, out_dict, scale, target_mesh_resolution, tgt_edge_length):
    """
    Resample mesh based on the target mesh resolution
    :param mesh_set:
    :param out_dict: Dictonary which stores the avg_edge_length
    :param scale: Scale of the mesh
    :param target_mesh_resolution:
    :param tgt_edge_length:
    :return:
    """
    import random
    import numpy as np


    random.seed(42)
    np.random.seed(42)

    avg_edge_length = out_dict['avg_edge_length']
    loc_tgt_edge_length = target_mesh_resolution * scale
    it = 1
    logger.info(f"Current resolution: {avg_edge_length / scale} mm")
    logger.info(f"Target resolution: {tgt_edge_length / scale} mm")
    while avg_edge_length > tgt_edge_length * 1.05 or avg_edge_length < tgt_edge_length * 0.95 or it < 3:

        mesh_set.meshing_isotropic_explicit_remeshing(iterations=5, targetlen=pymeshlab.PureValue(loc_tgt_edge_length))
        if it == 1:
            mesh_set.apply_coord_laplacian_smoothing()
        out_dict = mesh_set.get_geometric_measures()

        avg_edge_length = out_dict['avg_edge_length']
        logger.info(f"Current resolution: {avg_edge_length / scale} mm")
        if avg_edge_length > tgt_edge_length * 1.05:
            loc_tgt_edge_length = tgt_edge_length * 0.95
            logger.info(f"New target resolution: {loc_tgt_edge_length / scale} mm")
        elif avg_edge_length < tgt_edge_length * 0.95:
            loc_tgt_edge_length = tgt_edge_length * 1.05
            logger.info(f"New target resolution: {loc_tgt_edge_length / scale} mm")
        else:
            break
        it += 1
    return out_dict


def run():
    args = parser().parse_args()
    resample_surf_mesh(args.mesh, args.target_mesh_resolution, args.find_apex_with_curv, args.scale, args.size)


if __name__ == '__main__':
    run()
