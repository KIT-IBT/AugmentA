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
import os

from Atrial_LDRBM.LDRBM.laplace_solution import read_laplace_solution
from Atrial_LDRBM.LDRBM.laplace_solve import solve_laplace
from vtk.numpy_interface import dataset_adapter as dsa

from Atrial_LDRBM.LDRBM.Fiber_RA.ra_calculate_gradient import ra_calculate_gradient
from vtk_openCARP_methods_ibt.vtk_methods.exporting import vtk_xml_unstructured_grid_writer, vtk_polydata_writer

try:
    from augmentaupgrade.logging_setup import logger
except ImportError:
    from logging_setup import logger

PARFILE_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'Parfiles')


def _solve_ra_laplace(args, job, par_name, solution_name, boundary_names):
    solve_laplace(job, os.path.join(PARFILE_DIR, f'{par_name}.par'), f'{args.mesh}_surf', 'RA', solution_name,
                  boundary_names)


def ra_laplace(args, job, model):
    if args.mesh_type == 'vol':
        _solve_ra_laplace(args, job, 'ra_lps_phi', 'Lp_phi', ['ENDO', 'EPI'])

    _solve_ra_laplace(args, job, 'ra_lps_ab', 'Lp_ab', ['SVC', 'IVC', 'TV_S', 'TV_F', 'RAA'])
    _solve_ra_laplace(args, job, 'ra_lps_v', 'Lp_v', ['SVC', 'RAA', 'IVC'])
    _solve_ra_laplace(args, job, 'ra_lps_phi', 'Lp_v2', ['IVC', 'RAA'])

    if args.mesh_type == 'vol':
        _solve_ra_laplace(args, job, 'ra_lps_r_vol', 'Lp_r', ['TOP_ENDO', 'TOP_EPI', 'TV_F', 'TV_S'])
    else:
        _solve_ra_laplace(args, job, 'ra_lps_r', 'Lp_r', ['TOP_ENDO', 'TV_F', 'TV_S'])

    _solve_ra_laplace(args, job, 'ra_lps_w', 'Lp_w', ['TV_S', 'TV_F'])

    """
    generate .vtu files that contain the result of laplace solution as point/cell data
    """
    meshNew = dsa.WrapDataObject(model)

    name_list = ['r', 'v', 'v2', 'ab', 'w']
    if args.mesh_type == 'vol':
        name_list = ['phi', 'r', 'v', 'v2', 'ab', 'w']
    for var in name_list:
        data = read_laplace_solution(job.ID + "/Lp_" + str(var), model.GetNumberOfPoints())
        # add the vtk array to model
        meshNew.PointData.append(data, "phie_" + str(var))

    if args.debug == 1:
        # write
        simid = job.ID + "/Laplace_Result"
        try:
            os.makedirs(simid)
        except OSError:
            logger.info(f"Creation of the directory {simid} failed")
        else:
            logger.info(f"Successfully created the directory {simid} ")
        if args.mesh_type == "vol":
            vtk_xml_unstructured_grid_writer(simid + "/RA_with_laplace.vtu", meshNew.VTKObject)
        else:
            vtk_polydata_writer(simid + "/RA_with_laplace.vtp", meshNew.VTKObject, store_xml=True)

    """
    calculate the gradient
    """
    output = ra_calculate_gradient(args, meshNew.VTKObject, job)

    return output
