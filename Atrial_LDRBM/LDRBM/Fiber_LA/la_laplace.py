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

from vtk_openCARP_methods_ibt.vtk_methods.exporting import vtk_xml_unstructured_grid_writer, vtk_polydata_writer

PARFILE_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'Parfiles')

from Atrial_LDRBM.LDRBM.laplace_solution import read_laplace_solution
from Atrial_LDRBM.LDRBM.laplace_solve import solve_laplace
from Atrial_LDRBM.LDRBM.Fiber_LA.la_calculate_gradient import la_calculate_gradient
from vtk.numpy_interface import dataset_adapter as dsa
try:
    from augmentaupgrade.logging_setup import logger
except ImportError:
    from logging_setup import logger


def _solve_la_laplace(args, job, par_name, solution_name, boundary_names):
    solve_laplace(job, os.path.join(PARFILE_DIR, f'{par_name}.par'), f'{args.mesh}_surf', 'LA', solution_name,
                  boundary_names)


def la_laplace(args, job, model):
    if args.mesh_type == 'vol':
        _solve_la_laplace(args, job, 'la_lps_phi', 'Lp_phi', ['ENDO', 'EPI'])

    _solve_la_laplace(args, job, 'la_lps_ab', 'Lp_ab', ['LPV', 'RPV', 'MV', 'LAA'])
    _solve_la_laplace(args, job, 'la_lps_v', 'Lp_v', ['LPV', 'RPV'])
    _solve_la_laplace(args, job, 'la_lps_r', 'Lp_r', ['LPV', 'RPV', 'LAA', 'MV'])
    _solve_la_laplace(args, job, 'la_lps_r2', 'Lp_r2', ['LPV', 'RPV', 'MV'])

    """
    generate .vtu files that contain the result of laplace solution as point/cell data
    """

    meshNew = dsa.WrapDataObject(model)

    name_list = ['r', 'r2', 'v', 'ab']
    if args.mesh_type == 'vol':
        name_list = ['phi', 'r', 'r2', 'v', 'ab']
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
            vtk_xml_unstructured_grid_writer(simid + "/LA_with_laplace.vtu", meshNew.VTKObject)
        else:
            vtk_polydata_writer(simid + "/LA_with_laplace.vtp", meshNew.VTKObject, store_xml=True)

    """
    calculate the gradient
    """
    output = la_calculate_gradient(args, meshNew.VTKObject, job)

    return output


def laplace_0_1(args, job, model, name1, name2, outname):
    if name1 == "4":
        _solve_la_laplace(args, job, 'la_lps_phi_0_1_4', 'Lp_ab', ['LSPV', 'LIPV', 'RSPV', 'RIPV'])
    else:
        _solve_la_laplace(args, job, 'la_lps_phi', 'Lp_ab', [name1, name2])

    meshNew = dsa.WrapDataObject(model)
    data = read_laplace_solution(job.ID + "/Lp_ab", model.GetNumberOfPoints())
    meshNew.PointData.append(data, outname)

    if args.debug == 1:
        # write
        simid = job.ID + "/Laplace_Result"
        try:
            os.makedirs(simid)
        except OSError:
            logger.info(f"Creation of the directory {simid} failed")
        else:
            logger.info(f"Successfully created the directory {simid} ")

        vtk_xml_unstructured_grid_writer(simid + "/LA_with_laplace.vtu", meshNew.VTKObject)
    return meshNew.VTKObject
