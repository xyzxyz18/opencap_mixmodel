#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb  2 00:03:12 2024

@author: opencap
"""

import os


repo_osim_dir = os.path.dirname(os.path.abspath(__file__))
repo_dir = os.path.abspath(os.path.join(repo_osim_dir, "../", "../"))


def defaults():
    defaults = {
        "OPENSIM_MODEL_PATH": os.path.join(
            repo_osim_dir, "Model", "finalmodel", "Gait2354_MoBL_ARMS_FullBody.osim"
        ),
        "OPENSIM_MARKER_SET_PATH": os.path.join(
            repo_osim_dir, "Model", "Gait2354_MoBL_ARMS_FullBody_markers_SMPL.xml"
        ),
        "OPENSIM_SCALE_CONFIG_PATH": os.path.join(
            repo_osim_dir, "Scaling", "fullbody_scale_config.json"
        ),
        "OPENSIM_IK_SETUP_PATH": os.path.join(
            repo_osim_dir, "IK", "Setup_IK_Gait2354_MoBL_ARMS_FullBody_SMPL.xml"
        ),
        "OPENSIM_MARKER_MAPPING_PATH": os.path.join(
            repo_osim_dir, "marker_mapping.json"
        ),
        "OPENSIM_REFERENCE_HEIGHT_M": 1.75,
        "SMPL_NEUTRAL_PATH": os.path.join(
            repo_dir, "WHAM", "dataset", "body_models", "smpl", "SMPL_NEUTRAL.pkl"
        ),
        "SMPL_TO_SMPLX_MAP_PATH": os.path.join(
            repo_dir, "WHAM", "dataset", "model_transfer", "smplx_to_smpl.pkl"
        ),
    }

    return defaults
