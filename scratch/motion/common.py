"""Shared pieces of the motion-circuit analyses (David 2026-12-06: "Build #1, #4, #5" of the 2026-11-24 motion-
literature plan: #1 column map, #4 receptive-field offsets along the path, #5 typing the hop-2 cells). Everything here
is network-free; Aedes synapses come from the local snapshot pinned to one checkpoint (no CAVE catch-up).

Run folder: figures/motion/<run>/ (run = a date tag, e.g. 20261206). Positions are um throughout.
Depth in a neuropil (as scratch/lmc/lmc_features.py, which typed L1-L5 at 97%): 0 at the outer face, 1 at the inner
face, d_outer / (d_outer + d_inner) from points sampled on the two face sets of the neuropil mesh. The face sets are
split by whether a face's outward normal points toward a reference neuropil: ME outer = toward the lamina; LO outer =
toward the medulla (where T5 dendrites sit); LOP outer = toward the lobula."""
import os

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree

from faab.config import fig

VOX = np.array([0.016, 0.016, 0.045])  # um per voxel (snapshot positions are voxels)
X = ["x", "y", "z"]


def run_dir(run):
    d = os.path.join(fig("motion"), run) if not os.path.isabs(run) else run
    os.makedirs(d, exist_ok=True)
    return d


class Faces:
    """outer / inner face point sets of one neuropil mesh (vertices um, faces), split by the direction to a reference
    point cloud (the neighbouring neuropil's mesh vertices): outer = faces whose outward normal points toward it"""

    def __init__(self, v_um, f, toward_um, n_samples=200000, seed=0, outer_toward=True):
        m = trimesh.Trimesh(np.asarray(v_um, float), np.asarray(f), process=True)
        m.fix_normals()
        self.mesh = m
        tc = m.triangles_center
        to = toward_um[cKDTree(toward_um).query(tc)[1]] - tc
        sgn = np.einsum("ij,ij->i", m.face_normals, to / np.maximum(np.linalg.norm(to, axis=1, keepdims=True), 1e-9))
        toward, away = np.where(sgn > 0.2)[0], np.where(sgn < -0.2)[0]
        outer, inner = (toward, away) if outer_toward else (away, toward)
        pts, fid = trimesh.sample.sample_surface(m, n_samples, seed=seed)
        self.outer_pts, self.inner_pts = pts[np.isin(fid, outer)], pts[np.isin(fid, inner)]
        self.outer, self.inner = cKDTree(self.outer_pts), cKDTree(self.inner_pts)

    def depth(self, P):
        """(depth 0..1, distance to the outer face, distance to the inner face) per point"""
        P = np.asarray(P, float).reshape(-1, 3)
        if not len(P):
            return np.zeros(0), np.zeros(0), np.zeros(0)
        d_o, d_i = self.outer.query(P)[0], self.inner.query(P)[0]
        return d_o / np.maximum(d_o + d_i, 1e-6), d_o, d_i

    def normal(self, P):
        """unit vector outer -> inner (the local thickness direction) at each point"""
        P = np.asarray(P, float).reshape(-1, 3)
        o = self.outer_pts[self.outer.query(P)[1]]
        i = self.inner_pts[self.inner.query(P)[1]]
        v = i - o
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def aedes_faces(side="R"):
    """{'ME': Faces, 'LO': Faces, 'LOP': Faces, 'LA': Faces} for the Aedes optic lobe of one side"""
    from faab import ol_meshes
    V = {k: ol_meshes.mesh(f"{k}_{side}") for k in ("LA", "ME", "LO", "LOP")}
    um = {k: (v / 1000.0, f) for k, (v, f) in V.items()}
    return {"ME": Faces(*um["ME"], um["LA"][0]),                      # outer = toward the lamina
            "LO": Faces(*um["LO"], um["ME"][0]),                      # outer = toward the medulla
            "LOP": Faces(*um["LOP"], um["LO"][0]),                    # outer = toward the lobula
            "LA": Faces(*um["LA"], um["ME"][0], outer_toward=False)}  # outer = away from the medulla (retina side)


def robust_radius(P2):
    """lateral spread of 2D points: sqrt of the mean of the two robust variances (MAD-based), um"""
    if len(P2) < 3:
        return np.nan
    mad = np.median(np.abs(P2 - np.median(P2, axis=0)), axis=0) * 1.4826
    return float(np.sqrt((mad ** 2).mean()))


def read_cells(d):
    return pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t", dtype={"id": str})
