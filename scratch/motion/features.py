"""Features of the cells that feed T4/T5, computed the same way for the fly reference and for Aedes (#5 of the motion-
literature plan, David 2026-12-06), so that a classifier trained on fly cells of known type can name Aedes cells.
Network-free: reads figures/motion/fly/ (fly_gather.py) and figures/motion/<run>/ (aedes_gather.py).

Per species a 'frame' with four tables (ids as int):
  cells  id, label (fly type / sheet label), set
  sites  cell, kind ('out' = one of its output synapses, at the presynaptic site; 'in' = an input, at the postsynaptic
         site), x, y, z (um), reg (ME / LO / LOP / LA / ''), depth (0 outer .. 1 inner face of that neuropil)
  conn   cell, dir, group, reg, w: synapses with partner cells of a labeled group (GROUPS; everything else 'other')
  spos   cell, target (T4 / T5), s: position of each of its synapses onto a T4 / T5 dendrite along that dendrite's
         branch axis (0 base, 1 tips; the 2026-11-24 measure, fly-validated)
Features (one row per cell and view; NaN where a part is missing):
  neuropil shares of outputs / inputs; inputs / (inputs + outputs)
  ME and LO depth profiles of outputs and of inputs (histograms), medians
  lateral spread in ME and LO, relative to the species' own T4 (ME) / T5 (LO) dendrite spread
  share of ME outputs onto T4, of LO outputs onto T5; share of inputs from T4 / T5; mean dendrite position on T4 / T5
  share of ME + LA inputs from L1 .. L5, R7, R8 (the 'lmc' feature set: only where LMCs are labeled)
Views: 'full' = the cell as it is; 'ME' = only its ME + LA part; 'LO' = only its LO + LOP part. The fly cells are
trained in all three views, so an Aedes fragment that holds only one part of a cell can still be named.
Depth warp: Aedes depths are mapped onto the fly's through shared landmarks (LMC terminals, T4 / T5 dendrite
layers), see warp_from_landmarks."""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Faces, aedes_faces, robust_radius, run_dir  # noqa: E402
from faab.config import fig  # noqa: E402

GROUPS = ["T4", "T5", "L1", "L2", "L3", "L4", "L5", "R7", "R8"]
ME_BINS = np.linspace(0, 1, 9)
LO_BINS = np.linspace(0, 1, 7)
MIN_PART = 8      # sites a cell needs in a neuropil for that neuropil's depth / spread features
MIN_S = 3         # synapses onto T4 / T5 dendrites for a dendrite-position feature
VIEWS = {"full": ("ME", "LO", "LOP", "LA"), "ME": ("ME", "LA"), "LO": ("LO", "LOP")}
GIANT = 1000      # synapses onto T4/T5: wide-field cells (CT1 and alike), named by size, not typed


# ------------------------------------------------------------------ fly frame
def fly_group(t):
    t = t or ""
    if t[:2] in ("T4", "T5") and len(t) == 3:
        return t[:2]
    if t in ("L1", "L2", "L3", "L4", "L5"):
        return t
    if t.startswith("R7"):
        return "R7"
    if t.startswith("R8"):
        return "R8"
    return "other"


class MiFrame:
    """fly medulla depth and thickness direction from the Mi1 cells themselves (2026-12-07: the ME(R) mesh faces put
    Mi1's synapses at depths 0.33-0.87 and a 'thickness' direction 65 degrees off the columns). Each Mi1 runs from
    M1 to M10: its PCA axis is the local column direction, oriented toward the T4 dendrite layer; depth of a point =
    its position along the axes of the nearest Mi1 cells, 0 at their distal end (2.5% of their presynaptic sites,
    M1) and 1 at their proximal end (97.5%, M10). Same interface as common.Faces (depth, normal)."""

    def __init__(self, mi1_sites, t4_sites, k=4):
        from scipy.spatial import cKDTree
        t4 = cKDTree(np.asarray(t4_sites, float))
        C, A, T0, T1 = [], [], [], []
        for _, g in mi1_sites.groupby("cell"):
            P = g[["x", "y", "z"]].to_numpy(float)
            if len(P) < 30:
                continue
            c = np.median(P, axis=0)
            w, U = np.linalg.eigh(np.cov((P - c).T))
            a = U[:, -1]
            t = (P - c) @ a
            lo, hi = np.percentile(t, [2.5, 97.5])
            if t4.query(c + hi * a)[0] > t4.query(c + lo * a)[0]:  # the T4 layer is at the other end: flip
                a, lo, hi = -a, -hi, -lo
            C.append(c)
            A.append(a)
            T0.append(lo)
            T1.append(hi)
        self.C, self.A, self.T0, self.T1 = np.array(C), np.array(A), np.array(T0), np.array(T1)
        self.tree, self.k = cKDTree(self.C), k

    def depth(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        if not len(P):
            return np.zeros(0), np.zeros(0), np.zeros(0)
        _, idx = self.tree.query(P, k=self.k)
        V = P[:, None, :] - self.C[idx]
        t = np.einsum("nkj,nkj->nk", V, self.A[idx])
        d = ((t - self.T0[idx]) / (self.T1[idx] - self.T0[idx])).mean(axis=1)
        return d, d, 1 - d

    def normal(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        a = self.A[self.tree.query(P, k=self.k)[1]].mean(axis=1)
        return a / np.linalg.norm(a, axis=1, keepdims=True)


class AxisFrame:
    """medulla depth and column direction from the columnar cells themselves (2026-12-07: in the Aedes medulla the
    mesh-face 'thickness' direction is a median 46 degrees off the cells' own long axes, so slanted columns looked
    2-3 columns wide and depth profiles were smeared). Anchors = elongated cells (PCA elongation >= ELONG, at least
    MIN sites): centre and long axis, the axis turned toward the inner reference layer (the T4 dendrite inputs) and
    smoothed over neighbouring anchors. Along each anchor's axis line the neuropil's extent is found by stepping until
    the line leaves the mesh on either side. depth of a point = its position along the nearest anchors' axes, 0 where
    the line enters the neuropil on the outer side, 1 where it leaves on the inner side. Same interface as
    common.Faces (depth, normal)."""
    ELONG, MIN, K = 3.0, 60, 6

    def __init__(self, sites, inner_ref, inside, reach=140.0, step=1.0, verbose=print):
        from scipy.spatial import cKDTree
        ref = cKDTree(np.asarray(inner_ref, float))
        C, A = [], []
        for _, g in sites.groupby("cell"):
            if len(g) < self.MIN:
                continue
            P = g[["x", "y", "z"]].to_numpy(float)
            c = P.mean(axis=0)
            w, U = np.linalg.eigh(np.cov((P - c).T))
            if np.sqrt(w[2] / (w[0] + w[1] + 1e-9)) < self.ELONG:
                continue
            a = U[:, -1]
            t = (P - c) @ a
            lo, hi = np.percentile(t, [2.5, 97.5])
            if ref.query(c + hi * a)[0] > ref.query(c + lo * a)[0]:
                a = -a
            C.append(c)
            A.append(a)
        C, A = np.array(C), np.array(A)
        tr = cKDTree(C)
        _, idx = tr.query(C, k=min(9, len(C)))
        As = A[idx].mean(axis=1)                      # smoothed axes (already co-oriented)
        As /= np.linalg.norm(As, axis=1, keepdims=True)
        ts = np.arange(-reach, reach + step, step)
        T0, T1, keep = [], [], []
        L = (C[:, None, :] + ts[None, :, None] * As[:, None, :]).reshape(-1, 3)
        ins = np.asarray(inside(L), bool).reshape(len(C), len(ts))
        mid = len(ts) // 2
        for i in range(len(C)):
            row = ins[i]
            if not row[mid]:
                near = np.where(row)[0]
                if not len(near) or abs(near[np.argmin(np.abs(near - mid))] - mid) > 15:
                    continue
                m0 = near[np.argmin(np.abs(near - mid))]
            else:
                m0 = mid
            j0 = m0
            while j0 > 0 and row[j0 - 1]:
                j0 -= 1
            j1 = m0
            while j1 < len(ts) - 1 and row[j1 + 1]:
                j1 += 1
            if ts[j1] - ts[j0] < 15:
                continue
            T0.append(ts[j0])
            T1.append(ts[j1])
            keep.append(i)
        self.C, self.A = C[keep], As[keep]
        self.T0, self.T1 = np.array(T0), np.array(T1)
        self.tree = cKDTree(self.C)
        verbose(f"  axis frame: {len(self.C)} anchor cells of {len(C)} elongated; thickness along the columns "
                f"{np.median(self.T1 - self.T0):.0f} um (10-90%: {np.percentile(self.T1 - self.T0, 10):.0f}-"
                f"{np.percentile(self.T1 - self.T0, 90):.0f})")

    def depth(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        if not len(P):
            return np.zeros(0), np.zeros(0), np.zeros(0)
        _, idx = self.tree.query(P, k=self.K)
        V = P[:, None, :] - self.C[idx]
        t = np.einsum("nkj,nkj->nk", V, self.A[idx])
        d = np.median((t - self.T0[idx]) / (self.T1[idx] - self.T0[idx]), axis=1)
        return d, d, 1 - d

    def normal(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        a = self.A[self.tree.query(P, k=self.K)[1]].mean(axis=1)
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    def slide(self, P, d_ref=0.5, iters=3):
        """the points moved along their local column axis to the surface of depth d_ref: positions of things at
        different depths (a lamina terminal distally, a T4 dendrite proximally) become comparable ACROSS columns.
        (A straight 3D distance, or a projection along the sheet normal, mixes depth into lateral distance: the
        columns are tilted ~18 degrees against the sheet.)"""
        P = np.array(P, float).reshape(-1, 3)
        for _ in range(iters):
            _, idx = self.tree.query(P, k=self.K)
            V = P[:, None, :] - self.C[idx]
            t = np.einsum("nkj,nkj->nk", V, self.A[idx])
            thick = self.T1[idx] - self.T0[idx]
            d = np.median((t - self.T0[idx]) / thick, axis=1)
            a = self.A[idx].mean(axis=1)
            a /= np.linalg.norm(a, axis=1, keepdims=True)
            P = P + ((d_ref - d) * np.median(thick, axis=1))[:, None] * a
        return P


def aedes_me_frame(sites, t45_in):
    from faab import ol_meshes
    me = sites[sites.reg == "ME"]
    ref = t45_in[(t45_in.reg == "ME") & (t45_in.post_type == "T4")][["x", "y", "z"]].to_numpy(float)
    return AxisFrame(me, ref, lambda P: ol_meshes.assign(P, ["ME_R"]) == "ME_R")


def fly_faces():
    d = run_dir("fly")
    M = {k: np.load(os.path.join(d, f"mesh_{k}.npz")) for k in ("ME", "LO", "LOP", "LA")}
    cc = pd.read_csv(os.path.join(d, "col_cells.tsv"), sep="\t")
    cs = pd.read_parquet(os.path.join(d, "col_sites.parquet"))
    T = pd.read_parquet(os.path.join(d, "t45_in.parquet"))
    t4 = T[(T.reg == "ME") & T.post_type.str.startswith("T4")][["x", "y", "z"]].to_numpy(float)
    return {"ME": MiFrame(cs[cs.cell.isin(cc[cc.type == "Mi1"].id)], t4),
            "LO": Faces(M["LO"]["v"], M["LO"]["f"], M["ME"]["v"]),
            "LOP": Faces(M["LOP"]["v"], M["LOP"]["f"], M["LO"]["v"]),
            "LA": Faces(M["LA"]["v"], M["LA"]["f"], M["ME"]["v"], outer_toward=False)}


class LayerFrame:
    """depth relative to a reference layer (2026-12-06: the lobula's mesh faces do not give a usable depth in Aedes -
    T5 dendrites, one thin layer, spread over 0.17-0.78 of it; the 2026-11-25 home-column work found the same): local
    planes fitted to the reference points (the T5 dendrite inputs), normals turned toward the neuropil's interior
    (the side holding more of its mesh vertices), signed distance to the nearest plane divided by the layer's own
    thickness (10-90% range of the reference points). depth01 = (d + 1) / 6 clipped to 0..1, so the reference layer
    sits near 0.17 and five layer-thicknesses deeper is 1; the same definition for the fly and Aedes."""

    def __init__(self, ref, mesh_v, radius=20.0, n_anchor=3000, seed=0):
        from scipy.spatial import cKDTree
        ref = np.asarray(ref, float)
        rng = np.random.default_rng(seed)
        A = ref[rng.choice(len(ref), min(n_anchor, len(ref)), replace=False)]
        tr, mv = cKDTree(ref), cKDTree(mesh_v)
        C, N = [], []
        for a in A:
            idx = tr.query_ball_point(a, radius)
            if len(idx) < 30:
                continue
            Q = ref[idx]
            c = Q.mean(axis=0)
            w, U = np.linalg.eigh(np.cov((Q - c).T))
            n = U[:, 0]
            near = mesh_v[mv.query_ball_point(c, 3 * radius)]
            if len(near) and np.median((near - c) @ n) < 0:
                n = -n
            C.append(c)
            N.append(n)
        self.C, self.N = np.array(C), np.array(N)
        self.tree = cKDTree(self.C)
        d = self.signed(ref)
        self.scale = float(np.percentile(d, 90) - np.percentile(d, 10))

    def signed(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        j = self.tree.query(P)[1]
        return np.einsum("ij,ij->i", P - self.C[j], self.N[j])

    def depth01(self, P):
        return np.clip((self.signed(P) / self.scale + 1.0) / 6.0, 0, 1)

    def normal(self, P):
        return self.N[self.tree.query(np.asarray(P, float).reshape(-1, 3))[1]]


def add_depth(sites, faces, lo_frame=None):
    dep = np.full(len(sites), np.nan)
    P = sites[["x", "y", "z"]].to_numpy(float)
    for k, F in faces.items():
        m = (sites.reg == k).to_numpy()
        if m.any():
            dep[m] = lo_frame.depth01(P[m]) if (k == "LO" and lo_frame is not None) else F.depth(P[m])[0]
    sites["depth"] = dep
    return sites


def load_fly():
    d = run_dir("fly")
    C = pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t").rename(columns={"type": "label"})
    S = pd.read_parquet(os.path.join(d, "sites.parquet"))
    S["kind"] = S.kind.map({"pre": "out", "post": "in"})
    faces = fly_faces()
    T = pd.read_parquet(os.path.join(d, "t45_in.parquet"))
    ref = T[(T.reg == "LO") & T.post_type.str.startswith("T5")][["x", "y", "z"]].to_numpy(float)
    lo = LayerFrame(ref, np.load(os.path.join(d, "mesh_LO.npz"))["v"])
    print(f"  fly lobula frame: {len(lo.C)} planes on {len(ref)} T5 inputs, layer thickness {lo.scale:.1f} um")
    S = add_depth(S, faces, lo)
    P = pd.read_parquet(os.path.join(d, "partners_roi.parquet"))
    P["group"] = P.ptype.map(fly_group)
    conn = P.groupby(["cell", "dir", "group", "reg"]).w.sum().reset_index()
    sp = pd.read_parquet(os.path.join(fig("t4t5"), "fly_input_positions.parquet"))
    sp = sp[sp.axis == "branch"]
    spos = pd.DataFrame({"cell": sp.pre.to_numpy(), "target": sp.type.str[:2].to_numpy(), "s": sp.s.to_numpy()})
    return dict(name="fly", cells=C, sites=S, conn=conn, spos=spos, faces=faces, t45_in=T, lo=lo,
                t45_out=pd.read_parquet(os.path.join(d, "t45_out.parquet")))


# ------------------------------------------------------------------ Aedes frame
def aedes_group(row):
    if row.set in ("T4", "T5"):
        return row.set
    if row.set == "LMC" and str(row.label)[:2] in ("L1", "L2", "L3", "L4", "L5"):
        return str(row.label)[:2]
    if row.set == "PR" and row.label in ("R7", "R8"):
        return row.label
    return "other"


def aedes_spos(S, C):
    """position of every synapse onto a T4 (in ME) / T5 (in LO) dendrite along that dendrite's branch axis. The axes
    are the 2026-11-24 ones (skeleton branch direction; figures/t4t5/*_t4t5ld_dendrites.tsv), carried to today's root
    ids through the synapse ids: a cell takes the axis of the 11-24 cell that held most of its dendrite inputs."""
    old = pd.read_parquet(sorted(glob.glob(os.path.join(fig("t4t5"), "*_t4t5ld_in.parquet")))[-1], columns=["id", "post_root"])
    D = pd.read_csv(sorted(glob.glob(os.path.join(fig("t4t5"), "*_t4t5ld_dendrites.tsv")))[-1], sep="\t")
    D = D[D.blen.notna() & (D.blen > 0)].set_index("root")
    tset = dict(zip(C.id.astype("int64"), C.set))
    reg_of = {"T4": "ME", "T5": "LO"}
    den = S[S.post.map(tset).isin(["T4", "T5"])]
    den = den[den.reg == den.post.map(tset).map(reg_of)]
    n_den = den.groupby("post").size()
    known = den.merge(old.rename(columns={"post_root": "old"}), on="id", how="inner")  # inner: ids stay int64
    top = {post: g.old.value_counts() for post, g in known.groupby("post")}
    rows, n_axis = [], 0
    for post, g in den.groupby("post"):
        vc = top.get(post)
        if vc is None or vc.iloc[0] < 0.5 * n_den[post] or vc.index[0] not in D.index:
            continue
        d = D.loc[vc.index[0]]
        n = np.array([d.n_x, d.n_y, d.n_z])
        e1 = np.array([0.0, 1.0, 0.0]) - n[1] * n
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        u = (d.b1 * e1 + d.b2 * e2) / d.blen
        s_raw = (g[["qx", "qy", "qz"]].to_numpy(float) - np.array([d.base_x, d.base_y, d.base_z])) @ u
        L = np.percentile(s_raw, 95)
        if L <= 0:
            continue
        n_axis += 1
        rows.append(pd.DataFrame({"cell": g.pre.to_numpy(), "target": tset[post], "s": s_raw / L, "post": post}))
    print(f"  dendrite axes carried over from 2026-11-24: {n_axis} of {den.post.nunique()} T4/T5 dendrites")
    return pd.concat(rows) if rows else pd.DataFrame(columns=["cell", "target", "s", "post"])


def old_roots(run):
    """today's T4 / T5 root -> the 2026-11-24 root that held most (>= half) of its dendrite inputs, through the
    synapse ids: carries the 11-24 dendrite table (base, branch direction, lobula-plate depth and layer) to this
    run's cells. Returns (Series new -> old, the dendrite table indexed by old root)."""
    d = run_dir(run)
    C = pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t", usecols=["id", "set"])
    t45 = set(C.id[C.set.isin(["T4", "T5"])].astype("int64"))
    S = pd.read_parquet(os.path.join(d, "syn.parquet"), columns=["id", "post"])
    S = S[S.post.isin(t45)]
    old = pd.read_parquet(sorted(glob.glob(os.path.join(fig("t4t5"), "*_t4t5ld_in.parquet")))[-1], columns=["id", "post_root"])
    k = S.merge(old, on="id", how="inner")
    n = S.groupby("post").size()
    top = k.groupby(["post", "post_root"]).size().reset_index(name="w").sort_values("w", ascending=False).drop_duplicates("post")
    top = top[top.w >= 0.5 * top.post.map(n)]
    D = pd.read_csv(sorted(glob.glob(os.path.join(fig("t4t5"), "*_t4t5ld_dendrites.tsv")))[-1], sep="\t").set_index("root")
    return pd.Series(top.post_root.to_numpy(), index=top.post.to_numpy()), D


def branch_dir(d):
    """unit 3D branch direction of a dendrite-table row (b1, b2 are in the plane across n, e1 = dataset y projected)"""
    n = np.array([d.n_x, d.n_y, d.n_z])
    e1 = np.array([0.0, 1.0, 0.0]) - n[1] * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return (d.b1 * e1 + d.b2 * e2) / d.blen


def load_aedes(run, need_syn=False):
    """the Aedes frame; the derived tables are cached in the run folder (frame_*.parquet), built once"""
    d = run_dir(run)
    C = pd.read_csv(os.path.join(d, "cells.tsv"), sep="\t", dtype={"label": str, "conf": str, "group": str,
                                                                    "status": str}).fillna("")
    C["id"] = C.id.astype("int64")
    faces = aedes_faces("R")
    names = ("sites", "conn", "spos", "t45_in", "t45_out")
    if all(os.path.exists(os.path.join(d, f"frame_{n}.parquet")) for n in names):
        fr = {n: pd.read_parquet(os.path.join(d, f"frame_{n}.parquet")) for n in names}
        faces["ME"] = aedes_me_frame(fr["sites"], fr["t45_in"])
        if not os.path.exists(os.path.join(d, "frame_v2")):  # ME depth along the columns (2026-12-07), once
            S_ = fr["sites"]
            m = (S_.reg == "ME").to_numpy()
            dep = S_.depth.to_numpy(float).copy()
            dep[m] = faces["ME"].depth(S_.loc[m, ["x", "y", "z"]].to_numpy(float))[0]
            S_["depth"] = dep
            S_.to_parquet(os.path.join(d, "frame_sites.parquet"), index=False)
            open(os.path.join(d, "frame_v2"), "w").write("ME depth from AxisFrame\n")
        ref = fr["t45_in"]
        ref = ref[(ref.reg == "LO") & (ref.post_type == "T5")][["x", "y", "z"]].to_numpy(float)
        from faab import ol_meshes
        fr.update(name="aedes", cells=C, faces=faces, lo=LayerFrame(ref, ol_meshes.mesh("LO_R")[0] / 1000.0))
        if need_syn:
            fr["syn"] = pd.read_parquet(os.path.join(d, "syn.parquet"))
        return fr
    S = pd.read_parquet(os.path.join(d, "syn.parquet"))
    ids = set(C.id)
    grp = dict(zip(C.id, [aedes_group(r) for r in C.itertuples()]))
    o = S[S.pre.isin(ids)]
    i = S[S.post.isin(ids)]
    sites = pd.concat([
        pd.DataFrame({"cell": o.pre.to_numpy(), "kind": "out", "x": o.px.to_numpy(), "y": o.py.to_numpy(),
                      "z": o.pz.to_numpy(), "reg": o.reg.to_numpy()}),
        pd.DataFrame({"cell": i.post.to_numpy(), "kind": "in", "x": i.qx.to_numpy(), "y": i.qy.to_numpy(),
                      "z": i.qz.to_numpy(), "reg": i.reg.to_numpy()})], ignore_index=True)
    from faab import ol_meshes
    tset0 = dict(zip(C.id, C.set))
    ref = i[(i.reg == "LO") & (i.post.map(tset0) == "T5")][["qx", "qy", "qz"]].to_numpy(float)
    lo = LayerFrame(ref, ol_meshes.mesh("LO_R")[0] / 1000.0)
    print(f"  Aedes lobula frame: {len(lo.C)} planes on {len(ref)} T5 inputs, layer thickness {lo.scale:.1f} um")
    sites = add_depth(sites, faces, lo)
    conn = pd.concat([
        pd.DataFrame({"cell": o.pre.to_numpy(), "dir": "out", "group": o.post.map(grp).fillna("other").to_numpy(),
                      "reg": o.reg.to_numpy(), "w": 1}),
        pd.DataFrame({"cell": i.post.to_numpy(), "dir": "in", "group": i.pre.map(grp).fillna("other").to_numpy(),
                      "reg": i.reg.to_numpy(), "w": 1})])
    conn = conn.groupby(["cell", "dir", "group", "reg"]).w.sum().reset_index()
    spos = aedes_spos(S, C)
    tset = dict(zip(C.id, C.set))
    t45_in = i[i.post.map(tset).isin(["T4", "T5"])]
    t45_in = pd.DataFrame({"pre": t45_in.pre.to_numpy(), "post": t45_in.post.to_numpy(), "x": t45_in.qx.to_numpy(),
                           "y": t45_in.qy.to_numpy(), "z": t45_in.qz.to_numpy(), "reg": t45_in.reg.to_numpy(),
                           "post_type": t45_in.post.map(tset).to_numpy()})
    t45_out = o[o.pre.map(tset).isin(["T4", "T5"])]
    t45_out = pd.DataFrame({"pre": t45_out.pre.to_numpy(), "post": t45_out.post.to_numpy(), "x": t45_out.px.to_numpy(),
                            "y": t45_out.py.to_numpy(), "z": t45_out.pz.to_numpy(), "reg": t45_out.reg.to_numpy(),
                            "pre_type": t45_out.pre.map(tset).to_numpy()})
    faces["ME"] = aedes_me_frame(sites, t45_in)
    m = (sites.reg == "ME").to_numpy()
    dep = sites.depth.to_numpy(float).copy()
    dep[m] = faces["ME"].depth(sites.loc[m, ["x", "y", "z"]].to_numpy(float))[0]
    sites["depth"] = dep
    open(os.path.join(d, "frame_v2"), "w").write("ME depth from AxisFrame\n")
    fr = dict(name="aedes", cells=C, sites=sites, conn=conn, spos=spos, faces=faces, t45_in=t45_in, t45_out=t45_out,
              lo=lo)
    for n in names:
        fr[n].to_parquet(os.path.join(d, f"frame_{n}.parquet"), index=False)
    if need_syn:
        fr["syn"] = S
    return fr


# ------------------------------------------------------------------ landmarks and warp
def landmarks(fr):
    """depth quantiles (10 / 25 / 50 / 75 / 90%) of shared landmark layers: outputs of L1 .. L5 in ME, inputs of T4
    in ME, inputs of T5 in LO, outputs of T4 / T5 in LOP"""
    C, S = fr["cells"], fr["sites"]
    rows = []
    q = [10, 25, 50, 75, 90]
    lab = dict(zip(C.id, C.label.astype(str)))
    for L in ("L1", "L2", "L3", "L4", "L5"):
        ids = [i for i, v in lab.items() if v[:2] == L]
        x = S[S.cell.isin(ids) & (S.kind == "out") & (S.reg == "ME")].depth.dropna()
        if len(x) >= 50:
            rows.append(dict(landmark=f"{L} outputs", reg="ME", n=len(x), **{f"q{k}": np.percentile(x, k) for k in q}))
    Ti, To = fr["t45_in"], fr["t45_out"]
    F = fr["faces"]
    for name, T, reg, tcol, tt in (("T4 inputs", Ti, "ME", "post_type", "T4"), ("T5 inputs", Ti, "LO", "post_type", "T5"),
                                   ("T4 outputs", To, "LOP", "pre_type", "T4"), ("T5 outputs", To, "LOP", "pre_type", "T5")):
        g = T[(T.reg == reg) & T[tcol].astype(str).str.startswith(tt)]
        if len(g) >= 50:
            P = g[["x", "y", "z"]].to_numpy(float)
            x = fr["lo"].depth01(P) if reg == "LO" else F[reg].depth(P)[0]
            rows.append(dict(landmark=name, reg=reg, n=len(x), **{f"q{k}": np.percentile(x, k) for k in q}))
    return pd.DataFrame(rows)


def warp_from_landmarks(A, Fl, reg, names, qs=("q50",)):
    """monotone piecewise-linear map Aedes depth -> fly depth in one neuropil, through (0, 0), the named landmarks'
    quantiles, and (1, 1). Returns (xp, fp) for np.interp; the identity when no landmark is shared."""
    xa, xf = [0.0], [0.0]
    for nm in names:
        a, f = A[(A.landmark == nm) & (A.reg == reg)], Fl[(Fl.landmark == nm) & (Fl.reg == reg)]
        if len(a) and len(f):
            for qn in qs:
                xa.append(float(a[qn].iloc[0]))
                xf.append(float(f[qn].iloc[0]))
    xa.append(1.0)
    xf.append(1.0)
    o = np.argsort(xa)
    xa, xf = np.array(xa)[o], np.maximum.accumulate(np.array(xf)[o])  # monotone
    keep = np.r_[True, np.diff(xa) > 1e-3]
    return xa[keep], xf[keep]


def apply_warp(fr, warps):
    S = fr["sites"]
    d = S.depth.to_numpy(float).copy()
    for reg, (xp, fp) in warps.items():
        m = (S.reg == reg).to_numpy() & np.isfinite(d)
        d[m] = np.interp(d[m], xp, fp)
    S["depth_raw"] = S.depth
    S["depth"] = d
    return fr


# ------------------------------------------------------------------ features
def dendrite_scale(fr):
    """the species' own T4 (ME) and T5 (LO) dendrite lateral spread (median robust radius over cells), um"""
    T, F, out = fr["t45_in"], fr["faces"], {}
    for tt, reg in (("T4", "ME"), ("T5", "LO")):
        g = T[(T.reg == reg) & T.post_type.astype(str).str.startswith(tt)]
        r = []
        for _, h in g.groupby("post"):
            if len(h) >= 20:
                P = h[["x", "y", "z"]].to_numpy(float)
                n = (fr["lo"] if reg == "LO" else F[reg]).normal(np.median(P, axis=0)[None])[0]
                r.append(robust_radius(lateral(P, n)))
        out[reg] = float(np.nanmedian(r)) if r else np.nan
    return out


def lateral(P, n):
    h = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = h - (h @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    Q = P - P.mean(axis=0)
    return np.c_[Q @ e1, Q @ e2]


def hist(x, bins):
    h = np.histogram(np.clip(x, 0, 1 - 1e-9), bins)[0].astype(float)
    return h / h.sum() if h.sum() else np.full(len(bins) - 1, np.nan)


def build(fr, views=("full", "ME", "LO"), lmc=True, cells=None):
    """feature table: one row per (cell, view). `cells` = ids to compute (default: all in fr['cells'])."""
    S, conn, spos, F = fr["sites"], fr["conn"], fr["spos"], fr["faces"]
    scale = dendrite_scale(fr)
    ids = list(cells) if cells is not None else fr["cells"].id.tolist()
    S = S[S.cell.isin(ids)]
    by_cell = {c: g for c, g in S.groupby("cell")}
    cby = {c: g for c, g in conn[conn.cell.isin(ids)].groupby("cell")}
    sby = {c: g for c, g in spos[spos.cell.isin(ids)].groupby("cell")}
    rows = []
    for c in ids:
        g, cg, sg = by_cell.get(c), cby.get(c), sby.get(c)
        if g is None:
            continue
        for view in views:
            regs = VIEWS[view]
            h = g[g.reg.isin(regs)]
            if len(h) < MIN_PART:
                continue
            ch = cg[cg.reg.isin(regs)] if cg is not None else None
            r = dict(cell=c, view=view, n_sites=len(h))
            o, i = h[h.kind == "out"], h[h.kind == "in"]
            n_out = float(ch[ch.dir == "out"].w.sum()) if ch is not None else 0.0
            n_in = float(ch[ch.dir == "in"].w.sum()) if ch is not None else 0.0
            r["r_io"] = n_in / (n_in + n_out) if n_in + n_out else np.nan
            for k in ("LA", "ME", "LO", "LOP"):
                if k in regs and ch is not None:
                    r[f"fo_{k}"] = float(ch[(ch.dir == "out") & (ch.reg == k)].w.sum()) / n_out if n_out else np.nan
                    r[f"fi_{k}"] = float(ch[(ch.dir == "in") & (ch.reg == k)].w.sum()) / n_in if n_in else np.nan
                else:
                    r[f"fo_{k}"] = r[f"fi_{k}"] = np.nan
            for reg, bins in (("ME", ME_BINS), ("LO", LO_BINS)):
                for kind, sub in (("o", o), ("i", i)):
                    x = sub[sub.reg == reg].depth.dropna().to_numpy() if reg in regs else np.zeros(0)
                    hh = hist(x, bins) if len(x) >= MIN_PART else np.full(len(bins) - 1, np.nan)
                    for b, v in enumerate(hh):
                        r[f"d{kind}_{reg}_{b}"] = v
                    r[f"m{kind}_{reg}"] = float(np.median(x)) if len(x) >= MIN_PART else np.nan
                    r[f"w{kind}_{reg}"] = float(np.subtract(*np.percentile(x, [90, 10]))) if len(x) >= MIN_PART else np.nan
                a = h[h.reg == reg] if reg in regs else h.iloc[:0]
                if len(a) >= MIN_PART and np.isfinite(scale.get(reg, np.nan)):
                    P = a[["x", "y", "z"]].to_numpy(float)
                    Fr = fr["lo"] if reg == "LO" else F[reg]
                    n = Fr.normal(np.median(P, axis=0)[None])[0]
                    r[f"lat_{reg}"] = robust_radius(lateral(P, n)) / scale[reg]
                else:
                    r[f"lat_{reg}"] = np.nan
            x = o[o.reg == "LOP"].depth.dropna().to_numpy() if "LOP" in regs else np.zeros(0)
            r["mo_LOP"] = float(np.median(x)) if len(x) >= MIN_PART else np.nan

            def share(direction, group, reg_list):
                if ch is None:
                    return np.nan
                den = float(ch[(ch.dir == direction) & ch.reg.isin(reg_list)].w.sum())
                return float(ch[(ch.dir == direction) & ch.reg.isin(reg_list) & (ch.group == group)].w.sum()) / den \
                    if den >= MIN_PART else np.nan
            r["out_T4_ME"] = share("out", "T4", ["ME"]) if "ME" in regs else np.nan
            r["out_T5_LO"] = share("out", "T5", ["LO"]) if "LO" in regs else np.nan
            r["out_T45_LOP"] = (share("out", "T4", ["LOP"]) + share("out", "T5", ["LOP"])) if "LOP" in regs else np.nan
            r["in_T45"] = (share("in", "T4", list(regs)) + share("in", "T5", list(regs)))
            for tt, reg in (("T4", "ME"), ("T5", "LO")):
                x = sg[sg.target == tt].s.to_numpy() if (sg is not None and reg in regs) else np.zeros(0)
                r[f"s_{tt}"] = float(np.mean(x)) if len(x) >= MIN_S else np.nan
            if lmc:
                for L in ("L1", "L2", "L3", "L4", "L5", "R7", "R8"):
                    r[f"in_{L}"] = share("in", L, ["ME", "LA"]) if "ME" in regs else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


LMC_FEATS = [f"in_{L}" for L in ("L1", "L2", "L3", "L4", "L5", "R7", "R8")]


def feature_names(lmc=False):
    f = ["r_io"] + [f"f{d}_{k}" for d in "oi" for k in ("LA", "ME", "LO", "LOP")]
    for reg, bins in (("ME", ME_BINS), ("LO", LO_BINS)):
        for kind in "oi":
            f += [f"d{kind}_{reg}_{b}" for b in range(len(bins) - 1)] + [f"m{kind}_{reg}", f"w{kind}_{reg}"]
        f.append(f"lat_{reg}")
    f += ["mo_LOP", "out_T4_ME", "out_T5_LO", "out_T45_LOP", "in_T45", "s_T4", "s_T5"]
    return f + (LMC_FEATS if lmc else [])
