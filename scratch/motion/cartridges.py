"""Cartridge (column) centres over the WHOLE right medulla from lamina-axon TRUNKS at the distal face (David
2026-12-22: "Running CAVE calls is not a problem as long as we are not hitting it too hard. Go ahead."). The lamina
axons' flat-chart home positions are ~one column noisy (same-bundle axons a median 5.9 um apart), but their trunks in
thin slabs sit 0.4-0.9 um from their bundle's axis (trunks_stack.py, one 40 um patch). So: tile the medulla with the
same 40 um oblique slabs (trunks.read_slab) at distal depths, then find the bundles without labels.

tiles    tile centres: a grid on the flat chart (aedes_map: Isomap of the Mi1-like anchors) every STEP um inside the
         anchors' hull, carried to 3D by the local affine map of the K nearest anchors, slid along the local column
         axis (AxisFrame) to each depth; per tile its own axis a and in-plane e1, e2. -> cartridges_tiles.tsv
fetch    per tile x depth: read the slab from cloud storage (no CAVE), keep supervoxels of >= MIN_SV voxels; then name
         them with batched read-only get_roots at the run's checkpoint, CAVE_GAP s apart (on an error wait 180 s, one
         retry, then stop; the cache keeps what is done, a rerun goes on). -> cartridges.pkl
Usage: cartridges.py tiles RUN | fetch RUN"""
import json
import os
import pickle
import sys
import time

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import pandas as pd
from scipy.spatial import Delaunay, cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_dir  # noqa: E402
import trunks as TR  # noqa: E402

DEPTHS = (0.10, 0.16)      # distal: lamina axons in tight bundles (trunks_stack: L1 / L2 end ~0.22); two to follow a fiber
STEP = 34.0                # um between tile centres on the flat chart (tiles are 40 um: a little overlap)
K = 12                     # anchors for the local uv -> 3D map
CAVE_GAP = TR.CAVE_GAP     # 15 s between get_roots calls


def tiles(run="20261206"):
    import features as FT
    d = run_dir(run)
    A = pd.read_csv(os.path.join(d, "flat_anchors.tsv"), sep="\t")
    UV, P = A[["u", "v"]].to_numpy(float), A[["x", "y", "z"]].to_numpy(float)
    hull = Delaunay(UV)
    tree = cKDTree(UV)
    u0, v0 = UV.min(0)
    u1, v1 = UV.max(0)
    F = FT.load_aedes(run)["faces"]["ME"]
    rows = []
    for u in np.arange(u0 + STEP / 2, u1, STEP):
        for v in np.arange(v0 + STEP / 2, v1, STEP):
            q = np.array([u, v])
            # keep a tile if its centre is in the hull or within half a tile of an anchor
            if hull.find_simplex(q) < 0 and tree.query(q)[0] > STEP / 2:
                continue
            _, j = tree.query(q, k=K)
            Xa = np.c_[UV[j] - q, np.ones(len(j))]
            M, *_ = np.linalg.lstsq(Xa, P[j], rcond=None)
            c3 = M[-1]                                   # the local affine map at q
            for dep in DEPTHS:
                c = F.slide(c3[None], dep)[0]
                a = F.normal(c[None])[0]
                e1 = np.cross(a, [0, 0, 1.0])
                e1 /= np.linalg.norm(e1)
                e2 = np.cross(a, e1)
                rows.append(dict(tile=f"{u:.0f}_{v:.0f}", u=u, v=v, depth=dep, cx=c[0], cy=c[1], cz=c[2],
                                 ax=a[0], ay=a[1], az=a[2], e1x=e1[0], e1y=e1[1], e1z=e1[2], e2x=e2[0], e2y=e2[1],
                                 e2z=e2[2]))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(d, "cartridges_tiles.tsv"), sep="\t", index=False)
    print(f"{T.tile.nunique()} tiles x {len(DEPTHS)} depths = {len(T)} slabs of {TR.SIZE:.0f} x {TR.SIZE:.0f} x "
          f"{TR.THICK:.0f} um (grid every {STEP:.0f} um on the flat chart) -> cartridges_tiles.tsv")
    return T


def fetch(run="20261206"):
    import caveclient
    from cloudvolume import CloudVolume
    from faab import synsnap
    from faab.clients.cave import DATASTACK, throttle
    d = run_dir(run)
    T = pd.read_csv(os.path.join(d, "cartridges_tiles.tsv"), sep="\t")
    p = os.path.join(d, "cartridges.pkl")
    cache = pickle.load(open(p, "rb")) if os.path.exists(p) else {"slabs": {}, "sv2root": {}}
    tag = json.load(open(os.path.join(d, "meta.json")))["tag"]
    when = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None).tags().set_index("tag").loc[tag].timestamp.to_pydatetime()
    cache["tag"], cache["when"] = tag, when
    client = caveclient.CAVEclient(DATASTACK)
    vol = CloudVolume(client.info.segmentation_source(), use_https=True, agglomerate=False, progress=False,
                      fill_missing=True, bounded=False, mip=1)
    res = np.array(vol.resolution, float)
    off, cs = np.array(vol.meta.voxel_offset(1), int), np.array(vol.meta.chunk_size(1), int)
    print(f"{len(T)} slabs; roots asked at checkpoint {tag} ({when:%Y-%m-%d %H:%M} UTC); {len(cache['slabs'])} cached",
          flush=True)
    t_all = time.time()
    for i, r in T.reset_index(drop=True).iterrows():
        key = (r.tile, float(r.depth))
        if key in cache["slabs"]:
            continue
        c = np.array([r.cx, r.cy, r.cz])
        a, e1, e2 = np.array([r.ax, r.ay, r.az]), np.array([r.e1x, r.e1y, r.e1z]), np.array([r.e2x, r.e2y, r.e2z])
        t0 = time.time()
        sl = TR.slim(TR.read_slab(vol, res, off, cs, c, a, e1, e2, 0.0))
        sl.update(centre=c, a=a, e1=e1, e2=e2, tile=r.tile, depth=float(r.depth))
        cache["slabs"][key] = sl
        print(f"  slab {i + 1} / {len(T)} tile {r.tile} depth {r.depth:.2f}: {sl['chunks']} chunks, {len(sl['sv']):,} "
              f"named-size supervoxels, background {sl['background']:.0%} ({time.time() - t0:.0f} s; "
              f"{(time.time() - t_all) / 60:.0f} min in all)", flush=True)
        if (i + 1) % 5 == 0:
            pickle.dump(cache, open(p, "wb"))
    pickle.dump(cache, open(p, "wb"))
    sv2root = cache["sv2root"]
    need = sorted({int(v) for sl in cache["slabs"].values() for v in sl["sv"] if int(v) not in sv2root})
    print(f"supervoxels to name: {len(need):,} ({-(-len(need) // 50000)} get_roots calls, {CAVE_GAP:.0f} s apart)",
          flush=True)
    t = time.time() - CAVE_GAP
    for i in range(0, len(need), 50000):
        chunk = np.array(need[i:i + 50000], dtype=np.int64)
        for attempt in (1, 2):
            t = throttle(t, CAVE_GAP)
            try:
                roots = np.asarray(client.chunkedgraph.get_roots(chunk, timestamp=when)).astype(np.int64)
                break
            except Exception as e:
                print(f"  get_roots attempt {attempt} failed: {str(e)[:100]}", flush=True)
                if attempt == 2:
                    pickle.dump(cache, open(p, "wb"))
                    sys.exit("CAVE did not answer twice: stopped (slabs and names so far are cached; rerun later)")
                time.sleep(180)
        sv2root.update(zip(chunk.tolist(), roots.tolist()))
        if (i // 50000) % 5 == 4:
            pickle.dump(cache, open(p, "wb"))
        print(f"  named {min(i + 50000, len(need)):,} / {len(need):,}", flush=True)
    pickle.dump(cache, open(p, "wb"))
    print(f"cached {p} ({(time.time() - t_all) / 60:.0f} min)")


if __name__ == "__main__":
    {"tiles": tiles, "fetch": fetch}[sys.argv[1]](*sys.argv[2:])
