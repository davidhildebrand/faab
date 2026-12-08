"""Every cell's synapse counts per optic-lobe neuropil, both sides, from the local synapse snapshot (network-free apart
from the snapshot's own refresh; no CAVE calls). Generalizes t4t5_lop_scan.py (which only kept cells with right
lobula plate output). David 2026-12-08: rerun the T4/T5 -> descending-neuron convergence test with all T4/T5
candidates, and look for T2 / T3-like cells.
Each synapse is placed once, by its presynaptic site (pre and post sites are ~0.1 um apart), in the first of LA / ME /
LO / LOP (R, L) that holds it. Per root at the newest checkpoint: n_out, n_in (whole dataset, self-synapses and root 0
dropped) and out_<neuropil>, in_<neuropil>. Also flags the fly-calibrated T4/T5 rule on each side
(t4t5_R / t4t5_L: >= 50% of outputs in LOP and more inputs in ME + LO than in LOP, >= MIN_OUT outputs).
Writes figures/t4t5/<stamp>_ol_roi_scan.parquet and <stamp>_ol_roi_scan_syn.parquet (synapse id -> neuropil code, the
synapses inside any of the eight neuropils). Usage: python -u ol_roi_scan.py"""
import os
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from faab import ol_meshes, synsnap
from faab.config import FIGURES
from faab.partners.sheet import utc_stamp

VOX = np.array([0.016, 0.016, 0.045])  # um per voxel
LABS = list(ol_meshes.FINE)
MIN_OUT = 20
CHUNK = 2_000_000


def bbox_vox(label, pad_um=2.0):
    v, _ = ol_meshes.mesh(label)
    v = np.asarray(v, float) / 1000.0
    return (v.min(0) - pad_um) / VOX, (v.max(0) + pad_um) / VOX


def main():
    t0 = time.time()
    stamp = utc_stamp()
    snap = synsnap.Snapshot()
    snap._refresh("latest")
    tag = snap.at("latest")
    A = snap.load(tag)["pre"]
    pre, post, sid = A["pre_root"], A["post_root"], A["id"]
    keep = (pre != post) & (pre != 0) & (post != 0)
    pre, post, sid = pre[keep], post[keep], sid[keep]
    print(f"checkpoint {tag}: {len(pre):,} synapses ({time.time() - t0:.0f} s)", flush=True)
    st = pq.read_table(os.path.join(snap.root, "static.parquet"), columns=["id", "pre_x", "pre_y", "pre_z"])
    sids = st["id"].to_numpy()
    idx = np.searchsorted(sids, sid)
    assert np.array_equal(sids[idx], sid), "synapse ids missing from static.parquet"
    P = np.stack([st[f"pre_{k}"].to_numpy()[idx] for k in "xyz"], axis=1).astype(np.float32)
    del st, sids, idx
    code = np.full(len(P), -1, np.int8)
    for j, lab in enumerate(LABS):
        lo, hi = bbox_vox(lab)
        m = np.where((code < 0) & np.all((P >= lo) & (P <= hi), axis=1))[0]
        n_in = 0
        for a in range(0, len(m), CHUNK):
            part = m[a:a + CHUNK]
            got = ol_meshes.assign(P[part].astype(float) * VOX, [lab]) == lab
            code[part[got]] = j
            n_in += int(got.sum())
        print(f"  {lab}: {len(m):,} in its box, {n_in:,} inside ({time.time() - t0:.0f} s)", flush=True)
    del P
    ro, no = np.unique(pre, return_counts=True)
    ri, ni = np.unique(post, return_counts=True)
    roots = np.union1d(pre[code >= 0], post[code >= 0])
    d = pd.DataFrame(index=pd.Index(roots, name="root"))
    d["n_out"] = pd.Series(no, index=ro).reindex(d.index).fillna(0).astype(int)
    d["n_in"] = pd.Series(ni, index=ri).reindex(d.index).fillna(0).astype(int)
    for j, lab in enumerate(LABS):
        m = code == j
        r, n = np.unique(pre[m], return_counts=True)
        d[f"out_{lab}"] = pd.Series(n, index=r).reindex(d.index).fillna(0).astype(int)
        r, n = np.unique(post[m], return_counts=True)
        d[f"in_{lab}"] = pd.Series(n, index=r).reindex(d.index).fillna(0).astype(int)
    for s in "RL":
        share = d[f"out_LOP_{s}"] / d.n_out.clip(lower=1)
        d[f"t4t5_{s}"] = ((share >= 0.5) & (d[f"in_ME_{s}"] + d[f"in_LO_{s}"] > d[f"in_LOP_{s}"]) & (d.n_out >= MIN_OUT))
        p = d[d[f"t4t5_{s}"]]
        print(f"T4/T5 rule, side {s}: {len(p):,} cells (T4-like {(p[f'in_ME_{s}'] >= p[f'in_LO_{s}']).sum():,}, "
              f"T5-like {(p[f'in_ME_{s}'] < p[f'in_LO_{s}']).sum():,})")
    d["checkpoint"] = tag
    base = os.path.join(FIGURES, "t4t5", f"{stamp}_ol_roi_scan")
    d.reset_index().to_parquet(base + ".parquet", index=False)
    m = code >= 0
    pq.write_table(pa.table({"id": sid[m], "pre_root": pre[m], "post_root": post[m], "roi": code[m]}),
                   base + "_syn.parquet", compression="zstd")
    print(f"roots with a synapse in an optic-lobe neuropil: {len(d):,}; synapses placed {int(m.sum()):,}")
    print(f"neuropil codes: {dict(enumerate(LABS))}")
    print(f"written {base}.parquet and {base}_syn.parquet ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
