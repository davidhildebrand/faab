"""Which unattached pieces TOUCH the right CT1? A list for a proofreader (David 2026-12-10: "a ng link with the R side
CT1 neuron and the touching/contacting 80 largest segments in the same view for me to ask a proofreader to look at").

Everything in the T4 / T5 dendrite layers touches CT1 somewhere, so 'touching' alone would list unrelated neurons.
The pool is therefore the unattached segments with CT1's wiring pattern from ct1_orphans.py (small or mid-size, not
T4 / T5, reciprocal with >= 3 T4 / T5 dendrites, >= 2 synapses each way): 3,716 in the medulla + 4,547 in the lobula.
Of these, the ones that share a membrane face with CT1, largest first ('size' = synapses in the whole dataset; no
volume is known without one CAVE call per segment).
  near    per candidate: its synapse sites against all CT1 synapse sites (local snapshot); the closest pair, kept
          when <= DMAX um apart. Candidates by size, the NCHECK largest go on.
  fetch   a BOX um cube of the segmentation (mip 1, 32 x 32 x 45 nm, from cloud storage) around the middle of each
          closest pair: every pair of supervoxels that share a voxel face (or face each other across <= GAP empty
          voxels), with the number of faces and their mean position. Supervoxels -> roots at the scan's checkpoint
          with ONE throttled CAVE call per 50,000 (read-only; on an error: wait, one retry, then stop; cached).
  link    touching = >= MINF faces between the candidate and CT1 in its box. The N largest; root ids brought up to
          date (is_latest_roots, one call; get_latest_roots for the few that changed); a README-scene link with CT1,
          the pieces by layer, a point at each contact, and the CT1-like cell as a hidden layer (a piece may be its).
LIMITS: contact is looked for in ONE small box per candidate, where its synapses come closest to CT1's, so a piece
that touches CT1 only elsewhere is missed; a detached T4 / T5 dendrite twig also has CT1's wiring pattern and also
touches CT1 (ct1_orphans.py), so the list is 'look here', not 'merge these'.
Writes figures/motion/<run>/ct1_contacts_plan.tsv, ct1_contacts.pkl (cache), ct1_contacts_<mode>.tsv, and in tmp/ the link
spec + long link.
Two rankings (MODE): 'largest' = the largest candidates that touch CT1 (what was asked; they turn out to be mostly
small whole neurons just under the size limit, with ~4% of their synapses on T4 / T5 dendrites); 'wired' = only
candidates wired and placed like a piece of CT1 (wired()), largest first.
Usage: ct1_contacts.py near RUN SCAN.parquet | fetch RUN SCAN.parquet [NCHECK MODE] | link RUN SCAN.parquet [N MODE] [nocheck]
(nocheck = no CAVE call for current root ids: the link carries the checkpoint's ids)"""
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import VOX, run_dir  # noqa: E402
from ct1_orphans import CT1_RUN  # noqa: E402
from t2t3_search import carry  # noqa: E402
from faab import ol_meshes, synsnap  # noqa: E402
from faab.config import TMP  # noqa: E402

DMAX = 1.2      # um: closest candidate site to a CT1 site, to be looked at
BOX = 2.0       # um: side of the segmentation cube
GAP = 2         # voxels of background two segments may face each other across
MINF = 10       # voxel faces (>= ~0.01 um2) to call it touching
NCHECK = 300    # candidates looked at, largest first
VIEW = np.array([16.0, 16.0, 45.0])   # nm: the viewer's voxel


ONE, SHARE, BOTH = 0.9, 0.10, 4   # a CT1 piece: in one layer's neuropil, wired mostly with T4 / T5, both ways
BAL = 0.33                        # ... and balanced: the smaller direction >= a third of the larger (CT1: 0.6-1.0)


def wired(K):
    """wired and placed like a piece of CT1 (CT1 itself: all synapses in the medulla + lobula, 12-18% of a layer's
    with the census T4 / T5 dendrites, both ways), not like a small whole neuron that only passes"""
    bal = K[["from_t45", "to_t45"]].min(axis=1) / K[["from_t45", "to_t45"]].max(axis=1).clip(lower=1)
    return (K.one_layer >= ONE) & (K.with_t45_share >= SHARE) & (K.both_ways >= BOTH) & (bal >= BAL)


def pick(plan, mode, ncheck):
    return (plan[plan.wired] if mode == "wired" else plan).head(ncheck)


def load(run, scan):
    R = pd.read_parquet(scan).set_index("root")
    S = pq.read_table(scan.replace(".parquet", "_syn.parquet")).to_pandas()
    new = carry(run, S)
    return R, S, int(new[CT1_RUN["CT1"]]), int(new[CT1_RUN["CT1-like"]])


def near(run, scan):
    d = run_dir(run)
    R, S, ct1, like = load(run, scan)
    K = []
    for reg, name in (("ME", "T4"), ("LO", "T5")):
        k = pd.read_csv(os.path.join(d, f"ct1_orphans_{reg}.tsv"), sep="\t")
        K.append(pd.DataFrame({"root": k.root.astype("int64"), "layer": reg, "size": k["size"], "both_ways": k.both_ways,
                               "from_t45": k[f"from_{name}"], "to_t45": k[f"to_{name}"], "t45_cells": k[f"{name}_cells"]}))
    K = pd.concat(K).sort_values("both_ways", ascending=False)
    lay = K.groupby("root").layer.agg(lambda s: " + ".join(sorted(set(s))))
    K = K.drop_duplicates("root").set_index("root")
    K["layer"] = lay
    print(f"checkpoint {R.checkpoint.iloc[0]}: CT1 {ct1}, CT1-like {like}; {len(K):,} candidate segments "
          f"({(K.layer == 'ME').sum():,} medulla, {(K.layer == 'LO').sum():,} lobula, {(K.layer == 'LO + ME').sum():,} both)")
    cand = set(K.index)
    pre_c, post_c = S.pre_root.isin(cand).to_numpy(), S.post_root.isin(cand).to_numpy()
    is1 = ((S.pre_root == ct1) | (S.post_root == ct1)).to_numpy()
    is2 = ((S.pre_root == like) | (S.post_root == like)).to_numpy()
    E = S[pre_c | post_c | is1 | is2]
    snap = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None)
    st = snap.static(E.id.to_numpy(), columns=["pre_x", "pre_y", "pre_z"]).set_index("id")
    P = st.loc[E.id.to_numpy(), ["pre_x", "pre_y", "pre_z"]].to_numpy(float) * VOX
    a, b = is1[pre_c | post_c | is1 | is2], is2[pre_c | post_c | is1 | is2]
    t1, t2 = cKDTree(P[a]), cKDTree(P[b])
    print(f"   CT1 synapse sites {a.sum():,}, CT1-like {b.sum():,}")
    owner = np.where(E.pre_root.isin(cand).to_numpy(), E.pre_root.to_numpy(), -1)
    own2 = np.where(E.post_root.isin(cand).to_numpy(), E.post_root.to_numpy(), -1)
    G = pd.concat([pd.DataFrame({"root": owner, "k": np.arange(len(E))}), pd.DataFrame({"root": own2, "k": np.arange(len(E))})])
    G = G[G.root >= 0]
    dd, jj = t1.query(P[G.k.to_numpy()])
    G["d"], G["j"] = dd, jj
    G["d_like"] = t2.query(P[G.k.to_numpy()])[0]
    best = G.sort_values("d").drop_duplicates("root").set_index("root")
    K["sites"] = G.groupby("root").size()
    K["d_ct1"] = best.d
    K["d_like"] = G.groupby("root").d_like.min()
    mid = (P[best.k.to_numpy()] + P[a][best.j.to_numpy()]) / 2
    for c, col in enumerate("xyz"):
        K[col] = pd.Series(mid[:, c], index=best.index)
    K["direct_synapses"] = pd.concat([S[pre_c & (S.post_root == ct1).to_numpy()].groupby("pre_root").size(),
                                      S[post_c & (S.pre_root == ct1).to_numpy()].groupby("post_root").size()]).groupby(level=0).sum()
    K["direct_synapses"] = K.direct_synapses.fillna(0).astype(int)
    tot = (R.n_in + R.n_out).reindex(K.index).to_numpy(float).clip(min=1)
    K["with_t45_share"] = ((K.from_t45 + K.to_t45) / K["size"].clip(lower=1)).clip(upper=1)
    for r in ("ME_R", "LO_R", "LOP_R", "LA_R"):
        K[f"share_{r}"] = (R[f"in_{r}"] + R[f"out_{r}"]).reindex(K.index).to_numpy(float) / tot
    K["one_layer"] = K[["share_ME_R", "share_LO_R"]].max(axis=1)
    K["wired"] = wired(K)
    s1 = float(R.n_in[ct1] + R.n_out[ct1])
    print(f"   CT1 itself: {float(R.in_ME_R[ct1] + R.out_ME_R[ct1]) / s1:.0%} of its synapses in the medulla, "
          f"{float(R.in_LO_R[ct1] + R.out_LO_R[ct1]) / s1:.0%} in the lobula")
    ok = K.d_ct1 <= DMAX
    print(f"   wired and placed like a CT1 piece (>= {ONE:.0%} of its synapses in the medulla or in the lobula, >= "
          f"{SHARE:.0%} of them with T4 / T5 dendrites, >= {BOTH} each way, the smaller direction >= {BAL:.0%} of the larger):{K.wired.sum():,} of {len(K):,}; within reach "
          f"{(K.wired & ok).sum():,}; their size: " + ", ".join(
              f"{q:.0%} {v:.0f}" for q, v in K[K.wired & ok]["size"].quantile([0.5, 0.9, 0.99, 1.0]).items()))
    print(f"   closest site to a CT1 site: median {K.d_ct1.median():.2f} um; within {DMAX} um: {ok.sum():,} of {len(K):,} "
          f"({ok.mean():.0%}); with a synapse with CT1 itself: {(K.direct_synapses > 0).sum():,}")
    print("   size (synapses) of the candidates within reach: " + ", ".join(
        f"{q:.0%} {v:.0f}" for q, v in K[ok]["size"].quantile([0.5, 0.9, 0.99, 1.0]).items()))
    plan = K[ok].sort_values("size", ascending=False)
    plan.reset_index().to_csv(os.path.join(d, "ct1_contacts_plan.tsv"), sep="\t", index=False)
    print(f"   written ct1_contacts_plan.tsv ({len(plan):,} candidates, largest first; fetch looks at the first {NCHECK})")


def faces(arr, gap=GAP):
    """DataFrame(a, b, n, x, y, z): every pair of different non-zero labels that share a voxel face or face each other
    across <= gap zero voxels; n faces, mean position in voxels of the box"""
    out = []
    for ax in range(3):
        n = arr.shape[ax]
        for s in range(1, gap + 2):
            sl = lambda i0, i1: tuple(slice(i0, i1) if q == ax else slice(None) for q in range(3))  # noqa: E731
            A, B = arr[sl(0, n - s)], arr[sl(s, n)]
            m = (A != B) & (A != 0) & (B != 0)
            for k in range(1, s):
                m &= arr[sl(k, n - s + k)] == 0
            if not m.any():
                continue
            idx = np.argwhere(m).astype(float)
            idx[:, ax] += s / 2.0
            lo, hi = np.minimum(A[m], B[m]), np.maximum(A[m], B[m])
            out.append(pd.DataFrame({"a": lo.astype(np.int64), "b": hi.astype(np.int64), "x": idx[:, 0], "y": idx[:, 1], "z": idx[:, 2]}))
    if not out:
        return pd.DataFrame(columns=["a", "b", "n", "x", "y", "z"])
    F = pd.concat(out)
    g = F.groupby(["a", "b"])
    return g[["x", "y", "z"]].mean().assign(n=g.size()).reset_index()


def fetch(run, scan, ncheck=NCHECK, mode="largest"):
    import caveclient
    from cloudvolume import CloudVolume
    from faab.clients.cave import DATASTACK, throttle
    d = run_dir(run)
    plan = pick(pd.read_csv(os.path.join(d, "ct1_contacts_plan.tsv"), sep="\t"), mode, ncheck)
    p = os.path.join(d, "ct1_contacts.pkl")
    cache = pickle.load(open(p, "rb")) if os.path.exists(p) else {"boxes": {}, "sv2root": {}}
    tag = pd.read_parquet(scan, columns=["checkpoint"]).checkpoint.iloc[0]
    when = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None).tags().set_index("tag").loc[tag].timestamp.to_pydatetime()
    cache["tag"], cache["when"] = tag, when
    client = caveclient.CAVEclient(DATASTACK)
    vol = CloudVolume(client.info.segmentation_source(), use_https=True, agglomerate=False, progress=False,
                      fill_missing=True, bounded=False, mip=1)
    res = np.array(vol.resolution, float)
    half = np.round(BOX / 2 * 1000.0 / res).astype(int)
    print(f"boxes of {2 * half} voxels at {res.astype(int).tolist()} nm; roots asked at checkpoint {tag} ({when:%Y-%m-%d %H:%M} UTC)")
    t0 = time.time()
    for k, r in enumerate(plan.itertuples()):
        if r.root in cache["boxes"]:
            continue
        c = np.round(np.array([r.x, r.y, r.z]) * 1000.0 / res).astype(int)
        lo, hi = c - half, c + half
        arr = None
        for attempt in range(3):
            try:
                arr = np.asarray(vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]).squeeze()
                break
            except Exception as e:
                print(f"  cutout for {r.root} attempt {attempt + 1} failed: {str(e)[:80]}", flush=True)
                time.sleep(10)
        if arr is None:
            continue
        sv, cnt = np.unique(arr, return_counts=True)
        F = faces(arr)
        F[["x", "y", "z"]] = (F[["x", "y", "z"]].to_numpy(float) + lo) * res / 1000.0
        cache["boxes"][r.root] = dict(sv=sv[sv != 0].astype(np.int64), cnt=cnt[sv != 0], zero=float((arr == 0).mean()), faces=F)
        if (k + 1) % 25 == 0 or k == 0:
            print(f"  {k + 1} / {len(plan)} boxes ({time.time() - t0:.0f} s); last: {len(sv):,} supervoxels, {len(F):,} touching "
                  f"pairs, background {float((arr == 0).mean()):.0%}", flush=True)
            pickle.dump(cache, open(p, "wb"))
    pickle.dump(cache, open(p, "wb"))
    sv2root = cache["sv2root"]
    need = sorted({int(s) for b in cache["boxes"].values() for s in b["sv"] if int(s) not in sv2root})
    print(f"  supervoxels to name: {len(need):,} ({-(-len(need) // 50000)} CAVE calls)", flush=True)
    t = time.time() - 10
    for i in range(0, len(need), 50000):
        chunk = np.array(need[i:i + 50000], dtype=np.int64)
        for attempt in (1, 2):
            t = throttle(t, 5.0)
            try:
                roots = np.asarray(client.chunkedgraph.get_roots(chunk, timestamp=when)).astype(np.int64)
                break
            except Exception as e:
                print(f"  get_roots attempt {attempt} failed: {str(e)[:100]}", flush=True)
                if attempt == 2:
                    pickle.dump(cache, open(p, "wb"))
                    sys.exit("CAVE did not answer twice: stopped (the cutouts are cached; rerun later)")
                time.sleep(180)
        sv2root.update(zip(chunk.tolist(), roots.tolist()))
        pickle.dump(cache, open(p, "wb"))
    print(f"  cached {p}")


def contacts(run, scan):
    """the plan with, per candidate box: voxels of the candidate and of CT1, faces with CT1 / CT1-like, contact xyz"""
    d = run_dir(run)
    _, _, ct1, like = load(run, scan)
    plan = pd.read_csv(os.path.join(d, "ct1_contacts_plan.tsv"), sep="\t")
    cache = pickle.load(open(os.path.join(d, "ct1_contacts.pkl"), "rb"))
    m = cache["sv2root"]
    rows = []
    for r in plan.itertuples():
        b = cache["boxes"].get(r.root)
        if b is None:
            continue
        rt = np.array([m.get(int(s), 0) for s in b["sv"]], dtype=np.int64)
        vox = pd.Series(b["cnt"]).groupby(rt).sum()
        F = b["faces"]
        mb = pd.Series(rt, index=b["sv"])       # this box's supervoxels only (mapping with the whole dict is slow)
        ra, rb = mb.reindex(F.a.to_numpy()).fillna(0).astype(np.int64).to_numpy(), mb.reindex(F.b.to_numpy()).fillna(0).astype(np.int64).to_numpy()
        ra, rb = pd.Series(ra, index=F.index), pd.Series(rb, index=F.index)
        row = dict(root=r.root, vox_piece=int(vox.get(r.root, 0)), vox_ct1=int(vox.get(ct1, 0)), background=b["zero"])
        for nm, x in (("ct1", ct1), ("like", like)):
            hit = ((ra == r.root) & (rb == x)) | ((rb == r.root) & (ra == x))
            row[f"faces_{nm}"] = int(F.n[hit].sum())
            if nm == "ct1" and hit.any():
                w = F.n[hit].to_numpy(float)
                row.update({f"c{c}": float((F[c][hit].to_numpy(float) * w).sum() / w.sum()) for c in "xyz"})
        rows.append(row)
    return plan.merge(pd.DataFrame(rows), on="root"), ct1, like


C_TAG = {}


def link(run, scan, n=80, mode="largest", check=True):
    C_TAG["tag"] = pd.read_parquet(scan, columns=["checkpoint"]).checkpoint.iloc[0]
    import caveclient
    from faab.clients.cave import DATASTACK, throttle
    d = run_dir(run)
    C, ct1, like = contacts(run, scan)
    if mode == "wired":
        C = C[C.wired]
    C["touch"] = C.faces_ct1 >= MINF
    print(f"{len(C):,} candidates looked at (largest first; sizes {C['size'].max()} to {C['size'].min()} synapses); background "
          f"voxels in the boxes: median {C.background.median():.0%}")
    print(f"   the candidate is in its box: {(C.vox_piece > 0).mean():.0%}; CT1 is in the box: {(C.vox_ct1 > 0).mean():.0%}; "
          f"touching CT1 (>= {MINF} faces): {C.touch.sum():,} ({C.touch.mean():.0%}); faces of those: median "
          f"{C.faces_ct1[C.touch].median():.0f}; also touching the CT1-like cell: {(C.touch & (C.faces_like >= MINF)).sum():,}; "
          f"touching only CT1-like: {(~C.touch & (C.faces_like >= MINF)).sum():,}")
    T = C[C.touch].sort_values("size", ascending=False).head(n).copy()
    print(f"   the {len(T)} largest touching pieces: size {T['size'].max()} to {T['size'].min()} synapses; "
          + ", ".join(f"{k} {v}" for k, v in T.layer.value_counts().items())
          + f"; with a synapse with CT1 itself {(T.direct_synapses > 0).sum()}")
    sys.stdout.flush()
    ids = np.array([ct1, like] + T.root.tolist(), dtype=np.int64)
    now = dict(zip(ids.tolist(), ids.tolist()))
    latest = np.ones(len(ids), bool)
    if check:
        client = caveclient.CAVEclient(DATASTACK)
        t = throttle(time.time() - 10, 5.0)
        latest = np.asarray(client.chunkedgraph.is_latest_roots(ids))
        print(f"   root ids still current: {int(latest.sum())} of {len(ids)}", flush=True)
    else:
        print(f"   root ids NOT checked against CAVE: they are the ones of checkpoint {C_TAG.get('tag', '?')}", flush=True)
    for r in ids[~latest].tolist():
        t = throttle(t, 5.0)
        new = np.asarray(client.chunkedgraph.get_latest_roots(r)).astype(np.int64).tolist()
        now[r] = new[0] if len(new) == 1 else -1      # split into several: left out, listed below
        print(f"      {r} -> {new}")
    T["root_now"] = T.root.map(now)
    T = T[T.root_now > 0]
    T = T[~T.root_now.isin([now[ct1], now[like]])]        # merged into CT1 / CT1-like since the checkpoint
    T = T.drop_duplicates("root_now")
    pts = np.round(T[["cx", "cy", "cz"]].to_numpy(float) * 1000.0 / VIEW).astype(int)
    T["contact_xyz"] = [" ".join(str(v) for v in q) for q in pts]
    T["contact_um2"] = T.faces_ct1 * 0.032 * 0.045            # rough: a face is ~32 x 45 nm (x / y faces), less in z
    cols = ["root_now", "layer", "size", "from_t45", "to_t45", "t45_cells", "direct_synapses", "faces_ct1", "faces_like", "contact_xyz"]
    T[cols].rename(columns={"root_now": "root", "size": "synapses", "from_t45": "from_T4T5_dendrites", "to_t45": "to_T4T5_dendrites",
                            "t45_cells": "T4T5_cells", "direct_synapses": "synapses_with_CT1", "faces_ct1": "contact_faces_CT1",
                            "faces_like": "contact_faces_CT1_like"}).to_csv(os.path.join(d, f"ct1_contacts_{mode}.tsv"), sep="\t", index=False)
    me = T[T.layer.str.contains("ME")]
    lo = T[~T.layer.str.contains("ME")]
    home = pts[np.argmin(np.linalg.norm(pts - np.median(pts[T.layer.str.contains("ME").to_numpy()], axis=0), axis=1))]
    neurons = [{"name": "CT1 (right side)", "color": "#0072B2", "ids": [str(now[ct1])]}]
    for g, nm, col in ((me, "medulla", "#E69F00"), (lo, "lobula", "#CC79A7")):
        if len(g):
            neurons.append({"name": (f"unattached pieces wired like CT1 and touching it, {nm} ({len(g)})" if mode == "wired"
                                     else f"largest unattached segments touching CT1, {nm} ({len(g)})"), "color": col,
                            "ids": [str(r) for r in g.root_now]})
    neurons.append({"name": "CT1-like cell (a separate cell, hidden)", "color": "#56B4E9", "ids": [str(now[like])], "visible": False})
    spec = {"neurons": neurons,
            "annotations": [{"name": f"where each piece touches CT1 ({len(T)} points)", "color": "#F0E442",
                             "points": [[int(v) for v in q] for q in pts]}],
            "meshes": [{"kind": "OL", "segments": ["21", "22", "23", "24"]}], "layout": "xy-3d", "image": True,
            "position": [int(v) for v in home], "scale": 14000, "compact": True, "select": neurons[1]["name"],
            "out": os.path.join(TMP, f"{run}_ct1_contacts_{mode}_ng.txt")}
    p = os.path.join(TMP, f"{run}_ct1_contacts_{mode}_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(ol_meshes.__file__), "nglink.py"), p],
                   cwd=os.path.dirname(TMP.rstrip("/")), check=True, capture_output=True)
    print(f"   in the link: CT1 {now[ct1]}, {len(me)} medulla + {len(lo)} lobula pieces; written ct1_contacts_{mode}.tsv; link "
          f"{spec['out']} ({len(open(spec['out']).read()):,} characters)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "near":
        near(a[1], a[2])
    elif len(a) >= 3 and a[0] == "fetch":
        fetch(a[1], a[2], int(a[3]) if len(a) > 3 else NCHECK, a[4] if len(a) > 4 else "largest")
    elif len(a) >= 3 and a[0] == "link":
        link(a[1], a[2], int(a[3]) if len(a) > 3 else 80, a[4] if len(a) > 4 else "largest", check="nocheck" not in a)
    else:
        sys.exit(__doc__)
