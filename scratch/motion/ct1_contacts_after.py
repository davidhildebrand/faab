"""What became of the 'wired like CT1' fragments after a proofreader went through them?
(Anish Kharal 2026-12-11: "None of the 80 fragments could be attached to the CT1. Most of the fragments extend to
another neuron." David: "Could it be that these 80 fragments are actually T4/T5 orphan fragments that make it look
like the CT1 is incomplete because they are not connected to predicted T4/T5 cells?")

Each fragment of ct1_contacts_wired.tsv (roots of the scan's checkpoint) is carried to the NEWEST synapse-snapshot
checkpoint by the synapse ids it held, and the object it is part of now is described: grown or not; is it CT1 /
CT1-like, a census T4 / T5 cell, or another object; where that object's synapses are (medulla, lobula, lobula plate:
a T4 / T5 has its outputs in the lobula plate). No CAVE calls (the snapshot pulls its new checkpoints).
Writes figures/motion/<run>/ct1_contacts_after.tsv.
Usage: ct1_contacts_after.py RUN SCAN.parquet"""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import VOX, run_dir  # noqa: E402
from ct1_contacts import load  # noqa: E402
from faab import ol_meshes, synsnap  # noqa: E402


def main(run, scan):
    d = run_dir(run)
    W = pd.read_csv(os.path.join(d, "ct1_contacts_wired.tsv"), sep="\t")
    R, S, ct1, like = load(run, scan)
    old_tag = R.checkpoint.iloc[0]
    frag = W.root.astype("int64").to_numpy()
    t45 = R.index[R.t4t5_R].to_numpy()
    snap = synsnap.Snapshot()
    snap._refresh("latest")
    tag = snap.at("latest")
    H = snap.load(tag)
    print(f"fragments: {len(frag)} (roots of checkpoint {old_tag}); newest checkpoint {tag} ({snap.tags().set_index('tag').loc[tag].timestamp:%Y-%m-%d %H:%M} UTC)")
    keep = np.r_[frag, t45, [ct1, like]]
    So = S[S.pre_root.isin(keep) | S.post_root.isin(keep)]
    m = np.isin(H["pre"]["id"], So.id.to_numpy())
    now = pd.DataFrame({"id": H["pre"]["id"][m], "pre_now": H["pre"]["pre_root"][m], "post_now": H["pre"]["post_root"][m]})
    M = So.merge(now, on="id", how="inner")

    def carry(roots):
        """old root -> (root now, share of its synapses that are there)"""
        a = pd.concat([M[M.pre_root.isin(roots)][["pre_root", "pre_now"]].set_axis(["old", "new"], axis=1),
                       M[M.post_root.isin(roots)][["post_root", "post_now"]].set_axis(["old", "new"], axis=1)])
        t = a.groupby(["old", "new"]).size().rename("w").reset_index().sort_values("w", ascending=False)
        n = a.groupby("old").size()
        top = t.drop_duplicates("old").set_index("old")
        return top.new.astype("int64"), (top.w / n.reindex(top.index)).rename("share")

    new_f, share_f = carry(frag)
    new_t, _ = carry(t45)
    new_c, _ = carry([ct1, like])
    t45_now = set(new_t.tolist())
    ct_now = {int(new_c.get(ct1, -1)): "CT1", int(new_c.get(like, -1)): "CT1-like"}

    def count(side, roots):
        A = H[side][f"{side}_root"]
        r = np.asarray(roots, dtype=np.int64)
        return np.searchsorted(A, r, "right") - np.searchsorted(A, r, "left")

    T = pd.DataFrame({"root_then": frag, "layer": W.layer.to_numpy(), "synapses_then": W.synapses.to_numpy()})
    T["root_now"] = T.root_then.map(new_f)
    T["kept_together"] = T.root_then.map(share_f)
    T = T[T.root_now.notna()].copy()
    T["root_now"] = T.root_now.astype("int64")
    T["synapses_now"] = count("pre", T.root_now) + count("post", T.root_now)
    T["grew"] = T.synapses_now / T.synapses_then
    T["same_object_as"] = T.groupby("root_now").root_now.transform("size") - 1
    T["is"] = [ct_now.get(r, "census T4 / T5" if r in t45_now else "") for r in T.root_now]
    # where the object's synapses are now
    uniq = T.root_now.unique()
    out = snap.synapses(pre=uniq, when=tag)
    inn = snap.synapses(post=uniq, when=tag)
    st = snap.static(np.r_[out.id.to_numpy(), inn.id.to_numpy()], columns=["pre_x", "pre_y", "pre_z"]).set_index("id")
    regs = ["LA_R", "ME_R", "LO_R", "LOP_R"]
    for name, df, key in (("out", out, "pre_root"), ("in", inn, "post_root")):
        P = st.loc[df.id.to_numpy(), ["pre_x", "pre_y", "pre_z"]].to_numpy(float) * VOX
        lab = np.asarray(ol_meshes.assign(P, regs), dtype=object)
        g = pd.DataFrame({"root": df[key].to_numpy(), "reg": lab})
        tot = g.groupby("root").size()
        T[f"n_{name}"] = T.root_now.map(tot).fillna(0).astype(int)
        for r in regs:
            T[f"{name}_{r}"] = T.root_now.map(g[g.reg == r].groupby("root").size() / tot).fillna(0.0)
    # a T4 / T5 by its shape: outputs in the lobula plate, inputs in the medulla (T4) or lobula (T5)
    T["like"] = np.where(T["is"] != "", T["is"],
                         np.where((T.out_LOP_R >= 0.3) & (T.in_ME_R >= 0.5), "T4-like (outputs in the lobula plate)",
                                  np.where((T.out_LOP_R >= 0.3) & (T.in_LO_R >= 0.5), "T5-like (outputs in the lobula plate)",
                                           np.where(T.grew >= 1.5, "another object, larger now", "unchanged fragment"))))
    T.assign(root_then=T.root_then.astype(str), root_now=T.root_now.astype(str)).to_csv(os.path.join(d, "ct1_contacts_after.tsv"), sep="\t", index=False)
    print(f"   carried: {len(T)} of {len(frag)}; unchanged (same size within 10%): {int((T.grew.between(0.9, 1.1)).sum())}; larger now (>= 1.5 x): {int((T.grew >= 1.5).sum())} "
          f"(median {T[T.grew >= 1.5].grew.median():.1f} x, {T[T.grew >= 1.5].synapses_now.median():.0f} synapses); smaller (< 0.9 x): {int((T.grew < 0.9).sum())}")
    print("   what each fragment is part of now:")
    for k, g in T.groupby("like"):
        print(f"      {k:<42} {len(g):3d}   (objects: {g.root_now.nunique()}; synapses now, median {g.synapses_now.median():.0f}; outputs in the lobula plate "
              f"{g.out_LOP_R.median():.0%}, inputs in the medulla {g.in_ME_R.median():.0%}, lobula {g.in_LO_R.median():.0%})")
    big = T[T.grew >= 1.5].sort_values("synapses_now", ascending=False)
    print("   the grown ones (root now, synapses then -> now, outputs ME / LO / LOP, inputs ME / LO / LOP):")
    for r in big.itertuples():
        print(f"      {r.root_now}  {r.layer}  {r.synapses_then} -> {r.synapses_now}  out {r.out_ME_R:.0%} / {r.out_LO_R:.0%} / {r.out_LOP_R:.0%}  in {r.in_ME_R:.0%} / "
              f"{r.in_LO_R:.0%} / {r.in_LOP_R:.0%}  {r.like}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
