"""Is the Aedes CT1 incomplete, or really sparse? (follow-up of ct1_terminals.py; David 2026-12-09: "Please do run the
check to look for orphan fragments with CT1's wiring pattern.")

CT1's wiring pattern at the T4 / T5 dendrites: it is RECIPROCAL with them - the dendrites are presynaptic to it and
it is presynaptic to them. Fly reference (480 T4 / T5, optic-lobe:v1.1): 100% of T4 and of T5 have CT1 synapses, 99%
both ways; CT1 takes 14% of a T4 dendrite's outputs in the medulla and 11% of a T5 dendrite's in the lobula (the
rest: other T4 / T5 45%, Mi9, TmY, LT33, T2). The Aedes CT1 and CT1-like cells hold a site in only 63% / 72% of the
T4 / T5 dendrite layer (75% / 82% together). If the missing terminals exist but are not attached, they are small
segments that are reciprocal with several T4 / T5 dendrites.
LIMIT: reciprocity does not single out CT1. A detached T4 / T5 dendrite twig is also a small segment that is
reciprocal with T4 / T5 (they synapse onto each other), so the 'CT1-pattern segments' are candidates to look at, not
a count of missing CT1 terminals. What the check can say is how much of the dendrites' output reaches CT1 at all
(against the fly's share) and how much of the layer is unattached.

Per layer (medulla with the T4 candidates, lobula with the T5 candidates; all synapses of the layer from the optic-lobe
scan scratch/t4t5/ol_roi_scan.py at one checkpoint):
  outputs   every synapse a T4 / T5 dendrite makes in the layer, by its target: CT1, CT1-like, another T4 / T5, a large
            cell (>= BIG synapses in the whole dataset), a mid-size segment, a small segment (< SMALL)
  pattern   'CT1-pattern segments' = small or mid-size segments (not T4 / T5, not CT1 / CT1-like) that are reciprocal
            with the T4 / T5 dendrites: >= 2 synapses each way, with >= 3 T4 / T5 cells (a CT1 terminal serves every
            dendrite of its column); ranked by the smaller of the two counts
  where     the layer on a flat chart (as ct1_terminals.py: built on the dendrites' inputs) in 5 um squares, covered
            (a CT1 / CT1-like synapse in the square) or not: the dendrites' outputs by target in each kind of square
  per cell  each T4 / T5: reciprocal with CT1 / CT1-like? if not, with a CT1-pattern segment? neither?
Fly reference ('fly'): the targets of the outputs of 480 sampled T4 / T5 in ME(R) / LO(R), from neuPrint optic-lobe:v1.1
(one query, cached in figures/motion/fly/t45_out_roi.parquet).
Writes figures/motion/<run>/ct1_orphans_<ME|LO>.tsv (the CT1-pattern segments, most synapses with the dendrites first),
ct1_orphans_summary.tsv and a link spec + long link in tmp/ (CT1, CT1-like, the largest CT1-pattern segments of the
uncovered squares).
Usage: ct1_orphans.py aedes RUN SCAN.parquet | fly"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ct1_terminals as CT  # noqa: E402
import features as FT  # noqa: E402
from common import VOX, run_dir  # noqa: E402
from t2t3_search import carry  # noqa: E402
from faab import ol_meshes, synsnap  # noqa: E402
from faab.config import TMP  # noqa: E402

CT1_RUN = {"CT1": 648518347504540347, "CT1-like": 648518347459554843}  # roots in run 20261206 (v583)
BIG, SMALL = 1000, 200     # synapses (in + out, whole dataset): a large cell / a small segment
SQ = 5.0                   # um: side of a chart square
X = ["x", "y", "z"]


def classes(roots, size, ct1, like, t45):
    c = np.where(size >= BIG, "large cell", np.where(size >= SMALL, "mid-size segment", "small segment")).astype(object)
    r = np.asarray(roots)
    c[np.isin(r, list(t45))] = "T4 / T5"
    c[r == ct1] = "CT1"
    c[r == like] = "CT1-like"
    return c


def rec_one(o, i, roots):
    """the dendrite cells with any synapse (either way) with the given roots; o = dendrite -> X, i = X -> dendrite"""
    return set(o[o.post_root.isin(roots)].pre_root) | set(i[i.pre_root.isin(roots)].post_root)


def aedes(run, scan):
    d = run_dir(run)
    R = pd.read_parquet(scan).set_index("root")
    tag = R.checkpoint.iloc[0]
    S = pq.read_table(scan.replace(".parquet", "_syn.parquet")).to_pandas()
    labs = list(ol_meshes.FINE)
    new = carry(run, S)
    ct1, like = int(new[CT1_RUN["CT1"]]), int(new[CT1_RUN["CT1-like"]])
    size = (R.n_in + R.n_out)
    t45 = set(R.index[R.t4t5_R])
    T4 = set(R.index[R.t4t5_R & (R.in_ME_R >= R.in_LO_R)])
    T5 = t45 - T4
    print(f"checkpoint {tag}: CT1 {ct1} ({int(size[ct1]):,} synapses), CT1-like {like} ({int(size[like]):,}); T4 candidates "
          f"{len(T4):,}, T5 candidates {len(T5):,} (right side)")
    fr = FT.load_aedes(run)
    F, L = fr["faces"]["ME"], fr["lo"]
    snap = synsnap.Snapshot(auto_refresh=False, log=lambda *_: None)
    rows, link_ids, breakdown = [], [], []
    for reg, T, name in (("ME", T4, "T4"), ("LO", T5, "T5")):
        E = S[S.roi == labs.index(f"{reg}_R")]
        pre_t, post_t = E.pre_root.isin(T).to_numpy(), E.post_root.isin(T).to_numpy()
        o = E[pre_t]                                   # dendrite -> X (X may be a T4 / T5)
        i = E[post_t]                                  # X -> dendrite
        cc = E[E.pre_root.isin([ct1, like]) | E.post_root.isin([ct1, like])]   # every CT1 / CT1-like synapse here
        from_t = o.groupby("post_root").size()
        to_t = i.groupby("pre_root").size()
        nt = pd.concat([o[["post_root", "pre_root"]].set_axis(["x", "t"], axis=1),
                        i[["pre_root", "post_root"]].set_axis(["x", "t"], axis=1)]).drop_duplicates().groupby("x").size()
        Xr = pd.DataFrame({"from_t": from_t, "to_t": to_t, "cells": nt}).fillna(0).astype(int)
        Xr["size"] = size.reindex(Xr.index).fillna(0).astype(int).clip(lower=(Xr.from_t + Xr.to_t))
        Xr["cls"] = classes(Xr.index.to_numpy(), Xr["size"].to_numpy(), ct1, like, t45)
        pat = Xr.cls.isin(["small segment", "mid-size segment"]) & (Xr.from_t >= 2) & (Xr.to_t >= 2) & (Xr.cells >= 3)
        Xr["pattern"] = pat
        print(f"\n==== {reg}: {name} dendrites make {len(o):,} synapses and receive {len(i):,} in the layer")
        for nm, r in (("CT1", ct1), ("CT1-like", like)):
            if r in Xr.index:
                x = Xr.loc[r]
                print(f"   {nm}: receives {x.from_t:,} from {name}, gives {x.to_t:,}, {x.cells:,} {name} cells")
        A = o.assign(cls=o.post_root.map(Xr.cls), pat=o.post_root.map(Xr.pattern).fillna(False))
        tab = A.groupby("cls").size().rename("synapses").to_frame()
        tab["share"] = tab.synapses / len(A)
        tab["of_them_CT1_pattern"] = A[A.pat].groupby("cls").size().reindex(tab.index).fillna(0).astype(int)
        print(f"   where the {name} dendrites' outputs go:")
        print(tab.sort_values("synapses", ascending=False).round(3).to_string())
        n_pat = int(pat.sum())
        fly_share = {"T4": 0.14, "T5": 0.11}[name]
        got = float(tab.share.reindex(["CT1", "CT1-like"]).fillna(0).sum())
        print(f"   CT1 + CT1-like take {got:.1%} of the {name} dendrites' outputs; the fly's CT1 takes {fly_share:.0%}: "
              f"{got / fly_share:.0%} of the fly's share. Unattached (small + mid-size segments): "
              f"{float(tab.share.reindex(['small segment', 'mid-size segment']).fillna(0).sum()):.0%}")
        print(f"   CT1-pattern segments (small / mid-size, >= 2 synapses each way with >= 3 {name} cells): {n_pat:,}, "
              f"receiving {int(Xr.from_t[pat].sum()):,} and giving {int(Xr.to_t[pat].sum()):,} synapses; size median "
              f"{int(Xr['size'][pat].median()) if n_pat else 0} synapses, largest {int(Xr['size'][pat].max()) if n_pat else 0}")
        # ---- where: the layer's flat chart
        ids = np.unique(np.r_[o.id.to_numpy(), i.id.to_numpy(), cc.id.to_numpy()])
        st = snap.static(ids, columns=["pre_x", "pre_y", "pre_z"]).set_index("id")
        P3 = st.loc[ids, ["pre_x", "pre_y", "pre_z"]].to_numpy(float) * VOX
        if reg == "ME":
            d0 = float(np.median(F.depth(P3[np.isin(ids, cc.id.to_numpy())])[0]))
            dep = F.depth(P3)[0]
            ok = np.isfinite(dep) & (np.abs(dep - d0) < 0.25)      # the T4 dendrite layer (the cells' other sites: no)
            Q = np.full_like(P3, np.nan)
            Q[ok] = CT.slide(F, P3[ok], d0)
            print(f"   sheet: medulla depth {d0:.2f}; {ok.mean():.0%} of the synapses within 0.25 of it")
        else:
            sg = L.signed(P3)
            s0 = float(np.median(sg[np.isin(ids, cc.id.to_numpy())]))
            ok = np.abs(sg - s0) < 3 * L.scale
            Q = np.full_like(P3, np.nan)
            Q[ok] = CT.to_layer(L, P3[ok], s0)
            print(f"   sheet: {s0:.1f} um from the middle of the T5 dendrite layer; {ok.mean():.0%} of the synapses within "
                  f"{3 * L.scale:.0f} um of it")
        pos = pd.DataFrame(Q, index=ids, columns=X)
        base = pos.loc[i.id.to_numpy()].dropna().to_numpy(float)
        rng = np.random.default_rng(0)
        fm = CT.build_chart(base[rng.choice(len(base), min(60000, len(base)), replace=False)])
        keep = pos.dropna()
        _, uv, on = CT.chart(keep.to_numpy(float), fm)
        sq = pd.Series([tuple(v) for v in np.floor(uv[on] / SQ).astype(int)], index=keep.index[on])
        n_in_sq = sq.reindex(i.id.to_numpy()).dropna().value_counts()
        layer = set(n_in_sq.index[n_in_sq >= 5])
        covered = set(sq.reindex(cc.id.to_numpy()).dropna()) & layer
        print(f"   chart: {len(layer):,} squares of {SQ:.0f} um hold >= 5 {name} dendrite inputs; CT1 / CT1-like have a "
              f"synapse in {len(covered):,} ({len(covered) / len(layer):.0%})")
        A["sq"] = sq.reindex(A.id.to_numpy()).to_numpy()
        A = A[A.sq.isin(layer)]
        A["covered"] = A.sq.isin(covered)
        A["target"] = np.where(A.cls.isin(["CT1", "CT1-like"]), "CT1 / CT1-like",
                               np.where(A.pat, "CT1-pattern segment", np.where(A.cls == "T4 / T5", "T4 / T5",
                                        np.where(A.cls == "large cell", "large cell", "other segment"))))
        t2 = pd.crosstab(A.target, np.where(A.covered, "covered squares", "uncovered squares"))
        t2 = t2 / t2.sum(axis=0)
        t2.loc["(synapses)"] = [int(A.covered.sum()), int((~A.covered).sum())]
        print(f"   {name} dendrite outputs by target, in squares with and without CT1 / CT1-like (shares of the column):")
        print(t2.round(3).to_string())
        dens = A.groupby("covered").size() / pd.Series({True: len(covered), False: len(layer) - len(covered)})
        print(f"   {name} dendrite outputs per square: covered {dens.get(True, 0):.1f}, uncovered {dens.get(False, 0):.1f}")
        # ---- per T4 / T5 cell
        cell_sq = pd.DataFrame({"u": uv[on, 0], "v": uv[on, 1]}, index=keep.index[on]).reindex(i.id.to_numpy())
        cell_sq["t"] = i.post_root.to_numpy()
        home = cell_sq.dropna().groupby("t")[["u", "v"]].median()
        home_cov = pd.Series([tuple(v) in covered for v in np.floor(home.to_numpy() / SQ).astype(int)], index=home.index)
        n_in_t = i.groupby("post_root").size()
        rec = {}
        for lab_, sel in (("ct1", [ct1, like]), ("pat", list(Xr.index[Xr.pattern]))):
            a = set(o[o.post_root.isin(sel)].pre_root)
            b = set(i[i.pre_root.isin(sel)].post_root)
            rec[lab_] = (a & b, a | b)
        Tt = pd.DataFrame(index=sorted(T))
        Tt["inputs"] = n_in_t.reindex(Tt.index).fillna(0).astype(int)
        Tt["ct1_reciprocal"] = Tt.index.isin(rec["ct1"][0])
        Tt["ct1_any"] = Tt.index.isin(rec["ct1"][1])
        Tt["pattern_reciprocal"] = Tt.index.isin(rec["pat"][0])
        Tt["pattern_any"] = Tt.index.isin(rec["pat"][1])
        Tt["home_covered"] = home_cov.reindex(Tt.index)
        big = Tt[Tt.inputs >= 40]
        print(f"   {name} cells with >= 40 inputs in the layer: {len(big):,} (of {len(Tt):,}); with any CT1 / CT1-like "
              f"synapse {big.ct1_any.mean():.0%}, reciprocal {big.ct1_reciprocal.mean():.0%}; of those with NO CT1 / "
              f"CT1-like synapse ({(~big.ct1_any).sum():,}): with a CT1-pattern segment {big.pattern_any[~big.ct1_any].mean():.0%}, "
              f"reciprocal with one {big.pattern_reciprocal[~big.ct1_any].mean():.0%}; median inputs with / without CT1: "
              f"{big.inputs[big.ct1_any].median():.0f} / {big.inputs[~big.ct1_any].median():.0f}; home square covered: "
              f"with CT1 {big.home_covered[big.ct1_any].mean():.0%}, without {big.home_covered[~big.ct1_any].mean():.0%}")
        # ---- CT1 and CT1-like separately (David 2026-12-10: "CT1 breakdown table with Aedes CT1 and CT1-like
        # separated into different columns")
        brk = []
        for nm, r in (("CT1", [ct1]), ("CT1-like", [like]), ("CT1 + CT1-like", [ct1, like])):
            a = set(o[o.post_root.isin(r)].pre_root)
            b = set(i[i.pre_root.isin(r)].post_root)
            in_sq = set(sq.reindex(E[E.pre_root.isin(r) | E.post_root.isin(r)].id.to_numpy()).dropna()) & layer
            brk.append(dict(layer=reg, cells=name, cell=nm, synapses_in_dataset=int(size.reindex(r).sum()),
                            receives_from_dendrites=int(o.post_root.isin(r).sum()), gives_to_dendrites=int(i.pre_root.isin(r).sum()),
                            share_of_dendrite_output=float(o.post_root.isin(r).mean()),
                            share_of_dendrite_input=float(i.pre_root.isin(r).mean()),
                            cells_any=float(big.index.isin(a | b).mean()), cells_both_ways=float(big.index.isin(a & b).mean()),
                            cells_any_n=int(big.index.isin(a | b).sum()), layer_squares=len(in_sq) / len(layer)))
        only = (big.index.isin(rec_one(o, i, [ct1])) & ~big.index.isin(rec_one(o, i, [like])),
                big.index.isin(rec_one(o, i, [like])) & ~big.index.isin(rec_one(o, i, [ct1])),
                big.index.isin(rec_one(o, i, [ct1])) & big.index.isin(rec_one(o, i, [like])))
        print(f"   CT1 and CT1-like separately ({name} cells with >= 40 inputs: {len(big):,}; with CT1 only {only[0].mean():.0%}, "
              f"CT1-like only {only[1].mean():.0%}, both {only[2].mean():.0%}):")
        print(pd.DataFrame(brk).drop(columns=["layer", "cells"]).round(3).to_string(index=False))
        breakdown.extend(brk)
        # ---- the segments
        K = Xr[Xr.pattern].copy()
        both_ = pd.concat([o[["id", "post_root"]].set_axis(["id", "x"], axis=1), i[["id", "pre_root"]].set_axis(["id", "x"], axis=1)])
        both_ = both_[both_.x.isin(K.index)]
        both_["sq"] = sq.reindex(both_.id.to_numpy()).to_numpy()
        both_ = both_[both_.sq.notna()]
        both_["unc"] = ~both_.sq.isin(covered)
        K["uncovered_share"] = both_.groupby("x").unc.mean().reindex(K.index)
        first = both_.drop_duplicates("x").set_index("x").id
        vox = st.loc[first.to_numpy(), ["pre_x", "pre_y", "pre_z"]].to_numpy().astype(int)
        K["synapse_vox"] = pd.Series([" ".join(str(v) for v in r_) for r_ in vox], index=first.index).reindex(K.index)
        K["with_t"] = K.from_t + K.to_t
        K["both_ways"] = K[["from_t", "to_t"]].min(axis=1)
        K = K.sort_values(["both_ways", "with_t"], ascending=False).drop(columns=["pattern"])
        K.rename(columns={"from_t": f"from_{name}", "to_t": f"to_{name}", "cells": f"{name}_cells", "with_t": f"with_{name}"}).reset_index(
            names="root").to_csv(os.path.join(d, f"ct1_orphans_{reg}.tsv"), sep="\t", index=False)
        unc = K[K.uncovered_share >= 0.5]
        print(f"   CT1-pattern segments mostly in uncovered squares: {len(unc):,} of {len(K):,}; the 10 with the most "
              f"synapses both ways with {name}:")
        print(unc.head(10)[["from_t", "to_t", "cells", "size", "cls", "uncovered_share"]].round(2).to_string())
        link_ids.append((name, [str(r) for r in unc.index[:40]]))
        rows.append(dict(layer=reg, cells=name, checkpoint=tag, dendrite_outputs=len(o), squares=len(layer),
                         covered_share=len(covered) / len(layer), pattern_segments=n_pat,
                         pattern_from=int(Xr.from_t[pat].sum()), pattern_to=int(Xr.to_t[pat].sum()),
                         **{f"out_{k}": float(v) for k, v in tab.share.items()},
                         cells_big=len(big), ct1_any=float(big.ct1_any.mean()), ct1_reciprocal=float(big.ct1_reciprocal.mean()),
                         no_ct1_with_pattern=float(big.pattern_any[~big.ct1_any].mean())))
    pd.DataFrame(rows).to_csv(os.path.join(d, "ct1_orphans_summary.tsv"), sep="\t", index=False)
    pd.DataFrame(breakdown).to_csv(os.path.join(d, "ct1_breakdown.tsv"), sep="\t", index=False)
    spec = {"neurons": [{"name": f"CT1 {ct1}", "color": "#0072B2", "ids": [str(ct1)]},
                        {"name": f"CT1-like {like}", "color": "#E69F00", "ids": [str(like)]}]
            + [{"name": f"unattached segments wired like CT1, on {nm} dendrites ({len(v)} largest)", "color": col, "ids": v}
               for (nm, v), col in zip(link_ids, ("#CC79A7", "#F0E442")) if v],
            "meshes": [{"kind": "OL", "segments": ["21", "22", "23", "24"]}], "layout": "xy-3d", "image": True,
            "scale": 14000, "compact": True, "select": f"CT1 {ct1}", "out": os.path.join(TMP, f"{run}_ct1_orphans_ng.txt")}
    p = os.path.join(TMP, f"{run}_ct1_orphans_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(os.path.dirname(ol_meshes.__file__), "nglink.py"), p],
                   cwd=os.path.dirname(TMP.rstrip("/")), check=True, capture_output=True)
    print(f"\nwritten ct1_orphans_ME.tsv, ct1_orphans_LO.tsv, ct1_orphans_summary.tsv in {d}; link {spec['out']}")


def fly():
    d = run_dir("fly")
    p = os.path.join(d, "t45_out_roi.parquet")
    if not os.path.exists(p):
        from faab.clients.neuprint import OPTIC_LOBE, client
        c = client(OPTIC_LOBE)
        ids = pd.read_csv(os.path.join(d, "t45_cells.tsv"), sep="\t").id.tolist()
        parts = []
        for b in range(0, len(ids), 120):
            time.sleep(0.5)
            for q in ("MATCH (a:Neuron)-[e:ConnectsTo]->(b:Neuron) WHERE a.bodyId IN {ids} RETURN a.bodyId AS cell, "
                      "a.type AS cell_type, b.bodyId AS partner, b.type AS partner_type, e.roiInfo AS roi, 'out' AS dir",
                      "MATCH (b:Neuron)-[e:ConnectsTo]->(a:Neuron) WHERE a.bodyId IN {ids} RETURN a.bodyId AS cell, "
                      "a.type AS cell_type, b.bodyId AS partner, b.type AS partner_type, e.roiInfo AS roi, 'in' AS dir"):
                parts.append(c.fetch_custom(q.format(ids=ids[b:b + 120])))
        Z = pd.concat(parts)
        ri = Z.roi.map(lambda s: json.loads(s) if isinstance(s, str) else (s or {}))
        Z["ME"] = ri.map(lambda r: (r.get("ME(R)") or {}).get("post", 0))
        Z["LO"] = ri.map(lambda r: (r.get("LO(R)") or {}).get("post", 0))
        Z.drop(columns="roi").to_parquet(p, index=False)
    Z = pd.read_parquet(p)
    Z["partner_type"] = Z.partner_type.fillna("(untyped)")
    pd.set_option("display.width", 200)
    for reg, name in (("ME", "T4"), ("LO", "T5")):
        z = Z[Z.cell_type.str.startswith(name) & (Z[reg] > 0)]
        o, i = z[z.dir == "out"], z[z.dir == "in"]
        t = o.groupby("partner_type")[reg].sum().sort_values(ascending=False)
        print(f"\nfly {name} ({z.cell.nunique()} cells): {int(t.sum()):,} output synapses in {reg}(R); targets: "
              + ", ".join(f"{k} {v / t.sum():.0%}" for k, v in t.head(8).items()))
        a = set(o[o.partner_type == "CT1"].cell)
        b = set(i[i.partner_type == "CT1"].cell)
        n = z.cell.nunique()
        print(f"   with any CT1 synapse {len(a | b) / n:.0%}, reciprocal with CT1 {len(a & b) / n:.0%}; CT1 gives "
              f"{int(i[i.partner_type == 'CT1'][reg].sum()):,} and receives {int(o[o.partner_type == 'CT1'][reg].sum()):,}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "fly":
        fly()
    elif len(a) >= 3 and a[0] == "aedes":
        aedes(a[1], a[2])
    else:
        sys.exit(__doc__)
