"""Group the cells that feed T4 / T5 by SHAPE, DEPTH and CONTACTS, then label the groups by where they sit on the
T4 / T5 dendrites (David 2026-12-29: "Build the input clustering on shape, depth, and contacts"). Position on the
dendrite is NOT a clustering feature: it is too noisy per cell in both species (t4t5_input_clusters.py), so it is
kept as the independent label of each group. The same code runs on the fly (male optic lobe, cells of known type) as
the positive control: how well do the groups recover the published types, and which feature block does the work?

Three feature blocks per cell, from its own synapse sites and partners (network-free):
  shape     size, inputs / (inputs + outputs), share of its sites per neuropil (LA / ME / LO / LOP / elsewhere), how far
            it reaches along the medulla columns (5 / 50 / 95% depth), how wide it is across them in ME, LO and LOP
  depth     where along the medulla's depth its outputs and its inputs sit (12 bins each), and its lobula sites
            relative to the T5 dendrite layer (6 bins)
  contacts  share of its outputs that go to T4 (ME), T5 (LO), T4 / T5 axons (LOP); share of its inputs from T4 / T5;
            T4 against T5; which subtypes (a / b / c / d) it contacts and is contacted by
Every block is scaled to the same total variance. Groups: PCA, then Ward clustering and Gaussian mixtures; the fly
decides which of the two is used and how many groups to expect per number of cells.

  gather is separate:  scratch/motion/aedes_gather.py RUN BOOK.xlsx TAG   (cells.tsv, syn.parquet in figures/motion/RUN)
  features RUN CALLS.tsv   Aedes feature table (CALLS = the T4 / T5 subtype calls, t4t5_direction_calls.py)
  features fly             the fly feature table (figures/motion/fly, fly_gather.py)
  cluster RUN|fly [K]      groups, stability, and for the fly the agreement with the published types
  label RUN|fly            the groups' positions on the T4 / T5 dendrites and their summary table
Usage: input_types.py features|cluster|label RUN|fly [CALLS.tsv | K]"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "motion"))
import features as FT  # noqa: E402
from common import robust_radius, run_dir  # noqa: E402
from faab.config import fig  # noqa: E402

ME_BINS = np.linspace(0, 1, 13)
LO_BINS = np.linspace(0, 1, 7)
SUB = ["a", "b", "c", "d"]
MIN_SITES = 80       # sites a cell needs for shape features (smaller pieces are counted and set aside)
MIN_PART = 8
CLIP = (-0.5, 1.5)
rng = np.random.default_rng(0)


def hist(x, bins):
    h = np.histogram(np.clip(x, 0, 1 - 1e-9), bins)[0].astype(float)
    return h / h.sum() if h.sum() else np.zeros(len(bins) - 1)


# ------------------------------------------------------------------ contacts with T4 / T5, by subtype
def contacts_aedes(fr, calls_path):
    """cell, dir (out = onto T4 / T5, in = from them), fam (T4 / T5), sub (a-d or ''), reg, w"""
    S, C = fr["syn"], fr["cells"]
    fam = dict(zip(C.id, C.set))
    calls = pd.read_csv(calls_path, sep="\t", dtype={"root": str})
    calls = calls[calls.subtype.isin(SUB)]
    sub = dict(zip(calls.root.astype("int64"), calls.subtype))
    t45 = {i for i, s in fam.items() if s in ("T4", "T5")}
    print(f"  T4 / T5 cells of the run: {len(t45)}; with a subtype call (a-d): {len(t45 & set(sub))}")
    o = S[S.post.isin(t45) & ~S.pre.isin(t45)]
    i = S[S.pre.isin(t45) & ~S.post.isin(t45)]
    K = pd.concat([
        pd.DataFrame({"cell": o.pre.to_numpy(), "dir": "out", "fam": o.post.map(fam).to_numpy(),
                      "sub": o.post.map(sub).fillna("").to_numpy(), "reg": o.reg.to_numpy(), "w": 1}),
        pd.DataFrame({"cell": i.post.to_numpy(), "dir": "in", "fam": i.pre.map(fam).to_numpy(),
                      "sub": i.pre.map(sub).fillna("").to_numpy(), "reg": i.reg.to_numpy(), "w": 1})])
    return K.groupby(["cell", "dir", "fam", "sub", "reg"]).w.sum().reset_index()


def contacts_fly():
    P = pd.read_parquet(os.path.join(run_dir("fly"), "partners_roi.parquet"))
    P = P[P.ptype.str.fullmatch(r"T[45][abcd]")]
    return pd.DataFrame({"cell": P.cell.to_numpy(), "dir": P.dir.to_numpy(), "fam": P.ptype.str[:2].to_numpy(),
                         "sub": P.ptype.str[2].to_numpy(), "reg": P.reg.to_numpy(), "w": P.w.to_numpy()})


# ------------------------------------------------------------------ features
def features(fr, K, ids):
    S, conn, F = fr["sites"], fr["conn"], fr["faces"]
    scale = FT.dendrite_scale(fr)
    print(f"  dendrite lateral scale (um): ME {scale['ME']:.2f}, LO {scale['LO']:.2f}")
    S = S[S.cell.isin(ids)]
    tot = conn[conn.cell.isin(ids)].groupby(["cell", "dir", "reg"]).w.sum()
    Kc = {c: g for c, g in K[K.cell.isin(ids)].groupby("cell")}
    frames = {"ME": F["ME"], "LO": fr["lo"], "LOP": F["LOP"]}
    rows = []
    for c, g in S.groupby("cell"):
        if len(g) < MIN_SITES:
            continue
        kind_out = (g.kind == "out").to_numpy()
        r = dict(cell=c, n_sites=len(g), n_out=int(kind_out.sum()), n_in=int((~kind_out).sum()))
        r["r_io"] = r["n_in"] / len(g)
        reg = g.reg.to_numpy()
        for k in ("LA", "ME", "LO", "LOP"):
            r[f"f_{k}"] = float((reg == k).mean())
        r["f_else"] = float((reg == "").mean())
        for k, Fr in frames.items():
            m = reg == k
            if m.sum() >= MIN_PART:
                P = g.loc[m, ["x", "y", "z"]].to_numpy(float)
                n = Fr.normal(np.median(P, axis=0)[None])[0]
                L = FT.lateral(P, n)
                r[f"lat_{k}"] = robust_radius(L) / scale["ME" if k == "ME" else "LO"]
                r[f"lat90_{k}"] = float(np.percentile(np.linalg.norm(L - np.median(L, axis=0), axis=1), 90)) / scale["ME" if k == "ME" else "LO"]
        me = g[(reg == "ME") & g.depth.notna().to_numpy()]
        if len(me) >= MIN_PART:
            dep = me.depth.to_numpy(float)
            mo = (me.kind == "out").to_numpy()
            r["d05"], r["d50"], r["d95"] = np.percentile(dep, [5, 50, 95])
            o, i = dep[mo], dep[~mo]
            r["mo"] = float(np.median(o)) if len(o) >= MIN_PART else np.nan
            r["mi"] = float(np.median(i)) if len(i) >= MIN_PART else np.nan
            for b, v in enumerate(hist(o, ME_BINS) if len(o) >= MIN_PART else np.zeros(len(ME_BINS) - 1)):
                r[f"ho_{b}"] = v
            for b, v in enumerate(hist(i, ME_BINS) if len(i) >= MIN_PART else np.zeros(len(ME_BINS) - 1)):
                r[f"hi_{b}"] = v
        lo = g[(reg == "LO") & g.depth.notna().to_numpy()]
        if len(lo) >= MIN_PART:
            x = lo.depth.to_numpy(float)
            r["lo_med"] = float(np.median(x))
            r["lo_r_io"] = float((lo.kind == "in").mean())
            for b, v in enumerate(hist(x, LO_BINS)):
                r[f"hl_{b}"] = v

        def n_(direction, k):
            return float(tot.get((c, direction, k), 0.0))
        kc = Kc.get(c)

        def w_(direction, fam=None, regs=None, sub=None):
            if kc is None:
                return 0.0
            q = kc[kc.dir == direction]
            if fam:
                q = q[q.fam == fam]
            if regs:
                q = q[q.reg.isin(regs)]
            if sub:
                q = q[q["sub"] == sub]
            return float(q.w.sum())
        for name, fam, k in (("out_T4_ME", "T4", "ME"), ("out_T5_LO", "T5", "LO")):
            r[name] = w_("out", fam, [k]) / n_("out", k) if n_("out", k) >= MIN_PART else np.nan
        r["out_T45_LOP"] = w_("out", None, ["LOP"]) / n_("out", "LOP") if n_("out", "LOP") >= MIN_PART else np.nan
        n_in_all = sum(n_("in", k) for k in ("LA", "ME", "LO", "LOP", ""))
        r["in_T45"] = w_("in") / n_in_all if n_in_all >= MIN_PART else np.nan
        o4, o5 = w_("out", "T4"), w_("out", "T5")
        r["n_T4"], r["n_T5"] = o4, o5
        r["t4_share"] = o4 / (o4 + o5) if o4 + o5 >= MIN_PART else np.nan
        os_ = np.array([w_("out", sub=s) for s in SUB])
        is_ = np.array([w_("in", sub=s) for s in SUB])
        r["n_out_sub"], r["n_in_sub"] = float(os_.sum()), float(is_.sum())
        for s, a, b in zip(SUB, os_, is_):
            r[f"os_{s}"] = a / os_.sum() if os_.sum() >= MIN_PART else np.nan
            r[f"is_{s}"] = b / is_.sum() if is_.sum() >= MIN_PART else np.nan
        rows.append(r)
    R = pd.DataFrame(rows).set_index("cell")
    for b in range(len(ME_BINS) - 1):
        for h in ("ho", "hi"):
            R[f"{h}_{b}"] = R.get(f"{h}_{b}", pd.Series(0.0, index=R.index)).fillna(0.0)
    for b in range(len(LO_BINS) - 1):
        R[f"hl_{b}"] = R.get(f"hl_{b}", pd.Series(0.0, index=R.index)).fillna(0.0)
    return R


def cmd_features(which, calls=None):
    d = run_dir(which)
    if which == "fly":
        fr = FT.load_fly()
        C = fr["cells"]
        ids = set(C.id[C.set == "cand"])
        K = contacts_fly()
        giants = []
    else:
        fr = FT.load_aedes(which, need_syn=True)
        C = fr["cells"]
        cand = C[C.set == "cand"]
        giants = cand.id[cand.n_t45.astype(float) >= FT.GIANT].tolist()
        ids = set(cand.id) - set(giants)
        K = contacts_aedes(fr, calls)
    R = features(fr, K, ids)
    R["label"] = C.set_index("id").label.reindex(R.index).astype(str).to_numpy()
    R.reset_index().to_parquet(os.path.join(d, "input_types_feat.parquet"), index=False)
    K.to_parquet(os.path.join(d, "input_types_contacts.parquet"), index=False)
    # coverage: how much of the T4 / T5 dendrite input do the cells with features carry?
    Ti = fr["t45_in"]
    den = Ti[((Ti.reg == "ME") & Ti.post_type.astype(str).str.startswith("T4")) | ((Ti.reg == "LO") & Ti.post_type.astype(str).str.startswith("T5"))]
    t45 = set(Ti.post.unique())
    part = lambda s: float(den.pre.isin(s).mean())  # noqa: E731
    print(f"cells to type: {len(ids)}; with >= {MIN_SITES} sites (features): {len(R)}; wide-field giants set aside "
          f"(>= {FT.GIANT} synapses onto T4/T5): {len(giants)}")
    print(f"T4 / T5 dendrite input synapses (T4 in ME, T5 in LO): {len(den):,}; from cells with features {part(set(R.index)):.0%}, "
          f"from the giants {part(set(giants)):.0%}, from other T4 / T5 {part(t45):.0%}, from candidates too small for "
          f"features {part(ids - set(R.index)):.0%}, from cells below the candidate threshold "
          f"{1 - part(set(R.index) | set(giants) | t45 | ids):.0%}")
    pd.set_option("display.width", 250)
    cols = ["n_sites", "r_io", "f_LA", "f_ME", "f_LO", "f_LOP", "f_else", "lat_ME", "lat_LO", "lat_LOP", "d05", "d95",
            "out_T4_ME", "out_T5_LO", "out_T45_LOP", "in_T45", "t4_share", "n_out_sub", "n_in_sub"]
    print(R[[c for c in cols if c in R]].describe(percentiles=[.1, .5, .9]).round(2).T.to_string())
    print("written", os.path.join(d, "input_types_feat.parquet"))


# ------------------------------------------------------------------ design and groups
def rz(x):
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    s = 1.4826 * np.nanmedian(np.abs(x - med)) + 1e-9
    if s < 1e-6:
        s = np.nanstd(x) + 1e-9
    return np.clip(np.nan_to_num((x - med) / s, nan=0.0), -4, 4)


def blocks(R):
    """{'shape': X, 'depth': X, 'contacts': X}, every block centred and scaled to total variance 1"""
    def col(n, fill=np.nan):
        return R[n].to_numpy(float) if n in R else np.full(len(R), fill)
    shape = np.c_[rz(np.log(col("n_sites"))), rz(col("r_io")),
                  2 * np.sqrt(col("f_LA")), 2 * np.sqrt(col("f_ME")), 2 * np.sqrt(col("f_LO")), 2 * np.sqrt(col("f_LOP")),
                  2 * np.sqrt(col("f_else")),
                  rz(col("d05")), rz(col("d50")), rz(col("d95")),
                  rz(np.log(col("lat_ME"))), rz(np.log(col("lat90_ME"))), rz(np.log(col("lat_LO"))), rz(np.log(col("lat_LOP")))]
    depth = np.c_[np.sqrt(R[[f"ho_{b}" for b in range(len(ME_BINS) - 1)]].to_numpy(float)),
                  np.sqrt(R[[f"hi_{b}" for b in range(len(ME_BINS) - 1)]].to_numpy(float)),
                  np.sqrt(R[[f"hl_{b}" for b in range(len(LO_BINS) - 1)]].to_numpy(float))]
    con = np.c_[np.sqrt(np.nan_to_num(col("out_T4_ME"))), np.sqrt(np.nan_to_num(col("out_T5_LO"))),
                np.sqrt(np.nan_to_num(col("out_T45_LOP"))), np.sqrt(np.nan_to_num(col("in_T45"))),
                np.nan_to_num(col("t4_share"), nan=0.5),
                np.sqrt(np.c_[[np.nan_to_num(col(f"os_{s}"), nan=0.25) for s in SUB]].T),
                np.sqrt(np.c_[[np.nan_to_num(col(f"is_{s}"), nan=0.25) for s in SUB]].T)]
    out = {}
    for k, X in (("shape", shape), ("depth", depth), ("contacts", con)):
        X = X - X.mean(axis=0)
        out[k] = X / np.sqrt(X.var(axis=0).sum() + 1e-12)
    return out


def embed(B, use):
    from sklearn.decomposition import PCA
    X = np.concatenate([B[k] for k in use], axis=1)
    p = PCA(n_components=min(20, X.shape[1], len(X) - 1), random_state=0).fit(X)
    n = int(np.searchsorted(np.cumsum(p.explained_variance_ratio_), 0.95) + 1)
    return p.transform(X)[:, :n]


def ward(Z, k):
    from sklearn.cluster import AgglomerativeClustering
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)


def gmm(Z, k, seed=0):
    from sklearn.mixture import GaussianMixture
    m = GaussianMixture(k, covariance_type="diag", n_init=4, random_state=seed, reg_covar=1e-4).fit(Z)
    return m.predict(Z), m.bic(Z)


def stability(Z, lab, fit, n=6, frac=0.8):
    """adjusted Rand index between the labels and refits on random 80% of the cells (on those cells)"""
    from sklearn.metrics import adjusted_rand_score
    out = []
    for s in range(n):
        idx = np.random.default_rng(s + 1).choice(len(Z), int(frac * len(Z)), replace=False)
        out.append(adjusted_rand_score(lab[idx], fit(Z[idx])))
    return float(np.median(out)), float(min(out)), float(max(out))


def purity(lab, true):
    """(share of cells whose group's main type is their own, share of cells whose type's main group is their own)"""
    T = pd.crosstab(pd.Series(lab, name="g"), pd.Series(true, name="t"))
    return float(T.max(axis=1).sum() / T.values.sum()), float(T.max(axis=0).sum() / T.values.sum())


def cmd_cluster(which, k_arg=None):
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    d = run_dir(which)
    R = pd.read_parquet(os.path.join(d, "input_types_feat.parquet")).set_index("cell")
    B = blocks(R)
    sets = {"shape": ["shape"], "depth": ["depth"], "contacts": ["contacts"], "shape + depth": ["shape", "depth"],
            "shape + depth + contacts": ["shape", "depth", "contacts"]}
    ALL = "shape + depth + contacts"
    Z = embed(B, sets[ALL])
    print(f"{len(R)} cells; {sum(B[k].shape[1] for k in B)} features in 3 blocks -> {Z.shape[1]} components (95% of the variance)")
    if which == "fly":
        true = R.label.to_numpy()
        nt = len(set(true))
        print(f"\nFLY CONTROL: {nt} published types, {len(R)} cells. Agreement of the groups with the types "
              f"(adjusted Rand index; 1 = identical, 0 = chance), with the true number of groups given:")
        for name, use in sets.items():
            Zs = embed(B, use)
            lw = ward(Zs, nt)
            lg, _ = gmm(Zs, nt)
            pw, pg = purity(lw, true), purity(lg, true)
            print(f"   {name:26s} Ward {adjusted_rand_score(true, lw):.2f} (cells in a group led by their own type {pw[0]:.0%}, "
                  f"types kept in one group {pw[1]:.0%}); mixtures {adjusted_rand_score(true, lg):.2f} ({pg[0]:.0%}, {pg[1]:.0%})")
        print("   number of groups when it is NOT given (all blocks):")
    ks = list(range(4, 61, 2))
    bic, sil, labs_w = {}, {}, {}
    for k in ks:
        _, bic[k] = gmm(Z, k)
        labs_w[k] = ward(Z, k)
        sil[k] = float(silhouette_score(Z, labs_w[k]))
    kb, ksil = min(bic, key=bic.get), max(sil, key=sil.get)
    print(f"   mixtures, BIC: best k = {kb} (BIC at k = {ks[0]}: {bic[ks[0]]:.0f}, at best: {bic[kb]:.0f}, at k = {ks[-1]}: {bic[ks[-1]]:.0f})")
    print(f"   Ward, silhouette: best k = {ksil} ({sil[ksil]:.2f}); silhouette by k: " + ", ".join(f"{k}: {sil[k]:.2f}" for k in ks[::3]))
    if which == "fly":
        for k in sorted({kb, ksil, nt}):
            lw = ward(Z, k)
            lg, _ = gmm(Z, k)
            print(f"   k = {k}: Ward ARI {adjusted_rand_score(true, lw):.2f}, purity {purity(lw, true)[0]:.0%}; "
                  f"mixtures ARI {adjusted_rand_score(true, lg):.2f}, purity {purity(lg, true)[0]:.0%}")
    k = int(k_arg) if k_arg else kb
    method = "ward"
    lab = ward(Z, k)
    sw = stability(Z, lab, lambda z: ward(z, k))
    lg, _ = gmm(Z, k)
    sg = stability(Z, lg, lambda z: gmm(z, k)[0])
    print(f"\nk = {k} ({'given' if k_arg else 'best BIC'}): stability on 80% refits (ARI median, range): Ward {sw[0]:.2f} ({sw[1]:.2f}-{sw[2]:.2f}); "
          f"mixtures {sg[0]:.2f} ({sg[1]:.2f}-{sg[2]:.2f}); Ward against mixtures ARI {adjusted_rand_score(lab, lg):.2f}")
    order = pd.Series(lab).value_counts().index.tolist()
    name = {g: f"g{n + 1:02d}" for n, g in enumerate(order)}
    out = pd.DataFrame({"cell": R.index, "group": [name[g] for g in lab], "group_mixture": lg, "label": R.label.to_numpy()})
    out.to_csv(os.path.join(d, "input_types_groups.tsv"), sep="\t", index=False)
    np.save(os.path.join(d, "input_types_Z.npy"), Z)
    print(f"method kept: {method}; written {os.path.join(d, 'input_types_groups.tsv')}")
    if which == "fly":
        T = pd.crosstab(out.group, out.label)
        print("\nfly groups against types (cells; groups in rows):")
        for g, row in T.iterrows():
            top = row[row > 0].sort_values(ascending=False)
            print(f"   {g} ({int(row.sum()):3d}): " + ", ".join(f"{t} {n}" for t, n in top.items()))


# ------------------------------------------------------------------ labels: position on the dendrites
def eta2(x, lab):
    lab = pd.factorize(lab)[0]
    n = np.bincount(lab)
    m = np.bincount(lab, x) / n
    return float((n * (m - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum())


def pair_positions(which):
    """per (dendrite, input cell) pair with >= 3 synapses: target (T4 / T5), pre, post, s = median position, clipped"""
    if which == "fly":
        F = pd.read_parquet(os.path.join(fig("t4t5"), "fly_input_positions.parquet"))
        F = F[F.axis == "branch"]
        sp = pd.DataFrame({"target": F.type.str[:2].to_numpy(), "pre": F.pre.to_numpy(), "post": F.cell.to_numpy(), "s": F.s.to_numpy()})
    else:
        sp = pd.read_parquet(os.path.join(run_dir(which), "frame_spos.parquet")).rename(columns={"cell": "pre"})
    E = sp.groupby(["target", "post", "pre"]).agg(n=("s", "size"), s=("s", "median")).reset_index()
    E = E[E.n >= 3]
    E["s"] = E.s.clip(*CLIP)
    return E


def cmd_label(which):
    d = run_dir(which)
    R = pd.read_parquet(os.path.join(d, "input_types_feat.parquet")).set_index("cell")
    G = pd.read_csv(os.path.join(d, "input_types_groups.tsv"), sep="\t").set_index("cell")
    R["group"] = G.group.reindex(R.index)
    E = pair_positions(which)
    E["group"] = E.pre.map(R.group)
    print(f"pairs (dendrite, input cell) with >= 3 synapses: {len(E):,}; from cells in a group: {E.group.notna().mean():.0%}")
    for tt in ("T4", "T5"):
        q = E[(E.target == tt) & E.group.notna()]
        if len(q) < 50:
            continue
        x = q.s.to_numpy(float)
        e = eta2(x, q.group.to_numpy())
        null = np.array([eta2(x, rng.permutation(q.group.to_numpy())) for _ in range(200)])
        line = f"   {tt}: position explained by the GROUP of the input cell: eta^2 {e:.3f} (shuffled {np.median(null):.3f}, p {(1 + (null >= e).sum()) / 201:.3f})"
        if which == "fly":
            q2 = q.assign(t=q.pre.map(R.label))
            line += f"; by its published TYPE {eta2(x, q2.t.to_numpy()):.3f}"
        print(line)
    rows = []
    for g, r in R.groupby("group"):
        row = dict(group=g, cells=len(r), sites=int(r.n_sites.median()), r_io=r.r_io.median(),
                   ME=r.f_ME.median(), LO=r.f_LO.median(), LOP=r.f_LOP.median(), LA=r.f_LA.median(), other=r.f_else.median(),
                   d05=r.d05.median(), d95=r.d95.median(), out_depth=r.mo.median(), in_depth=r.mi.median(),
                   lo_depth=r.lo_med.median() if "lo_med" in r else np.nan,
                   width_ME=r.lat_ME.median(), width_LO=r.lat_LO.median() if "lat_LO" in r else np.nan,
                   width_LOP=r.lat_LOP.median() if "lat_LOP" in r else np.nan,
                   syn_T4=int(r.n_T4.sum()), syn_T5=int(r.n_T5.sum()), out_T4_ME=r.out_T4_ME.median(), out_T5_LO=r.out_T5_LO.median(),
                   out_T45_LOP=r.out_T45_LOP.median(), in_T45=r.in_T45.median(),
                   **{f"onto_{s}": r[f"os_{s}"].mean() for s in SUB}, **{f"from_{s}": r[f"is_{s}"].mean() for s in SUB})
        for tt in ("T4", "T5"):
            q = E[(E.target == tt) & (E.group == g)]
            row[f"pairs_{tt}"] = len(q)
            row[f"s_{tt}"] = q.s.median() if len(q) >= 20 else np.nan
            row[f"s_{tt}_q25"] = q.s.quantile(.25) if len(q) >= 20 else np.nan
            row[f"s_{tt}_q75"] = q.s.quantile(.75) if len(q) >= 20 else np.nan
        if which == "fly":
            vc = r.label.value_counts()
            row["types"] = ", ".join(f"{t} {n}" for t, n in vc.items())
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(d, "input_types_table.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_colwidth", 70)
    a = ["group", "cells", "sites", "r_io", "ME", "LO", "LOP", "LA", "other", "d05", "d95", "out_depth", "in_depth", "lo_depth",
         "width_ME", "width_LO", "width_LOP"]
    b = ["group", "syn_T4", "syn_T5", "out_T4_ME", "out_T5_LO", "out_T45_LOP", "in_T45"] + [f"onto_{s}" for s in SUB] + \
        [f"from_{s}" for s in SUB] + ["pairs_T4", "s_T4", "s_T4_q25", "s_T4_q75", "pairs_T5", "s_T5", "s_T5_q25", "s_T5_q75"]
    print("\nshape and depth (medians per group; shares of the cell's sites per neuropil; depth 0 distal .. 1 proximal; widths in "
          "T4 / T5 dendrite widths):")
    print(T[a].round(2).to_string(index=False))
    print("\ncontacts and position on the dendrite (s: 0 base, 1 tips; median and quartiles over pairs):")
    print(T[b].round(2).to_string(index=False))
    if which == "fly":
        print("\ngroups and their types:")
        for x in T.itertuples():
            print(f"   {x.group}: {x.types}")
    else:
        T = T.merge(aedes_checks(which, R), on="group", how="left")
        T.to_csv(os.path.join(d, "input_types_table.tsv"), sep="\t", index=False)
        print("\nindependent checks (not used for the groups): lamina input by the LMCs tab's putative types (share of the "
              "labeled lamina synapses; cells = those with >= 5), the 2026-12-07 shape clusters the cells were in, and "
              "SeaTable labels:")
        c = ["group", "cells", "lmc_cells"] + [f"in_{x}" for x in LS] + ["old_clusters", "seatable"]
        print(T[c].round(2).to_string(index=False))
    print("written", os.path.join(d, "input_types_table.tsv"))


LS = ["L1", "L2", "L3", "L4", "L5"]
OLD_RUN = "20261206"


def aedes_checks(which, R):
    """per group: lamina input composition, the earlier shape clusters (carried through synapse ids), SeaTable labels"""
    import glob
    d = run_dir(which)
    conn = pd.read_parquet(os.path.join(d, "frame_conn.parquet"))
    lm = conn[(conn.dir == "in") & conn.reg.isin(["ME", "LA"]) & conn.group.isin(LS) & conn.cell.isin(R.index)]
    lm = lm.pivot_table(index="cell", columns="group", values="w", aggfunc="sum", fill_value=0).reindex(columns=LS, fill_value=0)
    lm = lm[lm.sum(axis=1) >= 5]
    frac = lm.div(lm.sum(axis=1), axis=0)
    frac["group"] = R.group.reindex(frac.index)
    A = frac.groupby("group")[LS].mean().rename(columns={x: f"in_{x}" for x in LS})
    A["lmc_cells"] = frac.groupby("group").size()
    # earlier clusters: today's cell -> the 12-07 cell that held most of its output synapses
    old_d = run_dir(OLD_RUN)
    old = pd.read_parquet(os.path.join(old_d, "syn.parquet"), columns=["id", "pre"]).rename(columns={"pre": "old"})
    new = pd.read_parquet(os.path.join(d, "syn.parquet"), columns=["id", "pre"])
    new = new[new.pre.isin(R.index)]
    k = new.merge(old, on="id", how="inner")
    top = k.groupby(["pre", "old"]).size().reset_index(name="w").sort_values("w", ascending=False).drop_duplicates("pre")
    n = new.groupby("pre").size()
    top = top[top.w >= 0.5 * top.pre.map(n)]
    oc = pd.read_csv(os.path.join(old_d, "clusters.tsv"), sep="\t").set_index("cell").cluster
    cl = pd.Series(top.old.map(oc).to_numpy(), index=top.pre.to_numpy())
    R2 = R.assign(old=cl.reindex(R.index))
    A["old_clusters"] = R2.groupby("group").old.agg(lambda v: ", ".join(f"{a} {b}" for a, b in v.dropna().value_counts().head(4).items())
                                                    + f" (of {len(v)}: {v.notna().sum()} carried)")
    st = sorted(glob.glob(os.path.join(fig("sheets"), "*_seatable_aedes_main.tsv")))
    if st:
        S = pd.read_csv(st[-1], sep="\t", dtype=str, low_memory=False).fillna("")
        S["rid"] = S.root_now.where(S.root_now.str.fullmatch(r"\d{18}"), S.root_id) if "root_now" in S else S.root_id
        S = S[S.rid.str.fullmatch(r"\d{18}")]
        lab = (S["class"].str.strip() + "/" + S.subclass.str.strip() + "/" + S.type.str.strip()).str.strip("/")
        lab = pd.Series(lab.to_numpy(), index=S.rid.astype("int64").to_numpy())
        lab = lab[~lab.index.duplicated()]
        R2["st"] = lab.reindex(R.index).to_numpy()
        A["seatable"] = R2.groupby("group").st.agg(lambda v: ", ".join(f"{a} {b}" for a, b in v.dropna().replace("", "(no label)").value_counts().head(4).items())
                                                   + f" ({v.notna().sum()} in SeaTable)")
    return A.reset_index()


if __name__ == "__main__":
    cmd, which = sys.argv[1], sys.argv[2]
    extra = sys.argv[3] if len(sys.argv) > 3 else None
    {"features": cmd_features, "cluster": cmd_cluster, "label": cmd_label}[cmd](which, *([extra] if cmd != "label" else []))
