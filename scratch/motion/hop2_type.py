"""Type the cells that feed T4/T5 (#5 of the motion-literature plan, David 2026-12-06): a classifier trained on fly
cells of known type (neuPrint optic-lobe:v1.1; inputs of T4: Mi1, Tm3, Mi4, Mi9, C3, CT1, TmY15, Takemura 2017,
10.7554/eLife.24394; of T5: Tm1, Tm2, Tm4, Tm9, CT1, Shinomiya 2019, 10.7554/eLife.40025), applied to the Aedes cells
with >= 10 synapses onto T4/T5. Features: features.py (synapse depth profiles, lateral spread, neuropil shares,
T4 / T5 targets and position on their dendrites; the same code for both species). Network-free.

Steps (figures/motion/<run>/):
  landmarks   depth of shared landmark layers in both species (LMC terminals, T4 / T5 dendrite layers), and the Aedes
              -> fly depth warp built from them -> landmarks.tsv, warp.json
  features    fly features in three views (whole cell, ME part only, LO part only: Aedes cells are often fragments)
              and Aedes features (each cell as it is) -> feat_fly.parquet, feat_aedes.parquet
  train       fly cross-validation (5-fold, a cell's views kept together): accuracy per view and per type, confusions
              -> cv_fly.tsv, confusion_fly.tsv; then the model on all fly cells
  transfer    the species-transfer test: the fly-trained model names the Aedes LMCs, whose L1-L5 types our own typing
              and the annotators know -> transfer_lmc.tsv
  predict     names for the Aedes cells: type, probability, runner-up; 'unclear' below MIN_P -> hop2_types.tsv
Usage: hop2_type.py RUN landmarks | features | train | transfer | predict | all"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as FT  # noqa: E402
from common import run_dir  # noqa: E402

MIN_TYPE = 8        # fly cells of a type in the sample for it to be a class; rarer types -> 'other'
MIN_P = 0.5         # below this top probability an Aedes cell is 'unclear'
MISSING = -5.0
MERGE = {"R7y": "R7", "R7p": "R7", "R7d": "R7", "R8y": "R8", "R8p": "R8", "R8d": "R8"}
ME_MARKS = ["L2 outputs", "L1 outputs", "L3 outputs", "L5 outputs", "T4 inputs"]


def cmd_landmarks(run):
    d = run_dir(run)
    fl, ae = FT.load_fly(), FT.load_aedes(run)
    Lf, La = FT.landmarks(fl).assign(species="fly"), FT.landmarks(ae).assign(species="aedes")
    L = pd.concat([Lf, La])
    L.to_csv(os.path.join(d, "landmarks.tsv"), sep="\t", index=False)
    print(L.round(3).to_string(index=False))
    # ME: the two ends only - where the lamina cells' terminals begin (L1 outputs, 10%) and the T4 dendrite layer
    # (median). The LMC layers in between differ between the species (fly L1 ends in M1 and M5, Aedes L1 only
    # distally; Aedes L2 and L3 end at one depth), so they are not used as anchors.
    get = lambda T, nm, qn: float(T[(T.landmark == nm) & (T.reg == "ME")][qn].iloc[0])  # noqa: E731
    xa = [0.0, get(La, "L1 outputs", "q10"), get(La, "T4 inputs", "q50"), 1.0]
    xf = [0.0, get(Lf, "L1 outputs", "q10"), get(Lf, "T4 inputs", "q50"), 1.0]
    warps = {"ME": (np.array(xa), np.array(xf)),
             "LO": FT.warp_from_landmarks(La, Lf, "LO", [], qs=()),  # layer-anchored in both species: no warp
             "LOP": FT.warp_from_landmarks(La, Lf, "LOP", [], qs=())}
    json.dump({k: [list(map(float, v[0])), list(map(float, v[1]))] for k, v in warps.items()},
              open(os.path.join(d, "warp.json"), "w"), indent=1)
    for k, (xp, fp) in warps.items():
        print(f"warp {k}: Aedes depth {np.round(xp, 3).tolist()} -> fly depth {np.round(fp, 3).tolist()}")


def cmd_features(run):
    d = run_dir(run)
    warps = {k: (np.array(v[0]), np.array(v[1])) for k, v in json.load(open(os.path.join(d, "warp.json"))).items()}
    fl = FT.load_fly()
    Ff = FT.build(fl, views=("full", "ME", "LO"), lmc=True)
    Ff = Ff.merge(fl["cells"][["id", "label", "set"]].rename(columns={"id": "cell"}), on="cell")
    Ff.to_parquet(os.path.join(d, "feat_fly.parquet"), index=False)
    print(f"fly features: {len(Ff)} rows ({Ff.view.value_counts().to_dict()}), {Ff.cell.nunique()} cells")
    ae = FT.apply_warp(FT.load_aedes(run), warps)
    Fa = FT.build(ae, views=("full",), lmc=True)
    Fa = Fa.merge(ae["cells"].rename(columns={"id": "cell"}), on="cell")
    Fa.to_parquet(os.path.join(d, "feat_aedes.parquet"), index=False)
    print(f"Aedes features: {len(Fa)} cells ({Fa.set.value_counts().to_dict()})")
    cov = {c: float(Fa[c].notna().mean()) for c in ("mo_ME", "mo_LO", "s_T4", "s_T5", "lat_ME", "lat_LO", "out_T4_ME")}
    print("Aedes feature coverage:", {k: round(v, 2) for k, v in cov.items()})


def classes(Ff):
    lab = Ff.label.replace(MERGE)
    n = lab[Ff.view == "full"].value_counts()
    keep = set(n[n >= MIN_TYPE].index)
    return lab.where(lab.isin(keep), "other")


def model():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=600, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1,
                                  random_state=0)


def cmd_train(run):
    from sklearn.model_selection import GroupKFold
    d = run_dir(run)
    Ff = pd.read_parquet(os.path.join(d, "feat_fly.parquet"))
    Ff["cls"] = classes(Ff)
    out = {}
    for name, lmc in (("base", False), ("lmc", True)):
        feats = FT.feature_names(lmc)
        Xm = Ff[feats].fillna(MISSING).to_numpy(float)
        y = Ff.cls.to_numpy()
        pred = np.empty(len(Ff), dtype=object)
        proba = np.zeros(len(Ff))
        for tr, te in GroupKFold(5).split(Xm, y, Ff.cell):
            m = model().fit(Xm[tr], y[tr])
            pp = m.predict_proba(Xm[te])
            pred[te] = m.classes_[pp.argmax(1)]
            proba[te] = pp.max(1)
        Ff[f"pred_{name}"], Ff[f"p_{name}"] = pred, proba
        print(f"\n[{name} features] fly 5-fold cross-validation, accuracy by view:")
        for v, g in Ff.groupby("view"):
            acc = (g[f"pred_{name}"] == g.cls).mean()
            hi = g[g[f"p_{name}"] >= MIN_P]
            print(f"  {v:5s} {acc:.1%} of {len(g)} rows; at probability >= {MIN_P}: {(hi[f'pred_{name}'] == hi.cls).mean():.1%} "
                  f"of {len(hi)} ({len(hi) / len(g):.0%} called)")
        m = model().fit(Xm, y)
        out[name] = dict(model=m, feats=feats)
        imp = pd.Series(m.feature_importances_, feats).sort_values(ascending=False)
        print("  top features:", ", ".join(f"{k} {v:.3f}" for k, v in imp.head(12).items()))
    key = ["Mi1", "Tm3", "Mi4", "Mi9", "C3", "Tm1", "Tm2", "Tm4", "Tm9", "TmY15", "Mi10", "L1", "L2", "L3", "L4", "L5"]
    rows = []
    for v, g in Ff.groupby("view"):
        for t in key:
            h = g[g.cls == t]
            if len(h):
                wrong = h[h.pred_base != h.cls].pred_base.value_counts()
                rows.append(dict(view=v, type=t, n=len(h), recall=(h.pred_base == h.cls).mean(),
                                 precision=(g[g.pred_base == t].cls == t).mean() if (g.pred_base == t).any() else np.nan,
                                 confused_with=", ".join(f"{k} {n}" for k, n in wrong.head(3).items())))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(d, "cv_fly.tsv"), sep="\t", index=False)
    print("\nper type (base features):")
    print(R.round(2).to_string(index=False))
    Ff[["cell", "view", "label", "cls", "pred_base", "p_base", "pred_lmc", "p_lmc"]].to_csv(
        os.path.join(d, "cv_fly_rows.tsv"), sep="\t", index=False)
    pickle.dump(out, open(os.path.join(d, "models.pkl"), "wb"))


def predict(models, Fa, name):
    m, feats = models[name]["model"], models[name]["feats"]
    pp = m.predict_proba(Fa[feats].fillna(MISSING).to_numpy(float))
    o = np.argsort(-pp, axis=1)
    return (m.classes_[o[:, 0]], pp[np.arange(len(pp)), o[:, 0]], m.classes_[o[:, 1]], pp[np.arange(len(pp)), o[:, 1]])


def cmd_transfer(run):
    d = run_dir(run)
    models = pickle.load(open(os.path.join(d, "models.pkl"), "rb"))
    Fa = pd.read_parquet(os.path.join(d, "feat_aedes.parquet"))
    L = Fa[Fa.set == "LMC"].copy()
    L["truth"] = L.label.str[:2]
    L["pred"], L["p"], L["second"], L["p2"] = predict(models, L, "base")
    rows = []
    for conf in ("annotated", "confirmed", "high", "medium", "low"):
        g = L[L.conf == conf]
        if len(g):
            rows.append(dict(confidence=conf, n=len(g), agree=(g.pred == g.truth).mean(),
                             as_any_LMC=g.pred.isin(["L1", "L2", "L3", "L4", "L5"]).mean()))
    print("species-transfer test: fly-trained model on the Aedes LMCs (truth = the LMCs tab)")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    g = L[L.conf.isin(["annotated", "confirmed"])]
    print("annotated LMCs, truth (rows) vs fly-model call (columns):")
    print(pd.crosstab(g.truth, g.pred).to_string())
    L[["cell", "truth", "conf", "pred", "p", "second", "p2"]].to_csv(os.path.join(d, "transfer_lmc.tsv"), sep="\t", index=False)


def cmd_predict(run):
    d = run_dir(run)
    models = pickle.load(open(os.path.join(d, "models.pkl"), "rb"))
    Fa = pd.read_parquet(os.path.join(d, "feat_aedes.parquet"))
    Fa["pred"], Fa["p"], Fa["second"], Fa["p2"] = predict(models, Fa, "base")
    Fa["type"] = np.where(Fa.p >= MIN_P, Fa.pred, "unclear")
    Fa.loc[Fa.n_t45 >= FT.GIANT, "type"] = "wide-field (CT1-like)"
    Fa["part"] = np.where(Fa.mo_ME.notna() & Fa.mo_LO.notna(), "ME+LO", np.where(Fa.mo_ME.notna(), "ME only",
                          np.where(Fa.mo_LO.notna(), "LO only", "other")))
    cols = ["cell", "set", "label", "conf", "n_t45", "n_sites", "part", "type", "pred", "p", "second", "p2", "s_T4", "s_T5",
            "mo_ME", "mo_LO", "lat_ME", "lat_LO", "out_T4_ME", "out_T5_LO"]
    Fa[cols].to_csv(os.path.join(d, "hop2_types.tsv"), sep="\t", index=False)
    C = Fa[Fa.set == "cand"]
    print(f"Aedes cells typed: {len(C)} candidates; called (p >= {MIN_P}): {(C.type != 'unclear').mean():.0%}")
    print(C.type.value_counts().head(30).to_string())
    print("by part:", pd.crosstab(C.part, C.type != "unclear").to_dict())


if __name__ == "__main__":
    run = sys.argv[1]
    steps = dict(landmarks=cmd_landmarks, features=cmd_features, train=cmd_train, transfer=cmd_transfer,
                 predict=cmd_predict)
    for s_ in (list(steps) if sys.argv[2] == "all" else sys.argv[2:]):
        print(f"\n== {s_}", flush=True)
        steps[s_](run)
