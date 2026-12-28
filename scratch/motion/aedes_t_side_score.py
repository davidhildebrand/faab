"""Aedes: can wiring and layer features together predict the cell body side (T side vs Tm side)? Trained and tested on
the cells with a nucleus (tmp/aedes_t2_tm_features.tsv), cross-validated, overall and inside each arbor shape; then
every cell without a nucleus gets a score (out-of-fold for the labeled cells).
Usage: aedes_t_side_score.py -> tmp/aedes_t_side_score.tsv"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from faab.config import REPO, TMP  # noqa: E402,F401

F = pd.read_csv(os.path.join(TMP, "aedes_t2_tm_features.tsv"), sep="\t", dtype={"root": str})
feats = [c for c in F.columns if c not in ("root", "soma", "kind", "narrow")]
# labels, stricter since 2026-12-27 (tmp/soma_ratio_check.py): r = distance to the lobula plate / (distance to the
# lamina + distance to the lobula plate). Fly T2 / T2a / T3: 99% below 0.36; fly Tm / Mi: 1% below 0.3, 12% below
# 0.5. T side = r < 0.3, Tm side = r >= 0.5; cell bodies in between are left out of the training and scored.
Q = pd.read_csv(os.path.join(REPO, "figures/motion/20261206/t2t3_search_v2.tsv"), sep="\t", usecols=["root", "um_LA", "um_LOP"], dtype={"root": str})
F = F.merge(Q, on="root", how="left")
F["r"] = F.um_LOP / (F.um_LA + F.um_LOP)
F["soma"] = np.where(F.r.isna(), "no nucleus", np.where(F.r < 0.3, "proximal side (T-like)", np.where(F.r >= 0.5, "distal side (Tm-like)", "between")))
lab = F.soma.isin(["proximal side (T-like)", "distal side (Tm-like)"])
y = (F.soma == "proximal side (T-like)").astype(int).to_numpy()
X = F[feats].fillna(0).to_numpy(float)
short = {"proximal only (T3-like)": "T3-like", "mostly proximal (T2a-like)": "T2a-like", "distal + proximal (T2- or Tm-like)": "T2-like", "other (Tm-like)": "other arbor"}
F["arbor"] = F.kind.map(short)
print(f"cells {len(F)}; with a nucleus {int(lab.sum())} (T side {int(y[lab].sum())}, Tm side {int((1 - y[lab]).sum())}); features {len(feats)}")


def cv_scores(make, Xl, yl, seeds=(0, 1, 2)):
    out = np.zeros(len(yl))
    for s in seeds:
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(Xl, yl):
            m = make().fit(Xl[tr], yl[tr])
            out[te] += m.predict_proba(Xl[te])[:, 1]
    return out / len(seeds)


models = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")),
          "boosted trees": lambda: GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)}
Xl, yl, arb = X[lab.to_numpy()], y[lab.to_numpy()], F.arbor[lab].to_numpy()
best = None
for name, make in models.items():
    p = cv_scores(make, Xl, yl)
    line = [f"all {roc_auc_score(yl, p):.3f}"]
    for a in ("T3-like", "T2a-like", "T2-like", "other arbor"):
        m = arb == a
        if yl[m].sum() >= 3 and (1 - yl[m]).sum() >= 3:
            line.append(f"{a} {roc_auc_score(yl[m], p[m]):.3f} ({int(yl[m].sum())} T / {int((1 - yl[m]).sum())} Tm)")
    m = np.isin(arb, ["T2-like", "other arbor"])
    line.append(f"T2-like + other {roc_auc_score(yl[m], p[m]):.3f}")
    print(f"{name}: cross-validated AUC, " + "; ".join(line))
    if best is None or roc_auc_score(yl[m], p[m]) > best[2]:
        best = (name, p, roc_auc_score(yl[m], p[m]))
name, p, _ = best
print(f"\nusing {name}. Within the T2-like and other arbors (cells with a nucleus):")
m = np.isin(arb, ["T2-like", "other arbor"])
for thr in (0.3, 0.5, 0.7, 0.9):
    hit = p[m] >= thr
    tp, fp = int((hit & (yl[m] == 1)).sum()), int((hit & (yl[m] == 0)).sum())
    print(f"  score >= {thr}: {tp} of {int(yl[m].sum())} T-side cells found; {fp} of {int((1 - yl[m]).sum())} Tm-side cells let in; "
          f"of the cells let in, {100 * tp / max(tp + fp, 1):.0f}% are T-side")
# what the model uses
gb = models["boosted trees"]().fit(Xl[m], yl[m])
imp = pd.Series(gb.feature_importances_, index=feats).sort_values(ascending=False).head(10)
print("\nmost used features inside the T2-like and other arbors: " + ", ".join(f"{k} {v:.2f}" for k, v in imp.items()))
# scores for every cell: out-of-fold for the labeled ones, the full model for the rest
full = models[name]().fit(Xl, yl)
F["t_side_score"] = np.nan
F.loc[lab, "t_side_score"] = p
F.loc[~lab, "t_side_score"] = full.predict_proba(X[(~lab).to_numpy()])[:, 1]
for nm in ("no nucleus", "between"):
    U = F[F.soma == nm]
    print(f"\ncells with soma '{nm}', by arbor and score:")
    print(pd.crosstab(U.arbor, pd.cut(U.t_side_score, [0, 0.1, 0.3, 0.7, 0.9, 1.0], include_lowest=True)).to_string())
F[["root", "soma", "r", "arbor", "narrow", "t_side_score"] + feats].to_csv(os.path.join(TMP, "aedes_t_side_score.tsv"), sep="\t", index=False)
print("written tmp/aedes_t_side_score.tsv")
