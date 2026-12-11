"""Rows or a continuous map? An explainer figure for the full-resolution chiasm patches of chiasm_patch.py.
CORRECTED 2026-12-10 by chiasm_wide.py / chiasm_fly.py: the 24 um patches sat INSIDE one band of fibers. At 60 um the
fibers run in separate bands (~3 rows of columns each); this figure shows only that there are no single-row sheets
within a band.
(David 2026-12-10: "I'm still not exactly sure what the row vs continuous situation is... maybe showing a figure
panel or two could help me grasp it?")

Top row: a SIMULATION of what the same patch would look like if the fibers of one row of columns crossed together as
a sheet, separate from the next row (the census fibers keep their real dendrite positions along the rows; across
the rows the dendrites are put on rows ROW um apart, and each row's fibers into a sheet, sheets one row spacing of
the section apart). Bottom row: the DATA.
Panels: (1) the cross-section, gray = every axon-sized profile, circles = census T4 / T5 fibers colored by where
their dendrite sits across the rows; (2) dendrite position against fiber position, both across the rows (rows =
steps); (3) how many fibers sit at each position across the rows (rows = a comb).
Needs chiasm_patch_<T>_census.tsv and _section.tsv (chiasm_patch.py analyze). No network.
Writes figures/motion/<run>/chiasm_explain_<T>.png and chiasm_explain.html.
Usage: chiasm_explain.py RUN"""
import base64
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run_dir  # noqa: E402
from chiasm_patch import AXON, ROWS  # noqa: E402

GRAY, BLUE, ORANGE = "#bdbdbd", "#0072B2", "#D55E00"


def one(d, typ, plt):
    G = pd.read_csv(os.path.join(d, f"chiasm_patch_{typ}_census.tsv"), sep="\t")
    Z = pd.read_csv(os.path.join(d, f"chiasm_patch_{typ}_section.tsv"), sep="\t")
    Z = Z[Z.area_um2.between(*AXON)]
    S = pd.read_csv(os.path.join(d, "chiasm_patch_summary.tsv"), sep="\t").set_index("type").loc[typ]
    row_np = ROWS[typ]                                   # um between rows on the neuropil
    row_sec = row_np / S.magnification_across            # ... and in the section
    rng = np.random.default_rng(0)
    da, dl = G.den_across.to_numpy(float), G.den_along.to_numpy(float)
    da = da - np.median(da)
    # ---- the simulation
    r = np.round(da / row_np)
    sim_den = r * row_np + rng.normal(0, 0.8, len(r))
    sim_acr = r * row_sec + rng.normal(0, 0.22, len(r))
    sim_alo = (dl - np.median(dl)) / S.magnification_along + rng.normal(0, 0.5, len(r))
    lim = 12.0
    rows_all = rng.integers(int(-lim // row_sec) - 1, int(lim // row_sec) + 2, len(Z))
    all_acr = rows_all * row_sec + rng.normal(0, 0.25, len(Z))
    all_alo = rng.uniform(-lim, lim, len(Z))
    # ---- the data
    dat_acr, dat_alo = G.sec_across.to_numpy(float), G.sec_along.to_numpy(float)
    m0, m1 = np.median(Z.sec_across), np.median(Z.sec_along)
    sets = [("IF each row of columns crossed as its own sheet (simulated)", all_alo, all_acr, sim_alo, sim_acr, sim_den),
            ("WHAT THE SECTION SHOWS (data)", Z.sec_along.to_numpy(float) - m1, Z.sec_across.to_numpy(float) - m0, dat_alo - m1, dat_acr - m0, da)]
    fig_, ax = plt.subplots(2, 3, figsize=(17, 11), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    vmin, vmax = np.percentile(da, [2, 98])
    for i, (ttl, ax_, ac_, fx, fy, den) in enumerate(sets):
        q = ax[i, 0]
        q.scatter(ax_, ac_, s=7, c=GRAY, lw=0)
        sc = q.scatter(fx, fy, c=den, s=70, cmap="cividis", vmin=vmin, vmax=vmax, edgecolors="#000000", linewidths=0.5)
        q.set_xlim(-lim, lim)
        q.set_ylim(-lim, lim)
        q.set_aspect("equal")
        q.set_xlabel("position in the cross-section, along the rows (um)")
        q.set_ylabel("position in the cross-section, across the rows (um)")
        q.set_title(f"{ttl}\ngray = every fiber in the section, circles = {typ} fibers", fontsize=11, loc="left")
        cb = plt.colorbar(sc, ax=q, shrink=0.8)
        cb.set_label(f"where the {typ} dendrite sits, across the rows (um)")
        q = ax[i, 1]
        q.scatter(fy, den, s=28, c=BLUE, lw=0)
        if i == 0:
            for k in range(int(vmin // row_np) - 1, int(vmax // row_np) + 2):
                q.axhline(k * row_np, color="#dddddd", lw=0.8, zorder=0)
        q.set_xlim(-lim, lim)
        q.set_xlabel("fiber position in the cross-section, across the rows (um)")
        q.set_ylabel("dendrite position across the rows (um)")
        q.set_title("rows = steps: flat levels, one per row" if i == 0 else "no steps: a smooth slope with scatter", fontsize=11, loc="left")
        q = ax[i, 2]
        bins = np.arange(-lim, lim + 0.01, 0.25)
        ha = np.histogram(ac_, bins)[0]
        hf = np.histogram(fy, bins)[0]
        ctr = 0.5 * (bins[1:] + bins[:-1])
        q.fill_between(ctr, ha / ha.max(), step="mid", color=GRAY, label="every fiber")
        q.step(ctr, hf / hf.max(), where="mid", color=BLUE, lw=1.6, label=f"{typ} fibers")
        q.set_xlim(-lim, lim)
        q.set_xlabel("position in the cross-section, across the rows (um)")
        q.set_ylabel("fibers per 0.25 um (relative)")
        q.set_title(f"rows = a comb, one tooth every {row_sec:.1f} um" if i == 0 else "no comb: fibers at every position", fontsize=11, loc="left")
        q.legend(frameon=False, loc="upper right")
        for z in ax[i]:
            z.spines[["top", "right"]].set_visible(False)
    fig_.suptitle(f"{typ} fibers crossing the second optic chiasm, one 24 um cross-section "
                  f"({len(Z):,} fibers, {len(G)} of them {typ} cells with a known dendrite position)", fontsize=13, x=0.01, ha="left")
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    p = os.path.join(d, f"chiasm_explain_{typ}.png")
    plt.savefig(p, dpi=95)
    plt.close(fig_)
    return p, dict(n_all=len(Z), n_census=len(G), row_sec=float(row_sec), row_np=float(row_np))


def main(run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = run_dir(run)
    parts = []
    for typ in ("T4", "T5"):
        p, info = one(d, typ, plt)
        b64 = base64.b64encode(open(p, "rb").read()).decode()
        parts.append(f"<h2>{typ}</h2><p>{info['n_all']:,} fibers in the section, {info['n_census']} of them {typ} cells of the census with a "
                     f"known dendrite position. Rows of columns are {info['row_np']:.1f} um apart on the neuropil, which would be "
                     f"{info['row_sec']:.1f} um in this section.</p><img src='data:image/png;base64,{b64}' style='max-width:100%'>")
        print(f"written {p}")
    html = ("<!doctype html><meta charset='utf-8'><title>Chiasm: rows or a continuous map?</title>"
            "<body style='font-family:Helvetica,Arial,sans-serif;max-width:1500px;margin:24px auto;line-height:1.45'>"
            "<h1>Second optic chiasm: rows or a continuous map?</h1>"
            "<p style='border:2px solid #D55E00;padding:10px'><b>Correction (2026-12-10, later the same day):</b> these 24 um "
            "sections are too small. A 60 um section shows that the fibers DO run in separate bands, each from a stripe of "
            "the map about three columns wide; each 24 um patch sat inside one band. What is shown here holds only WITHIN a "
            "band: there the map is continuous, without single-row sheets. See chiasm_fly.html (fly against Aedes).</p>"
            "<p>Each figure compares a simulation (top) with the data (bottom) for one 24 um cross-section of the chiasm. "
            "The simulation shows what the section would look like if the fibers from one row of columns crossed together "
            "as a sheet, separate from the next row. Within this small patch the data show a packed field with no "
            "single-row sheets: a fiber's position still tells where its dendrite sits, but smoothly, without steps.</p>"
            + "".join(parts) + "</body>")
    hp = os.path.join(d, "chiasm_explain.html")
    open(hp, "w").write(html)
    print(f"written {hp}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
