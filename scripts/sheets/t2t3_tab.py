"""The T2T3s tab of the OL targets sheet (David 2026-12-24: "Yes, add the T2T3 tab at the next sheet update", "Let's
make it T2T3s"): the right-lobe T2 / T3 candidates of scratch/motion/t2t3_search.py, built like the T4T5s tab.

Input: a status table (one row per candidate: root at the search's checkpoint, root_now, what = T3-like / T2a-like /
T2-like, soma, dist_cols = distance from the PR group 1 home column in columns, synapse counts with the PRg1toT4T5
pathway cells, SeaTable and sheet tracking) made on the update's workbook.

  points STATUS.tsv              CAVE read-only, resumable: a point on each cell, never on a synapse (David 2026-11-12):
                                 L2 skeleton (batches of 40 roots, GAP s apart), the recipe point of
                                 scripts/sheets/t4t5_tab.py (primary neurite ~10 um from the nucleus, else the middle
                                 of the longest backbone), then the nearest skeleton nodes that lie >= 1 um from
                                 every synapse site of the cell; checked: the root at the point is the cell.
                                 -> figures/t2t3_tab_points.tsv
  build STATUS.tsv SEATABLE.tsv BOOK.xlsx
                                 the tab as text (figures/<stamp>_t2t3_tab.tsv): a priority block (within NEAR
                                 columns of the home column, or a >= 3 synapse connection with a PR+1 / PR+2 / PR+3
                                 cell) and the other candidates, each nearest the home column first. Status and
                                 proofreader from the cell's rows on the other tabs, else SeaTable; blank when the
                                 cell is tracked nowhere.
  xlsx T2T3_TAB.tsv BOOK.xlsx    one-tab .xlsx in the look of BOOK's PRg1hop1 tab (import as a new tab)
"""
import argparse
import copy
import datetime
import os
import pickle
import re
import time

import numpy as np
import pandas as pd

from faab.config import fig
from faab.partners.sheet import utc_stamp

TAB = "T2T3s"
COLS = ["root_id_orig", "root_id_curr", "xyz", "side", "putative_type", "annotation", "status", "pr_date", "proofreader",
        "chk_date", "checker", "notes", "SeaTable", "link", "distance_um", "pathway_synapses", "soma",
        "confirmed_type", "reason", "tracked_in"]
SHEET_TABS = ("PRg1toT4T5", "PRs", "PRg1hop1", "PRg1hop2", "PRg2hop1", "Mi1s", "LMCs", "T4T5s")
STATUS_RANK = {"checked": 0, "twigs_reviewed": 1, "proofread": 1, "complete": 2, "adequate": 2, "review": 3, "to_review": 3,
               "in progress": 4, "needs_extending": 5, "incomplete": 5, "missing soma": 6, "stopped": 7}
NEAR = 15.0    # um: the priority block's distance limit. Distances are in um since 2026-12-29 (David: "Replace
#                distance_columns with a um metric"; listed to the nearest STEP um like the other tabs); the limit was
#                3 columns until then (16.5 um in the medulla). The status table needs a dist_um column
#                (scratch/motion/t2t3_home.py); scripts/sheets/distance_um.py converted the live tab that night.
STEP = 25.0
VOXNM = np.array([16.0, 16.0, 45.0])
SKELS = fig("t2t3_tab_skels.pkl")
POINTS_TSV = fig("t2t3_tab_points.tsv")
GAP = 5.0
COLOR = {"T3-like": "#0072B2", "T2a-like": "#E69F00", "T2-like": "#CC79A7", "T-like": "#009E73", "Tm-like": "#999999"}  # Okabe-Ito
SHAPE = {"T3-like": "medulla arbor in the proximal layers only", "T2a-like": "medulla arbor mostly in the proximal layers",
         "T2-like": "medulla arbor in the distal and the proximal layers", "other arbor": "medulla arbor in other layers"}
TYPE = {"other arbor": "T-like"}  # the tab's word for a cell on the T side whose medulla arbor fits none of the three
# 2026-12-27 rebuild (David, from Yerbol Kurmangaliyev: "nearly all T2-like and T2a-like are actually most likely to be
# Tm cells"): the status table now carries 'call' (T / Tm / open) and 'call_why' from the cell body side (nucleus
# nearer the lobula plate or the lamina), the cable (leaves the medulla on the distal side = Tm) and, where there is
# neither, the wiring (tmp/t2t3_call.py). Tm cells go to a third block, 'likely Tm cells'.
TM_BLOCK = 2
SOMA = {"proximal side (T-like)": "T-cell side", "distal side (Tm-like)": "Tm side"}


def vox_text(p_nm):
    v = np.round(np.asarray(p_nm, float) / VOXNM).astype(int)
    return f"{v[0]}, {v[1]}, {v[2]}"


def cur_root(x):
    """the candidate's root now (text): root_now, else the search's root"""
    r = str(x.root_now) if pd.notna(x.root_now) and str(x.root_now) not in ("", "<NA>", "nan") else str(x.root)
    return r.split(".")[0]


def cmd_points(a):
    from fafbseg import flywire
    from scipy.spatial import cKDTree
    from faab import synsnap
    from faab.clients.cave import DATASTACK, client as cave_client, supervoxels_at_xyz, throttle
    from faab.partners.top10_xyz import backbone_midpoint_nm, primary_neurite_point_nm
    S = pd.read_csv(a.status, sep="\t", dtype={"root": str, "root_now": str})
    roots = list(dict.fromkeys(cur_root(x) for x in S.itertuples()))
    sk = pickle.load(open(SKELS, "rb")) if os.path.exists(SKELS) else {}
    todo = [r for r in roots if r not in sk]
    print(f"cells {len(roots)}; skeletons cached {len(roots) - len(todo)}; to fetch {len(todo)} in batches of 40", flush=True)
    t0, t = time.time(), 0.0
    for b in range(0, len(todo), 40):
        part = todo[b:b + 40]
        t = throttle(t, GAP)
        try:
            got = flywire.get_l2_skeleton([int(r) for r in part], dataset=DATASTACK, max_threads=1, omit_failures=True, progress=False)
        except Exception as e:  # a server error: wait minutes, one retry, then stop (CAVE rule)
            print(f"  batch {b} failed: {str(e)[:120]}; waiting 5 min, one retry", flush=True)
            time.sleep(300)
            got = flywire.get_l2_skeleton([int(r) for r in part], dataset=DATASTACK, max_threads=1, omit_failures=True, progress=False)
        for s_ in got:
            sk[str(s_.id)] = s_
        t = time.time()
        for r in part:
            sk.setdefault(r, None)
        pickle.dump(sk, open(SKELS, "wb"))
        print(f"  skeletons {min(b + 40, len(todo))}/{len(todo)} at {time.time() - t0:.0f} s", flush=True)
    c = cave_client()
    t = throttle(t, GAP)
    latest = dict(zip(roots, np.asarray(c.chunkedgraph.is_latest_roots([int(r) for r in roots])).astype(bool)))
    t = time.time()
    succ = {}
    for r in [r for r in roots if not latest[r]]:
        t = throttle(t, 15.0)
        succ[r] = [str(int(x)) for x in np.atleast_1d(c.chunkedgraph.get_latest_roots(int(r)))]
        t = time.time()
        print(f"   {r} edited -> {succ[r]}", flush=True)
    # nuclei of the current roots (one live query; expired roots left out, they get the backbone point)
    nuc = {}
    live = [int(r) for r in roots if latest[r]]
    try:
        t = throttle(t, GAP)
        N = c.materialize.live_query("nuclei_v1_aedes", datetime.datetime.now(datetime.timezone.utc), filter_in_dict={"pt_root_id": live})
        t = time.time()
        for r, p in zip(N.pt_root_id.astype(str), N.pt_position):
            nuc.setdefault(r, []).append(np.asarray(p, float) * (VOXNM if np.max(p) < 1e5 else 1.0))
        print(f"nuclei: {len(N)} on {len(nuc)} of {len(live)} cells", flush=True)
    except Exception as e:
        print(f"nuclei lookup failed ({str(e)[:100]}): backbone points for every cell", flush=True)
    snap = synsnap.Snapshot(log=lambda *_: None)
    ids = [int(r) for r in roots]
    O = snap.synapses(pre=ids, when="latest", positions=True)
    I = snap.synapses(post=ids, when="latest", positions=True)
    site = {}
    for r, g in O.groupby("pre_root"):
        site.setdefault(str(int(r)), []).append(g[["pre_x", "pre_y", "pre_z"]].to_numpy(float) * VOXNM)
    for r, g in I.groupby("post_root"):
        site.setdefault(str(int(r)), []).append(g[["post_x", "post_y", "post_z"]].to_numpy(float) * VOXNM)
    cand, how = {}, {}
    for r in roots:
        s_ = sk.get(r)
        if s_ is None or s_.n_nodes < 2:
            continue
        xyz = s_.nodes[["x", "y", "z"]].to_numpy(float)
        pt, h = None, ""
        if r in nuc and len(nuc[r]) == 1 and s_.n_nodes >= 5:
            pt, geo = primary_neurite_point_nm(s_, nuc[r][0])
            if pt is not None:
                h = f"primary neurite ~{geo:.0f} um from the nucleus"
        if pt is None:
            pt, h = backbone_midpoint_nm(s_), "middle of the longest backbone"
        P = np.concatenate(site[r]) if r in site else np.zeros((0, 3))
        far = cKDTree(P).query(xyz)[0] if len(P) else np.full(len(xyz), np.inf)
        order = np.argsort(np.linalg.norm(xyz - pt, axis=1))
        good = [i for i in order if far[i] >= 1000.0][:6]
        if len(good) < 3:
            good = list(np.argsort(-far)[:6])
            h = "skeleton node farthest from the cell's synapses"
        cand[r], how[r] = [(xyz[i], float(far[i])) for i in good], h
    print(f"cells with candidate points {len(cand)} of {len(roots)}", flush=True)
    done, out = set(), {}
    for k in range(6):
        trial = {r: vox_text(cand[r][k][0]) for r in cand if r not in done and k < len(cand[r])}
        if not trial:
            break
        sv = dict(zip(trial, supervoxels_at_xyz(list(trial.values()))))
        keys = [r for r in trial if sv[r]]
        t = throttle(t, GAP)
        now = dict(zip(keys, (str(int(x)) for x in c.chunkedgraph.get_roots([sv[r] for r in keys])))) if keys else {}
        t = time.time()
        for r, x in trial.items():
            rn = now.get(r, "0")
            ok = rn == r or rn in succ.get(r, ())
            if ok or k == len(cand[r]) - 1:
                out[r] = dict(root=r, xyz=x, how=how[r], um_from_synapse=round(min(cand[r][k][1], 9.9e7) / 1000.0, 2), root_now=rn, ok=ok)
                done.add(r)
        print(f"  check pass {k + 1}: {len(trial)} points, on the cell {sum(out[r]['ok'] for r in trial if r in out)}", flush=True)
    P_ = pd.DataFrame(out.values())
    P_.to_csv(POINTS_TSV, sep="\t", index=False)
    print(f"points {len(P_)} of {len(roots)}; on the cell {int(P_.ok.sum())}; how: {P_.how.str.replace(r' ~\d+ um', ' ~N um', regex=True).value_counts().to_dict()}"
          f"; written {POINTS_TSV}", flush=True)


def sheet_rows(book):
    """{root_id_curr: [(tab, status, proofreader, pr_date, checker, chk_date)]} of the workbook's tracking tabs"""
    import openpyxl
    from faab.partners.sheet import cell_text as s, scan_book
    out = {}
    for x in scan_book(openpyxl.load_workbook(book)):
        if x["tab"] not in SHEET_TABS:
            continue
        v = x["values"]
        r = s(v.get("root_id_curr")) or s(v.get("root_id_orig"))
        if r.isdigit():
            out.setdefault(r, []).append((x["tab"], s(v.get("status")), s(v.get("proofreader")), v.get("pr_date"),
                                          s(v.get("checker")), v.get("chk_date")))
    return out


def pathway_text(x):
    parts = []
    for way, word in (("from", "from"), ("onto", "onto")):
        for hop in ("PR+1", "PR+2", "PR+3", "T4T5-1"):
            n = getattr(x, f"{way}_{hop.replace('+', '_').replace('-', '_')}", 0)
            if pd.notna(n) and int(n) > 0:
                parts.append(f"{word} {hop}: {int(n)}")
    return "; ".join(parts)


def links(R, stamp):
    from faab import nglink
    from faab.clients.cave import client as cave_client, throttle
    client, t, out = cave_client(), 0.0, {}
    for name, g in (("priority", R[R.block == 0]), ("others", R[R.block == 1].head(100)), ("tm", R[R.block == TM_BLOCK].head(100))):
        neurons = [{"name": f"{k} ({(g.putative_type == k).sum()})", "color": COLOR[k], "ids": g[g.putative_type == k].root_id_curr.tolist()}
                   for k in COLOR if (g.putative_type == k).any()]
        if not neurons:
            continue
        spec = {"meshes": [{"kind": "OL", "segments": ["21", "22", "23"], "alpha": 0.12}], "neurons": neurons, "layout": "3d",
                "select": neurons[0]["name"]}
        state = nglink.clean_state(nglink.build(spec))
        open(fig(f"{stamp}_t2t3_tab_{name}_ng.txt"), "w").write(nglink.to_url(state) + "\n")
        t = throttle(t)
        out[name] = client.state.build_neuroglancer_url(client.state.upload_state_json(state), ngl_url="https://spelunker.cave-explorer.org")
        print(f"  {name}: {out[name]}", flush=True)
    return out


def cmd_build(a):
    from faab.partners.sheet import seatable_label
    stamp = utc_stamp()
    S = pd.read_csv(a.status, sep="\t", dtype={"root": str, "root_now": str})
    S.columns = [c.replace("+", "_").replace("-", "_") for c in S.columns]
    st = pd.read_csv(a.seatable, sep="\t", dtype=str).fillna("")
    st = st[st.root_now.str.fullmatch(r"\d{15,}")].drop_duplicates("root_now").set_index("root_now")
    O = pd.read_csv(POINTS_TSV, sep="\t", dtype={"root": str, "root_now": str})
    O = O[O.ok.astype(str) == "True"]
    xyz, root_now = dict(zip(O.root, O.xyz)), dict(zip(O.root, O.root_now))
    SR = sheet_rows(a.book)
    # what people typed on the T2T3s tab itself is kept: confirmed_type, checker, chk_date, their own notes, and a
    # status / proofreader the other tabs and SeaTable do not have
    import openpyxl
    from faab.partners.sheet import cell_text as s, scan_book
    own = {}
    for y in scan_book(openpyxl.load_workbook(a.book)):
        if y["tab"] == TAB:
            for k in ("root_id_curr", "root_id_orig"):
                if s(y["values"].get(k)).isdigit():
                    own.setdefault(s(y["values"].get(k)), y["values"])
    made = ("soma on Tm side", "soma on Tm side?", "no point found on the cell", "fiber leaves the medulla on the Tm side", "wired like the Tm cells")
    recs = []
    for x in S.itertuples(index=False):
        r0 = str(x.root).split(".")[0]
        r = cur_root(x)
        cur = root_now.get(r) or r
        cur = r if cur == "0" else cur
        s_ = st.loc[cur] if cur in st.index else (st.loc[r] if r in st.index else None)
        label = seatable_label(s_) if s_ is not None else ""
        rows = SR.get(cur, [])
        best = min(rows, key=lambda y: STATUS_RANK.get(y[1].lower(), 9)) if rows else None
        status = best[1] if best else (s_["status"] if s_ is not None else "")
        notes = []
        if r not in xyz:
            notes.append("no point found on the cell")
        soma = SOMA.get(x.soma, "" if x.soma == "no nucleus" else "between the two sides")
        call = getattr(x, "call", "")
        tm = call == "Tm"
        if tm or (call == "open" and isinstance(getattr(x, "call_why", None), str) and x.call_why):
            notes.append(str(x.call_why))
        elif soma == "Tm side":
            notes.append("soma on Tm side")
        o = own.get(cur) or own.get(r) or own.get(r0) or {}
        notes += [t for t in (p.strip() for p in s(o.get("notes")).split(";")) if t and t not in made and t not in notes]
        n_lo = int(x.out_LO_R) if pd.notna(x.out_LO_R) else 0
        n_out = int(x.n_out) if pd.notna(x.n_out) else 0
        why = [SHAPE[x.what], f"{n_lo} of {n_out} outputs in the lobula"]
        d = float(x.dist_um) if pd.notna(getattr(x, "dist_um", np.nan)) else np.nan
        strong = int(x.n_strong_main) if pd.notna(x.n_strong_main) else 0
        if not status and s(o.get("status")):  # typed on this tab only
            status = s(o.get("status"))
        recs.append(dict(root_id_orig=r0, root_id_curr=cur, xyz=xyz.get(r, ""), side="R",
                         putative_type="Tm-like" if tm else TYPE.get(x.what, x.what), annotation=label,
                         status=status, pr_date=(best[3] if best else "") or o.get("pr_date") or "",
                         proofreader=(best[2] if best and best[2] else (s_["proofreader"] if s_ is not None else "")) or s(o.get("proofreader")),
                         chk_date=(best[5] if best else "") or o.get("chk_date") or "", checker=(best[4] if best else "") or s(o.get("checker")),
                         notes="; ".join(notes),
                         SeaTable=f"present: {label}" if label else "", link="",
                         distance_um="" if np.isnan(d) else str(int(round(d / STEP) * STEP)), pathway_synapses=pathway_text(x), soma=soma,
                         confirmed_type=s(o.get("confirmed_type")), reason="; ".join(why), tracked_in="; ".join(dict.fromkeys(y[0] for y in rows)),
                         _d=d if not np.isnan(d) else 1e9, block=TM_BLOCK if tm else (0 if (d <= NEAR or strong >= 1) else 1)))
    R = pd.DataFrame(recs).drop_duplicates("root_id_curr")
    R = R.sort_values(["block", "_d", "root_id_curr"])
    for c in ("pr_date", "chk_date"):
        R[c] = R[c].map(lambda v: v.strftime("%Y-%m-%d") if isinstance(v, datetime.datetime) else ("" if pd.isna(v) else v))
    L = links(R, stamp)
    now = datetime.datetime.now(datetime.timezone.utc)
    lines = [f">>> T2 / T3 candidates, right optic lobe: {len(R)} cells, nearest to the PR group 1 axis first (updated {now:%Y-%m-%d %H:%M} UTC)"]
    titles = {0: (f"priority: {{n}} cells within {NEAR:.0f} µm of the PR group 1 axis, or with a connection of 3 or more synapses "
                  "to a PR+1 / PR+2 / PR+3 cell ({k})", "priority"),
              1: ("other candidates: {n} cells ({k}); the link shows the nearest 100", "others"),
              TM_BLOCK: ("likely Tm cells, not T2 / T3: {n} cells (soma on the Tm side, a fiber leaving the medulla on the Tm side, or "
                         "wired like the Tm cells; the reason is in notes); the link shows the nearest 100", "tm")}
    for b in (0, 1, TM_BLOCK):
        g = R[R.block == b]
        if not len(g):
            continue
        n = g.putative_type.value_counts()
        title = [""] * len(COLS)
        title[0] = titles[b][0].format(n=len(g), k=", ".join(f"{k} {int(n.get(k, 0))}" for k in COLOR if n.get(k, 0)))
        title[COLS.index("link")] = L.get(titles[b][1], "")
        lines.append("\t".join(title).rstrip("\t"))
        lines.append("\t".join(COLS))
        for y in g[COLS].itertuples(index=False):
            lines.append("\t".join("" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v).replace("\t", " ") for v in y))
        lines.append("")
    lines += [
        "note: how the cells were found - cells of the right optic lobe with inputs in the medulla and outputs in the "
        "lobula, as T2 and T3 cells have in the fly. What tells a T2 / T3 cell from a Tm cell is the soma: T cells have it "
        "beside the lobula plate (with the T4 / T5 somas), Tm cells beside the lamina. The soma column says which side; "
        "'between the two sides' = a soma beside the proximal medulla, which does not decide it; blank = no soma attached "
        "yet, so tracing such a cell to its soma is the first step. Where the soma does not decide, the cell's wiring "
        "does: T cells make almost no output synapses in the medulla and get no input from lamina cells.",
        "note: putative_type is the shape of the medulla arbor: T3-like (proximal layers only), T2a-like (mostly proximal), "
        "T2-like (distal and proximal), T-like (a T cell by its soma or wiring, with another arbor shape), Tm-like (see the last block). A T2-like arbor "
        "alone does not make a T2 cell: nearly all cells with that arbor are Tm cells.",
        "note: distance_um = median distance of the cell's synapses in the right medulla and lobula from the PR group 1 "
        "axis (the line through the PR group 1 path), in µm, to the nearest 25 µm; "
        "pathway_synapses = its synapses today with the cells of the PRg1toT4T5 tab (PR+1, PR+2, PR+3, T4T5-1).",
        "note: to confirm, write the type in confirmed_type (T2, T2a, T3, or what the cell is instead) and your name in "
        "checker (date in chk_date).",
        "note: the links on the block lines show the cells colored by shape: T3-like blue, T2a-like orange, T2-like "
        "reddish purple, T-like bluish green, Tm-like grey."]
    out = fig(f"{stamp}_t2t3_tab.tsv")
    open(out, "w").write("\n".join(lines) + "\n")
    print(pd.crosstab(R.block.map({0: "priority", 1: "others", TM_BLOCK: "likely Tm"}), R.putative_type).to_string())
    print(f"rows {len(R)}; with a point {int((R.xyz != '').sum())}; status {R.status.replace('', '(blank)').value_counts().to_dict()}; "
          f"tracked on other tabs {int((R.tracked_in != '').sum())}; in SeaTable {int((R.SeaTable != '').sum())}; soma {R.soma.replace('', '(none found)').value_counts().to_dict()}; "
          f"roots changed since the search {int((R.root_id_orig != R.root_id_curr).sum())}; written {out}")


def cmd_xlsx(a):
    """one-tab .xlsx in the look of BOOK's PRg1hop1 tab (as scripts/sheets/t4t5_tab.py xlsx)"""
    import openpyxl
    from openpyxl.utils import get_column_letter
    from faab.pr.prs_tab import as_date
    wb = openpyxl.load_workbook(a.book)
    src = wb["PRg1hop1"]
    s_hdr = {str(src.cell(2, c).value).strip(): c for c in range(1, src.max_column + 1) if src.cell(2, c).value}
    plain = next(r for r in range(3, src.max_row + 1) if str(src.cell(r, 1).value or "").strip().isdigit()
                 and not any(src.cell(r, c).fill is not None and src.cell(r, c).fill.fill_type == "solid"
                             for c in range(1, src.max_column + 1)))
    if TAB in wb.sheetnames:
        wb.remove(wb[TAB])
    out = wb.create_sheet(TAB)
    out.sheet_view.showGridLines = src.sheet_view.showGridLines
    near = {"side": "PRtype", "putative_type": "PRtype", "distance_um": "status", "pathway_synapses": "notes", "soma": "status",
            "confirmed_type": "annotation", "reason": "notes", "tracked_in": "notes"}
    widths = {"side": 6, "putative_type": 12, "distance_um": 11, "pathway_synapses": 34, "soma": 12, "confirmed_type": 14,
              "reason": 60, "tracked_in": 22}
    for j, name in enumerate(COLS, 1):
        sc = s_hdr.get(name) or s_hdr.get(near.get(name, ""), None)
        d = src.column_dimensions.get(get_column_letter(sc)) if sc else None
        out.column_dimensions[get_column_letter(j)].width = widths.get(name) or (d.width if d is not None and d.width else 14)
    lines = open(a.tsv).read().rstrip("\n").split("\n")
    for i, ln in enumerate(lines, 1):
        cells = ln.split("\t")
        first = cells[0]
        kind = ("title" if first.startswith(">>>") or first.startswith("note:") else "header" if first == COLS[0] else
                "data" if first.isdigit() else "block" if first else "blank")
        style_row = {"title": 1, "header": 2, "data": plain, "block": 1, "blank": None}[kind]
        for j, text in enumerate(cells, 1):
            name = COLS[j - 1] if j <= len(COLS) else ""
            sc = s_hdr.get(name) or s_hdr.get(near.get(name, ""), None) or 1
            v = text if text != "" else None
            if kind == "data" and name in ("pr_date", "chk_date") and v:
                v = as_date(v) or v
            if kind == "data" and name == "distance_um" and v:
                v = float(v)
            c = out.cell(i, j)
            if style_row:
                c._style = copy.copy(src.cell(style_row, sc if kind in ("data", "header") else 1)._style)
            if kind in ("block", "header", "title") and v:
                f = copy.copy(c.font)
                f.b = True
                c.font = f
            if isinstance(v, str) and v.startswith("http"):
                c.hyperlink = v
            c.value = v
            if isinstance(v, datetime.datetime):
                c.number_format = 'yy"-"mm"-"dd'
            if isinstance(v, float):
                c.number_format = "0.0"
    if a.full:  # the whole workbook with the new tab, for checks that read every tab (the bot)
        wb.save(a.full)
        print(f"full workbook {a.full}")
    for ws in list(wb.worksheets):
        if ws is not out:
            wb.remove(ws)
    path = fig(f"{utc_stamp()}_FAABopticlobetargets-{TAB}.xlsx")
    wb.save(path)
    print(f"wrote {path}: {len(lines)} lines")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("points")
    p.add_argument("status")
    p = sub.add_parser("build")
    p.add_argument("status")
    p.add_argument("seatable")
    p.add_argument("book")
    p = sub.add_parser("xlsx")
    p.add_argument("tsv")
    p.add_argument("book")
    p.add_argument("--full", help="also save the whole workbook with the T2T3s tab added, at this path")
    a = ap.parse_args()
    {"points": cmd_points, "build": cmd_build, "xlsx": cmd_xlsx}[a.cmd](a)


if __name__ == "__main__":
    main()
