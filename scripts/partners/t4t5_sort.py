"""Order the PRg1toT4T5 upstream blocks by photoreceptor paths and a spatial penalty, mark the putative LMCs, and mark
the PR groups that feed the targets on the PRs tab (David 2026-11-11/12: "a spatial penalty for sorting the hops ...
proximity to a line/axis connecting the PRg1 terminals and the T4/T5"; "cross-reference the T4T5-2 list with the
putative LMCs and add 'putative L#' notes. Sort these toward the top"; a distance column "far off to the right";
rows are no identifiers; after the 'PRgroupAny' test: "sorting these targets to the top of their respective blocks
... moving the LOW PRIORITY ones out into their respective blocks ... for the PRs we can highlight those PR groups
as being higher priority on the PRs tab").

Home column of PR group 1, one line per right optic-lobe neuropil (synapse positions, um):
  ME   from the median PR+1 -> PR+2 synapse (distal medulla) to the median input synapse of the PR+3 targets in ME
       (the T4 dendrites, proximal); this line runs ~23 deg from the medulla's thickness direction (2026-11-11 test).
  LO   through the median input synapse of the targets in LO (T5 dendrites), along the lobula's thickness.
  LOP  through the median output synapse of the targets in LOP (their axon terminals), along the lobula plate's thickness.
  LA   through the median PR group 1 -> PR+1 synapse, along the lamina's thickness.
  Thickness = from the nearest point on the face toward the neighbor neuropil (LA: ME; ME: LA; LO: ME; LOP: LO) to the
  nearest point on the opposite face. A synapse's distance = its perpendicular distance from its neuropil's line, in
  column spacings: ME 5.5 um (nearest-neighbor spacing of the R7 terminals of 36 PR groups, 2026-11-11), other
  neuropils scaled by sqrt(face area / ME face area) (same column count everywhere).
Per cell: the median distance of its path synapses inside those four neuropils - T4T5-1 cells: their synapses onto
the PR+3 targets; T4T5-2 cells: their synapses onto the cells their row lists. Groups: up to 2, 2-3, 3-4, more than 4
columns apart, none in the optic lobe.

Photoreceptor paths (any PR on the PRs tab, any group or status; >= PATH_THR synapses per connection, as for PR group
1): PR -> X -> Y -> target. T4T5-2 rows whose cell is an X, T4T5-1 rows whose cell is a Y are 'on a path'.
X / Y cells that are on NO row of the tab (they feed a PR+2 cell, or a wide-field cell whose inputs the T4T5-2 block
does not follow, or they feed a target now but did not when T4T5-1 was built) are ADDED: X to T4T5-2, Y to T4T5-1
(tracking from the other tabs, a point on the cell, cable from the L2 skeleton). LOW PRIORITY rows on a path move into
their main block (T4T5-1 / T4T5-2; the very large PR+1 / PR+2 cells into PR+1 / PR+2); a moved row whose cell already
has a row there is dropped when its notes add nothing (its cable is kept if larger), else moved (the sync's collapse
merges it); emptied LOW PRIORITY blocks go.

Writes:
  - row order in T4T5-1 / T4T5-2 (and LOW PRIORITY T4T5): on a path first, then (T4T5-2) putative LMCs, then the
    rest; inside each by distance group, then the old order; column A light blue on rows on a path;
  - notes (T4T5-2 rows whose live cell is on the LMCs tab): 'putative L3 (high confidence)' etc. (an earlier such part
    is replaced, other text kept; skipped when the row's own annotation names another type);
  - the distance column two columns right of the last used column (re-used later), header DIST;
  - block titles: cell counts, the order clause; the note rows (distance, paths, tracked_in wording);
  - PRs tab: every group with a PR on a path gets a line in column B of its 'group N' line (PRs, distance); groups
    whose path PRs sit within PRS_NEAR columns (median) get column A light blue.
Rows move with their values, styles, links and heights (any 'rN' left in notes follows, renumber_refs).
Read-only toward CAVE (is_latest_roots, throttled get_latest_roots, point lookups, nucleus query, L2 skeletons for
added cells; synapse snapshot caught up to now). Writes tmp/<stamp>_t4t5_sort_full.xlsx (printed as 'full workbook
...' for update_book.py), figures/t4t5/<stamp>_t4t5_sort.tsv, figures/t4t5/<stamp>_t4t5_sort_changes.tsv and
figures/t4t5/<stamp>_t4t5_home_column_lines.json (the lines, faab.partners.home_column; read by home_column_sort.py).
Since 2026-11-25 the LA / LO / LOP line directions come from their layers (HC.refine: photoreceptor sites in LA, T5
dendrite sites in LO, T4/T5 terminal sites in LOP, from the PRs and T4T5s tabs), the mesh rule only as the fallback.
SINCE 2026-12-29 DISTANCES ARE IN UM, NOT COLUMNS (David: "we don't have a good column measurement yet, so we may as
well not pretend to"; "Round the distance to 25 um. Still rank larger synapse numbers higher"): a synapse's distance =
its perpendicular distance from its neuropil's line in um; the sheet lists a cell's median to the nearest 25 um
(header HC.DIST_UM; the old 'columns apart' header is renamed). Row order inside the T4T5-1 / T4T5-2 blocks: path
rows first, (T4T5-2) putative LMCs, then by listed distance, inside each distance the most synapses first (nsyn_out).
The T4T5 block (the targets) is ordered here too: by each target's own distance (median over its input and output
synapses in the four neuropils, as on the T4T5s tab), then by its strongest path connection (nsyn). PR groups on the
PRs tab are 'near' (light blue) within PRS_NEAR um (20 um = the earlier 4 lamina columns).
Usage: t4t5_sort.py --book BOOK.xlsx [--tab PRg1toT4T5]"""
import argparse
import copy
import importlib.util
import os
import re
import time

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Font, PatternFill

from faab import ol_meshes, synsnap
from faab.clients.cave import client as cave_client, throttle
from faab.config import DATA, TMP, fig
from faab.partners import home_column as HC
from faab.partners.reconcile import renumber_refs
from faab.partners.sheet import RULES_PREFIX, cell_text as s, utc_stamp

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("hop_in2_block", os.path.join(_here, "hop_in2_block.py"))
HIB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(HIB)
SS = HIB.SS
TIB = HIB.TIB

VOX = HC.VOX  # um per voxel
LABELS = HC.LABELS
ME_COL_UM = HC.ME_COL_UM
DIST = HC.DIST_UM  # the distance column's header (the old 'columns apart' header is recognized and renamed)
NO_DIST = 10 ** 6   # sort value of a cell with no synapses in the right optic lobe: last
IDS = re.compile(r"\d{15,}")
T4T5_TITLE = "T4T5 (the targets = PR+3, 3 connections downstream of the PRs)"
KIND_HOP = {"in1": "T4T5-1", "low_in1": "T4T5-1", "in2": "T4T5-2", "low_in2": "T4T5-2"}
MAIN_OF = {"low_in1": "in1", "low_in2": "in2"}
COUNTED = {"in1": "T4T5-1", "low_in1": "T4T5-1", "in2": "T4T5-2", "low_in2": "T4T5-2", "hop1": "PR+1", "hop2": "PR+2",
           "low_path": ("PR+1", "PR+2")}
LMC_PART = re.compile(r"^(putative (L[1-5]|LMC, type unclear) \((annotated|(high|medium|low) confidence)\)|L[1-5] \(confirmed\))$")
ORDER_TXT = ("order: {lmc}by distance from the PR group 1 axis (column '{dist}' far right, to the nearest 25 µm; no "
             "synapses in the right optic lobe last); within each distance the most synapses first (nsyn_out)")
NOTE_DIST = ("note: distance from PR group 1 axis (far-right column; in µm since 2026-12-29, to the nearest 25 µm) = "
             "the median distance of the cell's synapses from the line through the PR group 1 path - in the medulla "
             "from the PR+1 -> PR+2 synapses to the first targets' dendrites, in the lobula, lobula plate and lamina "
             "through the path's synapses there, across the layers. T4T5 cells: all their synapses in the right optic "
             "lobe; T4T5-1 cells: their synapses onto the T4T5 cells; T4T5-2 cells: onto the cells their row lists. "
             "Blank = no such synapses in the right optic lobe. "
             "'putative L# (... confidence)' notes on T4T5-2 rows = the cell's call on the LMCs tab.")
ANCHOR = os.path.join(DATA, "prg1_anchor_targets.txt")  # root_id_orig of the target rows that define the home column
PATH_THR = 3  # synapses per connection, as for PR group 1's paths
PATH_FILL = "FFCCE8F8"  # light tint of Okabe-Ito sky blue (#56B4E9)
PATH_TXT1 = ("rows on a photoreceptor path first (column A light blue: any PR -> a cell -> this cell -> T4/T5 candidate, "
             ">= 3 synapses each), ")
PATH_TXT2 = ("rows on a photoreceptor path first (column A light blue: any PR -> this cell -> a cell -> T4/T5 "
             "candidate, >= 3 synapses each), ")
NOTE_PATH = (" Column A light blue = the cell is on a 3-connection path from a photoreceptor of ANY group on the PRs tab "
             "(proofread or not) to the T4/T5 candidates, >= 3 synapses per connection (live synapses of each update). "
             "Such cells that no block's own rule lists (they feed a PR+2 cell, a wide-field cell whose inputs are not "
             "followed, or a T4/T5 candidate they did not feed when T4T5-1 was built) are added to T4T5-2 / T4T5-1; "
             "LOW PRIORITY cells on such paths are moved into their main block. The PRs tab marks the PR groups "
             "whose photoreceptors are on these paths (column B of the group line; light blue = within 20 µm).")
TRACKED_OLD = "tracked_in lists those rows."
TRACKED_NEW = "tracked_in names the cell's other tabs (no row numbers: rows move)."
PRS_NEAR = 20.0  # um (= the 4 lamina columns used until 2026-12-29): PR groups this close (median of their path PRs,
#                  before rounding) are highlighted on the PRs tab
PRS_BAND = 1.0   # um either side of PRS_NEAR where a line keeps its current highlight (no flip-flop, 2026-11-29)
PRS_TXT = "on photoreceptor paths to the {n_t} PRg1toT4T5 T4/T5 candidates: {n} PRs, {d} µm from PR group 1"
# the far-right value home_column_sort.py's renumbering left on each right-side group line, in columns of ONE neuropil
PR_LINE_COLS = re.compile(r"^(\d+(?:\.\d+)?) columns from PR group 1 \((lamina cartridge center|medulla R7/R8 sites)\)$")
PRS_RX = re.compile(r"^on photoreceptor paths to the \d+ PRg1toT4T5")


faces = HC.faces  # the home-column geometry lives in faab.partners.home_column (shared, 2026-11-25)
thickness_dir = HC.thickness_dir

# one 'inclusion criteria: ...' row per block, between its title and its header (David 2026-12-29: "Under each
# heading (T4T5, T4T5-1, etc) but before the column headers, add a brief summary of the rules for selecting these
# cells"; "Rather than 'rules' make it 'inclusion criteria'"); written afresh at every sort, so the wording follows
# this table. The T4T5s tab gets one such line in A2, under its title ("add the same for the T4T5s tab so it is clear
# what the criteria are for the T4T5s somewhere"); its wording is scripts/sheets/t4t5_tab.py's pool rule.
T4T5S_CRITERIA = ("a right optic lobe cell with at least half of its output synapses in the lobula plate and more "
                  "inputs in the medulla and lobula than in the lobula plate (35-50% of outputs in the lobula plate, "
                  "with at least 20 outputs = low confidence), or a cell labeled T4 / T5 in SeaTable; putative T4 = "
                  "more inputs in the medulla than in the lobula, putative T5 = the reverse")
RULES = {
    "hop3": "a T4/T5 cell of the T4T5s tab (most outputs in the lobula plate; inputs in the medulla = T4, in the lobula "
            "= T5) that a PR group 1 photoreceptor reaches through two other cells (a PR+1 cell, then a PR+2 cell), "
            "nsyn >= 3 at each of the three connections; rows by distance from the PR group 1 axis, then by the "
            "strongest path connection (nsyn)",
    "in1": "any cell with nsyn >= 3 onto at least one T4T5 cell (an input of a target), or on a photoreceptor path to "
           "one (column A light blue); PR+1 and PR+2 cells are in their own blocks",
    "in2": "any cell with nsyn >= 3 onto at least one T4T5-1 cell (the wide-field T4T5-1 cells named in the heading are "
           "not followed), or on a photoreceptor path (column A light blue); not listed elsewhere on this tab{limit}",
    "hop1": "nsyn >= 3 from a PR group 1 photoreceptor and nsyn >= 3 onto a PR+2 cell",
    "hop2": "nsyn >= 3 from a PR+1 cell and nsyn >= 3 onto a T4T5 cell; Tm-sized cells inside the right optic lobe",
    "low_in1": "as T4T5-1, for very large cells (>= 1.5 mm of cable, or >= 15% of it outside the right optic lobe); proofread last",
    "low_in2": "as T4T5-2, for very large cells (>= 1.5 mm of cable, or >= 15% of it outside the right optic lobe); proofread last",
    "low_path": "as PR+1 / PR+2, for very large cells (>= 1.5 mm of cable, or >= 15% of it outside the right optic lobe)",
    "dropped": "a cell taken out of the targets because it is not a T4/T5, with those of its input cells that people "
               "worked on; kept for the record, not part of the blocks above",
}


def header_row(ws, b, width):
    """the block's header row: the first row under its title that names xyz (a 'rules: ...' row may sit between)"""
    for r in range(b["first"] + 1, min(b["first"] + 3, b["last"]) + 1):
        if "xyz" in {s(ws.cell(r, j).value) for j in range(1, width + 1)}:
            return r
    return b["first"] + 1


def lmc_calls(wb):
    """LMCs tab: {root as written (curr, orig): note part}"""
    ws = wb["LMCs"]
    title, hdr, out = "", None, {}
    for row in ws.iter_rows(values_only=True):
        v = [s(x) for x in row]
        if not v or not v[0]:
            continue
        if v[0] == "root_id_orig":
            hdr = v
            continue
        if not IDS.fullmatch(v[0]):
            title = v[0]
            continue
        if hdr is None:
            continue
        d = dict(zip(hdr, v))
        m = re.match(r"putative (L[1-5])\b", title)
        typ = m.group(1) if m else ("LMC, type unclear" if title.startswith("LMC, type unclear") else "")
        if not typ:
            continue
        conf = d.get("confidence", "").strip().lower()
        ct = re.search(r"\bL[1-5]\b", d.get("confirmed_type", ""))
        part = (f"{ct.group()} (confirmed)" if ct else f"putative {typ} (annotated)" if conf == "annotated"
                else f"putative {typ} ({conf} confidence)" if conf in ("high", "medium", "low") else f"putative {typ}")
        for k in ("root_id_curr", "root_id_orig"):
            if IDS.fullmatch(d.get(k, "")):
                out.setdefault(d[k], part)
                break
    return out


def t4t5_types(wb):
    """T4T5s tab: {root (curr, else orig) as int: putative_type}; {} without the tab"""
    if "T4T5s" not in wb.sheetnames:
        return {}
    out, hdr = {}, None
    for row in wb["T4T5s"].iter_rows(values_only=True):
        v = [s(x) for x in row]
        if v and v[0] == "root_id_orig":
            hdr = {k: i for i, k in enumerate(v) if k}
            continue
        if hdr and v and IDS.fullmatch(v[0]):
            cu = v[hdr["root_id_curr"]] if "root_id_curr" in hdr else ""
            out[int(cu if IDS.fullmatch(cu) else v[0])] = v[hdr["putative_type"]] if "putative_type" in hdr else ""
    return out


def pr_tab(wb):
    """PRs tab: ({root as written: group or ''}, {group: row of its 'group N' line}) for every row with an id"""
    grp_of, line_of, g, cols = {}, {}, "", None
    for r, row in enumerate(wb["PRs"].iter_rows(values_only=True), 1):
        v = [s(x) for x in row]
        a0 = v[0] if v else ""
        m = re.match(r"^group (\d+)$", a0)
        if m:
            g = m.group(1)
            line_of[g] = r
            continue
        if a0.startswith(">>>"):  # a section line ends the group above it (the R7 candidates subtable has no group)
            g = ""
            continue
        if "xyz" in v and ("root_id_curr" in v or "root_id_orig" in v):
            cols = {n: i for i, n in enumerate(v) if n}
            continue
        if cols is None:
            continue
        get = lambda n: v[cols[n]] if n in cols and cols[n] < len(v) else ""
        root = get("root_id_curr") if IDS.fullmatch(get("root_id_curr")) else get("root_id_orig")
        if IDS.fullmatch(root):
            grp_of.setdefault(root, g)
    return grp_of, line_of


def lmc_ok(part, ann):
    """the LMC note part, or '' when the row's own annotation names another type"""
    if not part or not ann:
        return part
    typ = re.search(r"L[1-5]|LMC", part).group()
    named = set(re.findall(r"\bL[1-5]\b", ann))
    return "" if (named and typ not in named) or (not named and "LMC" not in ann) else part


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--book", required=True)
    ap.add_argument("--tab", default="PRg1toT4T5")
    ap.add_argument("--targets-block-top", action="store_true",
                    help="move the block of the target T4/T5 cells (PR+3) to the top of the tab, above T4T5-1, and "
                         "title it T4T5 (David 2026-12-08); the rows keep hop PR+3")
    ap.add_argument("--new-fill", default="", metavar="AARRGGBB",
                    help="accepted and ignored: the new-row highlight is for new TARGET rows only (membership_check.py)")
    ap.add_argument("--t4t5-2-max-um", type=float, default=None,
                    help="the distance limit membership_check.py uses for new T4T5-2 rows: named in the block's "
                         "inclusion criteria row")
    a = ap.parse_args()
    limit_txt = (f"; new cells are added only within {a.t4t5_2_max_um:g} µm of the PR group 1 axis"
                 if a.t4t5_2_max_um is not None else "")
    stamp = utc_stamp()
    wb = openpyxl.load_workbook(a.book)
    ws = wb[a.tab]
    B = SS.Book(wb)
    width0 = ws.max_column
    blocks, last_used = HIB.blocks_of(ws, width0)
    if not any(b["kind"] == "in2" for b in blocks):
        raise SystemExit(f"{a.tab}: no T4T5-2 block; nothing written")
    hdr_of = {}
    for b in blocks:
        if b["kind"] in ("preamble", "notes"):
            continue
        h = header_row(ws, b, width0)
        names = [s(ws.cell(h, j).value) for j in range(1, width0 + 1)]
        hdr_of[id(b)] = (h, {n: j for j, n in enumerate(names, 1) if n}, names)
    data0 = lambda b: hdr_of[id(b)][0] + 1  # noqa: E731  (a block's first data row)

    def root_at(b, r):
        cols = hdr_of[id(b)][1]
        cu = s(ws.cell(r, cols["root_id_curr"]).value) if "root_id_curr" in cols else ""
        return cu if IDS.fullmatch(cu) else (s(ws.cell(r, cols["root_id_orig"]).value) if "root_id_orig" in cols else "")

    sort_blocks = [b for b in blocks if b["kind"] in KIND_HOP]
    path_ids = {k: set() for k in ("hop1", "hop2", "hop3")}
    tab_all, cell_rows, lp_rows = set(), [], []
    # the home-column lines stay on the first targets (data/prg1_anchor_targets.txt: their rows' root_id_orig) since
    # the T4T5 block takes every T4T5s cell with a PR group 1 path (2026-12-29): those spread over ~15 columns, and
    # the line through all of them would move every 'distance from PR group 1 column' in the workbook
    anchor_orig = set(IDS.findall(open(ANCHOR).read())) if os.path.exists(ANCHOR) else set()
    anchor_ids = set()
    for b in blocks:
        if id(b) not in hdr_of:
            continue
        cols = hdr_of[id(b)][1]
        for r in range(data0(b), b["last"] + 1):
            root, hop = root_at(b, r), s(ws.cell(r, 1).value)
            if not IDS.fullmatch(root):
                continue
            tab_all.add(root)
            if b["kind"] == "hop3" and "root_id_orig" in cols and s(ws.cell(r, cols["root_id_orig"]).value) in anchor_orig:
                anchor_ids.add(root)
            if b["kind"] in path_ids:
                path_ids[b["kind"]].add(root)
            if b["kind"] in KIND_HOP and hop == KIND_HOP[b["kind"]]:
                fed = IDS.findall(s(ws.cell(r, cols["T4T5-1_root_id"]).value)) if "T4T5-1_root_id" in cols else []
                cell_rows.append(dict(b=b, row=r, cols=cols, root=root, fed=fed))
            if b["kind"] == "low_path" and hop in ("PR+1", "PR+2"):
                lp_rows.append(dict(b=b, row=r, cols=cols, root=root, hop=hop))
    lmc = lmc_calls(wb)
    prs = pd.read_csv(os.path.join(DATA, "pr_groups.tsv"), sep="\t", dtype=str)
    g1 = sorted(set(prs[prs.group == "1"].root_id_curr))
    pr_grp, pr_line = pr_tab(wb)
    print(f"{a.tab}: {len(cell_rows)} T4T5 rows in {len(sort_blocks)} blocks; path cells "
          f"{ {k: len(v) for k, v in path_ids.items()} }; PR group 1 {len(g1)}; PRs tab {len(pr_grp)} ids in "
          f"{len(pr_line)} groups; LMCs tab calls {len(lmc)}", flush=True)

    # ---- live roots of every id involved (is_latest in batches, then throttled get_latest_roots)
    c = cave_client()
    every = sorted({f for x in cell_rows for f in x["fed"]} | tab_all | set(g1) | set(lmc) | set(pr_grp))
    ok = np.concatenate([np.asarray(c.chunkedgraph.is_latest_roots([int(x) for x in every[i:i + 5000]])).astype(bool)
                         for i in range(0, len(every), 5000)])
    last = time.time()
    cur, bad = {}, []
    for x, good in zip(every, ok):
        if good:
            cur[x] = [int(x)]
        else:
            last = throttle(last)
            try:
                cur[x] = [int(y) for y in np.atleast_1d(c.chunkedgraph.get_latest_roots(int(x)))]
            except ValueError:  # no creation time: not a root id of this datastack (a typo in the sheet?)
                cur[x] = []
                bad.append(x)
    print(f"{len(every)} ids, {int((~ok).sum())} stale -> current pieces", flush=True)
    if bad:
        print(f"  not a root id (no creation time; typo?), left out of the sort: {', '.join(bad)}", flush=True)
    now = lambda ids: sorted({y for x in ids for y in cur.get(str(x), [])})
    lmc_now = {}
    for k, part in lmc.items():
        for y in cur.get(k, []):
            lmc_now.setdefault(y, part)

    # ---- synapses (post-synaptic positions, um)
    snap = synsnap.Snapshot(log=lambda *_: None)

    def syn(pre, post, side="post"):
        t0 = time.time()
        df = snap.synapses(pre=now(pre) if pre else None, post=now(post) if post else None, when="now",
                           positions=True, client=c)
        df = df[df.pre_root != df.post_root]
        P = df[[f"{side}_x", f"{side}_y", f"{side}_z"]].to_numpy(float) * VOX
        df = df.assign(x=P[:, 0], y=P[:, 1], z=P[:, 2])
        df["np"] = ol_meshes.assign(P, LABELS) if len(df) else []
        print(f"  {len(df)} synapses ({time.time() - t0:.0f} s)", flush=True)
        return df

    print("synapse snapshot (caught up to now):", flush=True)
    t1 = sorted({x["root"] for x in cell_rows if KIND_HOP[x["b"]["kind"]] == "T4T5-1"})
    t2 = sorted({x["root"] for x in cell_rows if KIND_HOP[x["b"]["kind"]] == "T4T5-2"})
    fed_all = sorted({f for x in cell_rows for f in x["fed"]})
    ch_la = syn(g1, path_ids["hop1"])
    ch_me = syn(path_ids["hop1"], path_ids["hop2"])
    tin = syn(None, path_ids["hop3"])
    tout = syn(path_ids["hop3"], None, side="pre")
    p1 = syn(t1, path_ids["hop3"])
    p2 = syn(t2, fed_all)

    # ---- photoreceptor paths PR -> X -> Y -> target (>= PATH_THR each), from every PR on the PRs tab
    PR = set(now(pr_grp))
    T_now = set(now(path_ids["hop3"]))
    # photoreceptors end in the lamina or the medulla. A PRs-tab cell's output synapses in the lobula / lobula plate
    # come from a merge with another cell and are NOT counted as photoreceptor output (2026-12-29: a group 68
    # candidate, 648518347622087937, had 421 of its 1,077 outputs in the lobula and made 29 false path links; one
    # put a T5-like cell on a 'photoreceptor path')
    pr_out = syn(sorted(pr_grp), None)
    far = pr_out["np"].isin(["LO_R", "LOP_R"])
    if far.any():
        nf = pr_out[far].groupby("pre_root").size().sort_values(ascending=False)
        print(f"PRs-tab cells with output synapses in the lobula / lobula plate (merged with another cell? not counted "
              f"for photoreceptor paths): {', '.join(f'{int(k)} ({int(n)} synapses there)' for k, n in nf.items())}", flush=True)
    e_pr = (pr_out[~far].groupby(["pre_root", "post_root"]).size().rename("n").reset_index()
            .rename(columns={"pre_root": "pre", "post_root": "post"}))
    e_pr = e_pr[(e_pr.n >= PATH_THR) & ~e_pr.post.isin(list(PR))]
    pr_fed = set(e_pr.post)
    te_all = tin.groupby(["pre_root", "post_root"]).size().rename("n").reset_index()
    te = te_all[te_all.n >= PATH_THR]
    Y = set(te.pre_root) - T_now
    e_xy = snap.edges(pre=sorted(pr_fed), post=sorted(Y), when="now", client=c, min_syn=PATH_THR)
    e_xy = e_xy[e_xy.pre != e_xy.post]
    role1, role2 = set(e_xy.pre), set(e_xy.post)
    tab_now = set(now(tab_all))
    new_t2 = sorted(role1 - tab_now - PR - T_now)
    new_t1 = sorted(role2 - tab_now - PR - T_now - set(new_t2))
    for k in set(new_t2) | set(new_t1) | role1 | role2:
        cur.setdefault(str(k), [int(k)])
    print(f"photoreceptor paths: {len(PR)} PRs -> {len(role1)} cells -> {len(role2)} cells -> targets; not on any row of "
          f"the tab: {len(new_t2)} (-> T4T5-2) and {len(new_t1)} (-> T4T5-1)", flush=True)
    pn2 = syn([str(k) for k in new_t2], [str(k) for k in role2]) if new_t2 else None
    pn1 = syn([str(k) for k in new_t1], path_ids["hop3"]) if new_t1 else None
    on_prs = set(e_pr[e_pr.post.isin(list(role1))].pre)
    pr_written = [k for k in pr_grp if set(cur.get(k, [])) & on_prs]
    ppr = syn(pr_written, [str(k) for k in role1]) if pr_written else None

    # ---- the home-column lines (faab.partners.home_column; saved for home_column_sort.py and the axis link)
    anc = set(now(anchor_ids))
    if anc:
        print(f"home-column lines from the {len(anchor_ids)} anchor targets of {len(path_ids['hop3'])} (data/prg1_anchor_targets.txt)", flush=True)
    lines, col_um = HC.build(ch_la, ch_me, tin[tin.post_root.isin(list(anc))] if anc else tin,
                             tout[tout.pre_root.isin(list(anc))] if anc else tout)
    # directions of the LA / LO / LOP lines from their own layers (2026-11-25: the mesh rule ran along the LO layer)
    def layer_pts(df, side, L):
        P = df[[f"{side}_x", f"{side}_y", f"{side}_z"]].to_numpy(float) * VOX
        P = P[np.linalg.norm(P - lines[L][0], axis=1) <= 80]
        return P[ol_meshes.assign(P, [L]) == L] if len(P) else P
    layer = {}
    if "LA_R" in lines and PR:
        layer["LA_R"] = layer_pts(snap.synapses(pre=sorted(PR), when="now", positions=True, client=c), "pre", "LA_R")
    tt = t4t5_types(wb)
    t5 = sorted(k for k, v in tt.items() if v == "T5")
    if "LO_R" in lines and t5:
        layer["LO_R"] = layer_pts(snap.synapses(post=t5, when="now", positions=True, client=c), "post", "LO_R")
    if "LOP_R" in lines and tt:
        layer["LOP_R"] = layer_pts(snap.synapses(pre=sorted(tt), when="now", positions=True, client=c), "pre", "LOP_R")
    lines, line_rep = HC.refine(lines, col_um, layer)
    for L, r in line_rep.items():
        print(f"  {L} direction: {r}", flush=True)
    print("home-column lines: " + "; ".join(f"{L} through {np.round(o, 1).tolist()} (column {col_um[L]:.1f} um)"
                                            for L, (o, _) in lines.items()), flush=True)
    lines_json = HC.save(HC.path_for(stamp), lines, col_um, book=os.path.abspath(a.book), built_by="t4t5_sort.py",
                         pr_group1=[str(x) for x in now(g1)], targets=[str(x) for x in now(path_ids["hop3"])],
                         pr_group1_cells=len(g1), targets_cells=len(path_ids["hop3"]),
                         n_synapses={"PRg1_to_PR+1": len(ch_la), "PR+1_to_PR+2": len(ch_me),
                                     "target_inputs": len(tin), "target_outputs": len(tout)}, directions=line_rep)
    print(f"home-column lines saved: {lines_json}", flush=True)

    def dist_cols(df):  # (the name is from the columns era: distances are in um since 2026-12-29)
        return HC.dist_um(df, lines)

    p1 = p1.assign(d=dist_cols(p1))
    p2 = p2.assign(d=dist_cols(p2))
    med_d = lambda v: float(np.median(v.dropna())) if len(v.dropna()) else np.nan
    # a row's distance group = its distance as listed (the nearest 25 um); no synapses in the right optic lobe: last
    grp_i = lambda d: HC.round_um(d) if d == d else NO_DIST
    grp_name = lambda i: f"{i} um" if i != NO_DIST else "none in the optic lobe"
    first_int = lambda t: int(re.findall(r"\d+", t)[0]) if re.findall(r"\d+", t) else 0

    # ---- the targets' own distances (as on the T4T5s tab: the median over a cell's input and output synapses in the
    # four neuropils) and their strongest path connection: the T4T5 block's order
    ts = pd.concat([tin.assign(cell=tin.post_root), tout.assign(cell=tout.pre_root)])
    ts = ts[ts.np.isin(LABELS)]
    t_med = ts.assign(d=dist_cols(ts)).groupby("cell").d.median().to_dict()
    hop3_rows = []
    for b in blocks:
        if b["kind"] != "hop3":
            continue
        cols3 = hdr_of[id(b)][1]
        for r in range(data0(b), b["last"] + 1):
            root = root_at(b, r)
            if not IDS.fullmatch(root) or s(ws.cell(r, 1).value) != "PR+3":
                continue
            v = [t_med[p] for p in cur.get(root, []) if p in t_med]
            ns = [int(q) for q in re.findall(r"\d+", s(ws.cell(r, cols3["nsyn"]).value))] if "nsyn" in cols3 else []
            hop3_rows.append(dict(b=b, row=r, cols=cols3, root=root, dist=float(np.median(v)) if v else np.nan,
                                  n_max=max(ns) if ns else 0, n_sum=sum(ns)))
    for i, x in enumerate(hop3_rows):
        x["key"] = (grp_i(x["dist"]), -x["n_max"], -x["n_sum"], i)

    # ---- per existing row: distance, group, path, LMC note
    tab_rows = []
    for x in cell_rows:
        mine = cur.get(x["root"], [])
        k1 = KIND_HOP[x["b"]["kind"]] == "T4T5-1"
        g = p1[p1.pre_root.isin(mine)] if k1 else p2[p2.pre_root.isin(mine) & p2.post_root.isin(now(x["fed"]))]
        x["dist"] = med_d(g.d)
        x["grp"] = grp_i(x["dist"])
        x["nsyn_out"] = first_int(s(ws.cell(x["row"], x["cols"]["nsyn_out"]).value)) if "nsyn_out" in x["cols"] else 0
        x["on_path"] = bool(set(mine) & (role2 if k1 else role1))
        parts = {lmc_now[y] for y in mine if y in lmc_now} if not k1 else set()
        x["lmc"] = sorted(parts)[0] if parts else ""
        tab_rows.append(dict(block=KIND_HOP[x["b"]["kind"]] + (" LOW PRIORITY" if x["b"]["kind"].startswith("low") else ""),
                             root_id=x["root"], added="", n_path=len(g), n_path_optic_lobe=int(g.d.notna().sum()),
                             distance_um=round(x["dist"], 1) if not np.isnan(x["dist"]) else "",
                             group=grp_name(x["grp"]), on_photoreceptor_path=x["on_path"], lmc_note=x["lmc"]))

    # ---- added rows: X / Y cells on no row of the tab
    new_rows = {"in1": [], "in2": []}
    new_cells = [str(k) for k in new_t2 + new_t1]
    if new_cells:
        print(f"tracking / points / cable for {len(new_cells)} added cells", flush=True)
        rows_all = TIB.live_rows(wb, c)
        rec = TIB.tracking(new_cells, rows_all, a.tab)
        sk, geo, _ = TIB.geometry(new_cells, 1500.0, 0.15, time.time())
        xyz = TIB.find_xyz(new_cells, rec, sk, c)
        tg_of = {int(k): g.sort_values("n", ascending=False) for k, g in te.groupby("pre_root")}
        tot_of = te_all.groupby("pre_root").n.sum().to_dict()
        for i, k in enumerate(new_t2 + new_t1):
            ks, R = str(k), rec[str(k)]
            bv = R["best"]["values"] if R["best"] else {}
            gm = geo.get(ks, {})
            d = {"root_id_orig": ks, "root_id_curr": ks, "xyz": xyz.get(ks, ""), "annotation": R["annotation"],
                 "status": R["status"], "pr_date": bv.get("pr_date"), "proofreader": R["proofreader"],
                 "chk_date": bv.get("chk_date"), "checker": R["checker"], "notes": "", "SeaTable": R["seatable"],
                 "link": R["link"], "tracked_in": R["tracked_in"],
                 "cable_um": "" if np.isnan(gm.get("cable", np.nan)) else int(round(gm["cable"])),
                 "neuropils": gm.get("summ", ""), "_src": R["best"] or (R["rows"][0] if R["rows"] else None)}
            if k in new_t2:
                f = e_xy[e_xy.pre == k].sort_values("n", ascending=False)
                tg = sorted({int(t) for q in f.post for t in tg_of.get(int(q), pd.DataFrame(columns=["post_root"])).post_root})
                g = pn2[(pn2.pre_root == k) & pn2.post_root.isin(list(f.post))]
                part = lmc_ok(lmc_now.get(k, ""), d["annotation"])
                d.update({"hop": "T4T5-2", "T4T5-1_root_id": ", ".join(str(q) for q in f.post),
                          "nsyn": ", ".join(str(n) for n in f.n), "nsyn_out": int(f.n.sum()),
                          "T4T5_root_id": ", ".join(map(str, tg)), "T4T5_reached": len(tg), "notes": part})
                kind = "in2"
            else:
                f = tg_of.get(k, pd.DataFrame(columns=["post_root", "n"]))
                g = pn1[pn1.pre_root == k]
                part = ""
                d.update({"hop": "T4T5-1", "T4T5_root_id": ", ".join(str(q) for q in f.post_root),
                          "nsyn": ", ".join(str(n) for n in f.n), "nsyn_out": int(tot_of.get(k, 0)),
                          "T4T5_reached": len(f)})
                kind = "in1"
            g = g.assign(d=dist_cols(g))
            dist = med_d(g.d)
            d.update(_dist=dist, _key=(0, grp_i(dist), -int(d.get("nsyn_out") or 0), 20000 + i), _kind=kind)
            new_rows[kind].append(d)
            tab_rows.append(dict(block=KIND_HOP[kind], root_id=ks, added="added", n_path=len(g),
                                 n_path_optic_lobe=int(g.d.notna().sum()),
                                 distance_um=round(dist, 1) if not np.isnan(dist) else "", group=grp_name(grp_i(dist)),
                                 on_photoreceptor_path=True, lmc_note=part))

    # ---- moves out of LOW PRIORITY (rows on a path), duplicates of a main-block row dropped when they add nothing
    blk = {b["kind"]: b for b in blocks if b["kind"] in ("in1", "in2", "hop1", "hop2")}
    cells_in = {k: {y for r in range(data0(b), b["last"] + 1) for y in cur.get(root_at(b, r), [])} for k, b in blk.items()}
    target_of, drop = {}, set()
    for x in cell_rows:
        if x["b"]["kind"] in MAIN_OF and x["on_path"]:
            target_of[x["row"]] = MAIN_OF[x["b"]["kind"]]
    for y in lp_rows:
        live = set(cur.get(y["root"], []))
        if (y["hop"] == "PR+1" and live & role1) or (y["hop"] == "PR+2" and live & role2):
            target_of[y["row"]] = "hop1" if y["hop"] == "PR+1" else "hop2"
    for r, k in list(target_of.items()):
        if k not in blk:
            del target_of[r]
            continue
        b = blk[k]
        src = next((z for z in cell_rows + lp_rows if z["row"] == r), None)
        live = set(cur.get(src["root"], []))
        if not live & cells_in[k]:
            continue
        twin = next(q for q in range(data0(b), b["last"] + 1) if set(cur.get(root_at(b, q), [])) & live)
        tcols, scols = hdr_of[id(b)][1], src["cols"]
        mine_n = {p.strip().lower() for p in re.split(r";\s*", s(ws.cell(r, scols["notes"]).value)) if p.strip()} if "notes" in scols else set()
        twin_n = {p.strip().lower() for p in re.split(r";\s*", s(ws.cell(twin, tcols["notes"]).value)) if p.strip()} if "notes" in tcols else set()
        if mine_n <= twin_n:
            drop.add(r)
            del target_of[r]
            cab = lambda q, cc: float(s(ws.cell(q, cc["cable_um"]).value) or 0) if "cable_um" in cc else 0.0
            if cab(r, scols) > cab(twin, tcols):
                for n in ("cable_um", "neuropils"):
                    if n in tcols and n in scols:
                        B.put(a.tab, twin, tcols[n], ws.cell(r, scols[n]).value, "twin from LOW PRIORITY: its cable")
            print(f"  LOW PRIORITY row of {src['root']} dropped: its cell is on a {KIND_HOP.get(k, k)} row already", flush=True)

    # ---- column A light blue on rows on a path (an earlier such fill goes when a row is not any more)
    for x in cell_rows:
        cell = ws.cell(x["row"], 1)
        has = cell.fill is not None and cell.fill.fill_type == "solid" and cell.fill.fgColor.rgb == PATH_FILL
        if x["on_path"] and not has:
            cell.fill = PatternFill("solid", fgColor=PATH_FILL)
            B.log.append(dict(tab=a.tab, row=x["row"], column="hop", old="", new="light blue", why="on a photoreceptor path"))
        elif has and not x["on_path"]:
            cell.fill = PatternFill(fill_type=None)
            B.log.append(dict(tab=a.tab, row=x["row"], column="hop", old="light blue", new="", why="not on a photoreceptor path"))

    # ---- notes: the LMC part (replaces an earlier one)
    conflicts, n_note = [], 0
    for x in cell_rows:
        cols, r = x["cols"], x["row"]
        if "notes" not in cols:
            continue
        old = s(ws.cell(r, cols["notes"]).value)
        keep = [p.strip() for p in re.split(r";\s*", old) if p.strip() and not LMC_PART.match(p.strip())]
        ann = s(ws.cell(r, cols["annotation"]).value) if "annotation" in cols else ""
        part = lmc_ok(x["lmc"], ann)
        if x["lmc"] and not part:
            conflicts.append((x["root"], x["lmc"], ann))
        if part:
            keep.append(part)
            n_note += 1
        new = "; ".join(keep)
        if new != old:
            B.put(a.tab, r, cols["notes"], new, "putative LMC note (LMCs tab call)")
    n_note += sum(1 for d in new_rows["in2"] if d["notes"])

    # ---- distance column, far right (re-used when present)
    dist_blocks = sort_blocks + [b for b in blocks if b["kind"] == "hop3"]  # the T4T5 block has the column too
    dc = None
    for b in dist_blocks:
        h = hdr_of[id(b)][0]
        for j in range(1, ws.max_column + 1):
            if HC.is_dist_header(s(ws.cell(h, j).value)):
                dc = j
    if dc is None:
        used = max(j for r in range(1, ws.max_row + 1) for j in range(1, ws.max_column + 1) if s(ws.cell(r, j).value))
        dc = used + 2
    width = max(ws.max_column, dc)
    for b in dist_blocks:
        h, cols, _ = hdr_of[id(b)]
        ref = cols.get("neuropils") or max(cols.values())
        if s(ws.cell(h, dc).value) != DIST:  # a new column, or the 'columns apart' header of before 2026-12-29
            ws.cell(h, dc).value = DIST
            ws.cell(h, dc)._style = copy.copy(ws.cell(h, ref)._style)
    ws.column_dimensions[openpyxl.utils.get_column_letter(dc)].width = 18
    for x in cell_rows + hop3_rows:  # the distance as listed: um, to the nearest 25
        v = HC.round_um(x["dist"])
        cell = ws.cell(x["row"], dc)
        if s(cell.value) != s(v):
            cell.value = v
            cell._style = copy.copy(ws.cell(x["row"], x["cols"].get("cable_um") or 1)._style)
    B.touched.add(a.tab)

    # ---- the new layout: every block in its place; T4T5 blocks ordered; moved rows in their main block; added rows
    def below(x):  # rows the membership step moved down ('now below block criteria' note) stay at the bottom
        return "notes" in x["cols"] and "now below block criteria" in s(ws.cell(x["row"], x["cols"]["notes"]).value)
    tier = lambda x, lmc_first: 9 if below(x) else (0 if x["on_path"] else (1 if (lmc_first and x["lmc"]) else 2))  # noqa: E731
    key_of = {}
    for b in sort_blocks:
        xs = [x for x in cell_rows if x["b"] is b]
        for i, x in enumerate(xs):
            dest = target_of.get(x["row"], b["kind"])
            # tier (path, putative LMC, rest), the listed distance, then the most synapses first (David 2026-12-29:
            # "Still rank larger synapse numbers higher in the sheet")
            key_of[x["row"]] = (tier(x, KIND_HOP[dest] == "T4T5-2"), x["grp"], -x["nsyn_out"],
                                i if dest == b["kind"] else 10000 + i)
    key3 = {x["row"]: x["key"] for x in hop3_rows}
    plan, kept_blocks = [], []
    # PRg1toT4T5 keeps ONE empty row above its title (David 2026-12-19: the title in A1 was typed over / emptied, "put
    # an empty row on top of it so people stop making this mistake"); rows above the first block are not in any block,
    # so without this they were dropped (12-19: the emptied A1 and the blank row 2 vanished)
    if a.tab == "PRg1toT4T5":
        plan.append(("blank",))
    plan_blocks = list(blocks)
    if a.targets_block_top:  # the targets' block right after the title lines; every other block keeps its order
        tb = [b for b in plan_blocks if b["kind"] == "hop3"]
        if len(tb) != 1:
            raise SystemExit(f"{a.tab}: {len(tb)} target (PR+3) blocks; nothing written")
        rest = [b for b in plan_blocks if b is not tb[0]]
        k = max((i for i, b in enumerate(rest) if b["kind"] == "preamble"), default=-1) + 1
        if plan_blocks.index(tb[0]) != k:
            plan_blocks = rest[:k] + tb + rest[k:]
            B.log.append(dict(tab=a.tab, row=tb[0]["first"], column="block", old="after PR+2", new="top of the tab",
                              why="T4T5 block (the targets) first"))
            print(f"target block (rows {tb[0]['first']}-{tb[0]['last']}) moved to the top of the tab", flush=True)
    for b in plan_blocks:
        kind = b["kind"]
        if kind in ("preamble", "notes") or id(b) not in hdr_of:
            body = [("old", r) for r in range(b["first"], b["last"] + 1)]
        else:
            own = [r for r in range(data0(b), b["last"] + 1) if r not in target_of and r not in drop]
            incoming = sorted(r for r, k in target_of.items() if k == kind)
            if kind in ("in1", "in2", "low_in1", "low_in2"):
                data = [r for r in own if s(ws.cell(r, 1).value) == KIND_HOP[kind]]
                other = [r for r in own if r not in data]
                ent = [(key_of[r], ("old", r)) for r in data + incoming] + [(d["_key"], ("new", d)) for d in new_rows.get(kind, [])]
                ent.sort(key=lambda e: e[0])
                rows_ = [e[1] for e in ent] + [("old", r) for r in other]
            elif kind == "hop3":  # the targets: by listed distance, then the strongest path connection
                t_rows = sorted((r for r in own if r in key3), key=lambda r: key3[r])
                rows_ = [("old", r) for r in t_rows] + [("old", r) for r in own + incoming if r not in key3]
            else:
                rows_ = [("old", r) for r in own + incoming]
            if kind in ("low_in1", "low_in2", "low_path") and not any(
                    it[0] == "old" and s(ws.cell(it[1], 1).value) in ("T4T5-1", "T4T5-2", "PR+1", "PR+2") for it in rows_):
                print(f"  block '{s(ws.cell(b['first'], 1).value)[:60]}' is empty now: removed", flush=True)
                continue
            body = [("old", b["first"])]
            if kind in RULES:  # the block's inclusion criteria row, written afresh (an earlier one is not copied)
                body.append(("rules", f"{RULES_PREFIX} " + RULES[kind].format(limit=limit_txt), b["first"]))
            body += [("old", hdr_of[id(b)][0])] + rows_
        if plan and plan[-1][0] != "blank":
            plan.append(("blank",))
        kept_blocks.append(b)
        plan.extend(body)
    writers = {}
    for kind in ("in1", "in2"):
        if new_rows[kind]:
            b = blk[kind]
            h, cols, names = hdr_of[id(b)]
            names = names[:max(i for i, n in enumerate(names) if n) + 1]
            plain = next((r for r in range(h + 1, b["last"] + 1)
                          if not any(TIB.solid(ws.cell(r, j)) for j in range(2, len(names) + 1))), h + 1)
            writers[kind] = (TIB.Writer(wb, ws, b["first"], h, names, plain, cols), names)
    snap_rows = {r: [(ws.cell(r, j).value, copy.copy(ws.cell(r, j)._style),
                      copy.copy(ws.cell(r, j).hyperlink) if ws.cell(r, j).hyperlink else None) for j in range(1, width + 1)]
                 for r in range(1, last_used + 1)}
    heights = {r: ws.row_dimensions[r].height for r in range(1, last_used + 1) if ws.row_dimensions[r].height}
    blank_r = next(r for r in range(1, last_used + 1) if not any(s(v) for v, _, _ in snap_rows[r]))
    blank = [st for _, st, _ in snap_rows[blank_r]]
    for r in range(1, max(last_used, len(plan)) + 1):
        for j in range(1, width + 1):
            cell = ws.cell(r, j)
            cell.hyperlink = None
            cell.value = None
            cell._style = copy.copy(blank[j - 1])
    for r in list(ws.row_dimensions):
        ws.row_dimensions[r].height = None
    new_of, r, n_moved, n_rules = {}, 0, 0, 0
    for item in plan:
        r += 1
        if item[0] == "old":
            o = item[1]
            new_of[o] = r
            n_moved += o != r
            for j, (v, st, hl) in enumerate(snap_rows[o], 1):
                cell = ws.cell(r, j)
                cell.value = v
                cell._style = st
                if hl is not None:
                    cell.hyperlink = hl
                    cell.hyperlink.ref = cell.coordinate
            if o in heights:
                ws.row_dimensions[r].height = heights[o]
        elif item[0] == "rules":  # in the title row's style, italic instead of bold
            for j, (_, st, _) in enumerate(snap_rows[item[2]], 1):
                ws.cell(r, j)._style = copy.copy(st)
            c1 = ws.cell(r, 1)
            c1.value = item[1]
            c1.font = Font(name=c1.font.name, size=c1.font.size, bold=False, italic=True, color=c1.font.color)
            n_rules += 1
        elif item[0] == "new":
            d = item[1]
            W, names = writers[d["_kind"]]
            W.row(r, d, names=names)
            ws.cell(r, 1).fill = PatternFill("solid", fgColor=PATH_FILL)  # no new-row fill here: only new targets get one
            cell = ws.cell(r, dc)
            cell.value = HC.round_um(d["_dist"]) if not np.isnan(d["_dist"]) else None  # as listed: nearest 25 um
            B.log.append(dict(tab=a.tab, row=r, column="row", old="", new=d["root_id_curr"], why=f"added to {d['hop']}: on a photoreceptor path"))
    for o in drop:
        new_of[o] = 0
    # the path's light blue belongs to column A only: anywhere else on a data row it is a stray copy of a pattern
    # row's style (2026-12-29: 1,266 new rows carried it in the distance column) and is cleared
    n_stray = 0
    for rr_ in range(1, r + 1):
        if not IDS.fullmatch(s(ws.cell(rr_, 7).value)) and not IDS.fullmatch(s(ws.cell(rr_, 6).value)):
            continue
        for j in range(2, width + 1):
            cc = ws.cell(rr_, j)
            if cc.fill is not None and cc.fill.fill_type == "solid" and cc.fill.fgColor.rgb == PATH_FILL:
                cc.fill = PatternFill(fill_type=None)
                n_stray += 1
    if n_stray:
        print(f"light blue cleared from {n_stray} cells outside column A", flush=True)
    renumber_refs(wb, B, {a.tab: new_of}, why="rows moved (T4T5 order)")

    # ---- titles: cell counts and the order clause
    blocks2, _ = HIB.blocks_of(ws, width0)
    for b in blocks2:
        if a.targets_block_top and b["kind"] == "hop3":
            t = s(ws.cell(b["first"], 1).value)
            u = re.sub(r"^PR\+3 \(3 connections downstream of the PRs = the targets\)", T4T5_TITLE, t)
            u = u if u != t or t.startswith("T4T5 (") else re.sub(r"^PR\+3 \(", "T4T5 (the targets = PR+3; ", t)
            if u != t:
                B.put(a.tab, b["first"], 1, u, "block title: T4T5")
        if b["kind"] not in COUNTED:
            continue
        want = COUNTED[b["kind"]]
        h2 = header_row(ws, b, width0)
        rows_b = [q for q in range(h2 + 1, b["last"] + 1) if s(ws.cell(q, 1).value) in (want if isinstance(want, tuple) else (want,))]
        # rows the membership step noted 'now below block criteria' are the title's '(+ k now below the criteria ...)',
        # not part of its 'N cells' (2026-11-24: counting them too turned '99 cells (+ 4 ...)' back into '103 cells (+ 4 ...)')
        nc = next((j for j in range(1, width0 + 1) if s(ws.cell(h2, j).value) == "notes"), None)
        n_dn = sum(1 for q in rows_b if nc and "now below block criteria" in s(ws.cell(q, nc).value))
        n = len(rows_b) - n_dn
        t0 = t = s(ws.cell(b["first"], 1).value)
        m0 = re.search(r"(?<![\w+-])(\d+) cells\b", t)  # not the '2' of 'T4T5-2 cells'
        if m0 and int(m0.group(1)) != n:
            t = t[:m0.start()] + f"{n} cells" + t[m0.end():]
        if m0:
            t = re.sub(r"\s*\(\+ \d+ now below the criteria[^)]*\)", "", t)
            if n_dn:
                t = re.sub(r"(?<![\w+-])(\d+ cells\b)", rf"\1 (+ {n_dn} now below the criteria, noted, at the bottom)", t, count=1)
        if t != t0:
            B.put(a.tab, b["first"], 1, t, "block title: cell count")
        if b["kind"] in KIND_HOP:
            m = re.search(r"; order: .*$", t)  # the whole order clause is rewritten (in um since 2026-12-29)
            tail = re.search(r"; (most [^;]*)$", t)
            base = t[:m.start()] if m else (t[:tail.start()] if tail else t)
            first = (PATH_TXT2 + "then putative LMCs (notes), then ") if KIND_HOP[b["kind"]] == "T4T5-2" else (PATH_TXT1 + "then ")
            B.put(a.tab, b["first"], 1, f"{base}; {ORDER_TXT.format(lmc=first, dist=DIST)}", "block title: row order")

    # ---- notes rows: the distance / path note (replaced or appended), the tracked_in wording
    notes = [b for b in blocks2 if b["kind"] == "notes"]
    if notes:
        nb = notes[-1]
        rows_n = range(nb["first"], nb["last"] + 1)
        hit = next((q for q in rows_n if s(ws.cell(q, 1).value).startswith("note: distance from PR group 1 ")), None)
        for q in rows_n:
            t = s(ws.cell(q, 1).value)
            if TRACKED_OLD in t:
                B.put(a.tab, q, 1, t.replace(TRACKED_OLD, TRACKED_NEW), "note: tracked_in wording")
        if hit:
            B.put(a.tab, hit, 1, NOTE_DIST + NOTE_PATH, "note: distance column")
        else:
            q = nb["last"] + 1
            if any(s(ws.cell(q, j).value) for j in range(1, width + 1)):
                ws.insert_rows(q)
            ws.cell(q, 1).value = NOTE_DIST + NOTE_PATH
            ws.cell(q, 1)._style = copy.copy(ws.cell(nb["last"], 1)._style)

    # ---- PRs tab: the groups whose photoreceptors are on these paths
    wp = wb["PRs"]
    pd_of = {}
    if ppr is not None and len(ppr):
        ppr = ppr[ppr.post_root.isin(list(role1))]
        ppr = ppr.assign(d=dist_cols(ppr))
        live_grp = {y: pr_grp[k] for k in pr_written for y in cur.get(k, [])}
        per_pr = ppr.groupby("pre_root").d.median()
        for pr_, dd in per_pr.items():
            g = live_grp.get(int(pr_), "")
            if g:
                pd_of.setdefault(g, []).append(dd)
    n_t = len(path_ids["hop3"])
    near, marked = [], 0
    for g, row in pr_line.items():
        cB, cA = wp.cell(row, 2), wp.cell(row, 1)
        has = cA.fill is not None and cA.fill.fill_type == "solid" and cA.fill.fgColor.rgb == PATH_FILL
        if g in pd_of:
            v = [x for x in pd_of[g] if not np.isnan(x)]
            dmed = float(np.median(v)) if v else np.nan
            txt = PRS_TXT.format(n_t=n_t, n=len(pd_of[g]), d=HC.round_um(dmed) if v else "?")
            B.put("PRs", row, 2, txt, "PR group on photoreceptor paths")
            cB.font = Font(name=cA.font.name, size=cA.font.size, bold=True)
            marked += 1
            is_near = bool(v) and dmed <= PRS_NEAR
            if v and abs(dmed - PRS_NEAR) <= PRS_BAND:
                is_near = has  # at the cutoff the line keeps its highlight (the line jitters ~0.1 column per update)
        else:
            if PRS_RX.match(s(cB.value)):
                B.put("PRs", row, 2, "", "PR group no longer on photoreceptor paths")
            is_near = False
        if is_near and not has:
            cA.fill = PatternFill("solid", fgColor=PATH_FILL)
            B.log.append(dict(tab="PRs", row=row, column="group line", old="", new="light blue", why="PR group near"))
        elif has and not is_near:
            cA.fill = PatternFill(fill_type=None)
        if is_near:
            near.append(g)
    # the far-right 'N.N columns from PR group 1 (...)' values the renumbering left on the right-side group lines: each
    # was measured in ONE neuropil, so it converts exactly (columns x that neuropil's column spacing), listed to 25 um
    n_conv = 0
    for row in wp.iter_rows():
        for cc in row:
            m = PR_LINE_COLS.match(s(cc.value)) if cc.value is not None else None
            if m:
                L = "LA_R" if m.group(2).startswith("lamina") else "ME_R"
                txt = f"{HC.round_um(float(m.group(1)) * col_um[L])} µm from PR group 1 ({m.group(2)})"
                B.put("PRs", cc.row, cc.column, txt, "PR group line: distance in um")
                n_conv += 1
    if n_conv:
        print(f"PRs tab: {n_conv} group-line distances converted from columns to um", flush=True)
    B.touched.add("PRs")

    # ---- T4T5s tab: its inclusion criteria in A2, the free row under the tab title (no row moves)
    if "T4T5s" in wb.sheetnames:
        wt = wb["T4T5s"]
        a1, a2 = s(wt.cell(1, 1).value), s(wt.cell(2, 1).value)
        txt = f"{RULES_PREFIX} {T4T5S_CRITERIA}"
        free = (not a2 or a2.startswith(RULES_PREFIX)) and not any(s(wt.cell(2, j).value) for j in range(2, wt.max_column + 1))
        if a1.startswith(">>>") and free:
            if a2 != txt:
                c2 = wt.cell(2, 1)
                c2.value = txt
                c2._style = copy.copy(wt.cell(1, 1)._style)
                c2.font = Font(name=c2.font.name, size=c2.font.size, bold=False, italic=True, color=c2.font.color)
                B.log.append(dict(tab="T4T5s", row=2, column="A", old=a2, new=txt, why="inclusion criteria under the tab title"))
                B.touched.add("T4T5s")
                print("T4T5s: inclusion criteria written in A2", flush=True)
        else:
            print("T4T5s: row 2 is not free under a '>>>' title; inclusion criteria NOT written", flush=True)

    # ---- outputs
    full = os.path.join(TMP, f"{stamp}_t4t5_sort_full.xlsx")
    wb.save(full)
    t = pd.DataFrame(tab_rows)
    out = fig(f"{stamp}_t4t5_sort.tsv")  # figures/t4t5/
    t.to_csv(out, sep="\t", index=False)
    pd.DataFrame(B.log).to_csv(fig(f"{stamp}_t4t5_sort_changes.tsv"), sep="\t", index=False)
    print(f"\ncells per block and distance group (before moves):\n{pd.crosstab(t.block, t.group).to_string()}")
    print(f"on a photoreceptor path (first, column A light blue): {t[t.on_photoreceptor_path].block.value_counts().to_dict()}; "
          f"of them putative LMCs {int((t.on_photoreceptor_path & (t.lmc_note != '')).sum())}")
    print(f"added: T4T5-2 {len(new_rows['in2'])} {[d['root_id_curr'] for d in new_rows['in2']]}; "
          f"T4T5-1 {len(new_rows['in1'])} {[d['root_id_curr'] for d in new_rows['in1']]}")
    print(f"moved out of LOW PRIORITY: {len(target_of)}; LOW PRIORITY twins dropped: {len(drop)}")
    print(f"putative-LMC notes on T4T5-2 rows: {n_note}")
    if conflicts:
        print(f"LMC call NOT noted - the row's annotation names another type ({len(conflicts)}; root, LMCs tab call, annotation):")
        for z in conflicts:
            print("  " + "\t".join(z))
    print(f"PRs tab: {marked} groups with photoreceptors on these paths marked; {len(near)} within {PRS_NEAR:g} um "
          f"(light blue): {sorted(near, key=int)}")
    print(f"rows moved {n_moved}; rules rows written {n_rules}; distance column {openpyxl.utils.get_column_letter(dc)}; per-cell table {out}")
    print(f"full workbook {full}")


if __name__ == "__main__":
    main()
