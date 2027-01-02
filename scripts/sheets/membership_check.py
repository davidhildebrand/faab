"""Block membership by connectivity (David 2026-11-21: "If a large branch is merged in or split off during
proofreading, that could change the partners"; rules in memory faab-block-membership-refresh). Dry run by default
(a report only); with --apply, the changes are written into a copy of the workbook (a step of every update_book run,
before the T4/T5 sort, so the new rows go through the SeaTable match and sync like any other).

Every row's cell is the root at its xyz when the check runs (as in the sheet update; cells edited since the update have
new roots). Each row's connection is recounted from the local synapse snapshot, caught up once to a fixed time, and the
block's own rule is applied again, AS WRITTEN, for rows that stay and for cells that join (David 2026-11-21):
  PRg1hop1 / PRg2hop1  block = one photoreceptor (upstream_PR): its top 20 partners (ties at the cut: cells the block
                       lists already first, then tracked cells, then the lower root id)
  PRg1hop2             block = one hop-1 cell (hop1_root_id): its top 20 partners with nsyn >= 2; the hop-1 cells
                       themselves by rule B on today's PR group 1 counts (per PR the cells with nsyn >= 3, at most 5;
                       fewer than 3 such -> its top 3 down to nsyn 2; own PRs, glia and stopped orphans skipped)
  PRg1toT4T5           PR+1: >= 3 from a PR group 1 photoreceptor and on to a target through a PR+2 cell; PR+2: >= 3
                       from a PR+1 cell and >= 3 onto a target; T4T5-1: >= 3 onto a target; T4T5-2 (and its LOW
                       PRIORITY rows): >= 3 onto a seed = a T4T5-1 cell other than the wide-field ones its title names
                       (and any T4T5-1 row with >= 3 x the median cable); a T4T5-1 / T4T5-2 row on a photoreceptor
                       path (column A light blue, the T4/T5 sort's rule) passes too; PR+3 targets only checked for a path;
                       notT4T5-1 recounted only
What happens (David 2026-11-21):
  - every row: nsyn recounted (hop tabs: nsyn, syn_pct, PR_conv / h1_conv; T4T5-1 / T4T5-2: the partner lists, nsyn,
    nsyn_out, T4T5_reached as the builders define them; PR+1 / PR+2 / notT4T5-1: nsyn per listed id); block titles'
    counts and 'updated' times follow;
  - a row whose cell no longer passes: WORKED ON (a status other than blank / NEW / NEW-DUP, or a proofreader) -> moved
    down in its block, below every row that passes, with the note '<date>: now below block criteria (nsyn=<n>)' (added
    once; its nsyn kept current, 0 rather than blank when no contact is left - David 2026-11-29; cleared when the cell
    passes again); UNTRACKED -> removed;
  - a cell that now passes and has no row: added as NEW in its block by nsyn (tracking carried from the other tabs,
    a point on the cell - never a synapse - from its L2 skeleton, cable / neuropils); new T4T5-2 cells that are very
    large (>= 1.5 mm of cable or >= 15% outside the right optic lobe) go to the LOW PRIORITY block, new PR+2 cells that
    large are not added (reported);
  - PRg1hop2 blocks: a hop-1 cell that now qualifies gets a new block (before the tab's notes); a block whose hop-1
    cell no longer qualifies stays, its rows handled as rows below the criteria, its title noted.
--census-targets (David 2026-12-29: "rebuild the PR+3 targets from the census"; "Going forward, let's use full sets".
The first targets were the ones found among an early list of 411 candidates, nearly all second-layer cells and far
from the PR group 1 column): every cell of the T4T5s tab
with a PR group 1 path joins the T4T5 (PR+3) block: PR group 1 photoreceptor -> a cell (>= 3; not a photoreceptor,
not glia, not a T4T5s cell) -> a cell (>= 3; the same exclusions, and not one that feeds >= 40 T4T5s cells) -> the T4T5s
cell (>= 3). The block's existing rows stay as they are; new rows follow them, closest to the PR group 1 column first
(the T4T5s tab's distance). The other blocks' rules then count the new targets too (PR+1 / PR+2 on their paths, T4T5-1
their inputs) unless --hold-target-inputs. The T4T5 block is ordered by distance, existing rows too, and gets the
distance column. Reached cells that sit on a T4T5-1 / T4T5-2 / PR+1 / PR+2 row move to the T4T5 block with their row.
--new-fill RGB fills column A and the status cell of the rows this run adds to PRg1toT4T5 (one-off highlight).
--t4t5-2-max-um N: cells farther than N um from the PR group 1 axis are not ADDED to T4T5-2 (rows the
block has stay). T4T5-2 follows new T4T5-1 rows one run later (its seeds are the block's rows): update_book runs
this step twice with --census-targets.
Not covered yet: T4T5s (lobula-plate rule) and LMCs (photoreceptor input rule).
Writes figures/<topic>/<stamp>_membership_<dryrun|changes>.tsv (one line per row decision / added cell); with --apply
also tmp/<stamp>_membership_full.xlsx and prints 'full workbook <path>' and 'changed tabs: ...'. Read-only CAVE.
Usage: membership_check.py BOOK.xlsx [--apply] [--census-targets [--hold-target-inputs]] [--new-fill AARRGGBB]"""
import collections
import copy
import datetime
import glob
import importlib.util
import os
import re
import statistics
import sys
import time

import openpyxl
import pandas as pd
from openpyxl.styles import PatternFill

from faab import ol_meshes, synsnap
from faab.clients.cave import client as cave_client, roots_at_xyz
from faab.config import TMP, fig
from faab.partners import home_column as HC
from faab.partners.sheet import cell_text as s, is_rules, utc_stamp

ID = re.compile(r"\d{18}")
UNTRACKED = {"", "new", "new-dup", "new?"}
TOP, HOP2_MIN, THR = 20, 2, 3
BELOW = re.compile(r"(\d{4}-\d{2}-\d{2}): now below block criteria \(([^)]*)\)")
LARGE_CABLE, LARGE_OUTSIDE = 1500.0, 0.15
PATH_FILL = "FFCCE8F8"  # column A of PRg1toT4T5 rows on a photoreceptor path (scripts/partners/t4t5_sort.py)
TABS = ("PRs", "PRg1hop1", "PRg2hop1", "PRg1hop2", "PRg1toT4T5")
CENSUS_TAB, CENSUS_WIDE = "T4T5s", 40  # --census-targets: a path cell feeding >= 40 T4T5s cells is wide-field, not followed
CENSUS_DIST = HC.DIST_UM  # the distance column's header (um since 2026-12-29; HC.DIST_OLD is still read)
PR3_TITLE = ("T4T5 (the targets = PR+3, 3 connections downstream of the PRs): {n} T4/T5 cells reached from PR group 1 "
             "through a PR+1 and a PR+2 cell (>= 3 synapses per connection), closest to the PR group 1 axis first; "
             "{n0} came from an earlier candidate list, the others from the T4T5s tab by the same rule (since {day})")


def seatable_glia():
    """current roots SeaTable calls glia or not a neuron (newest fetch in figures/sheets)"""
    files = sorted(glob.glob(fig("*_seatable_aedes_main.tsv")))
    if not files:
        return set()
    S = pd.read_csv(files[-1], sep="\t", dtype=str, usecols=["root_now", "superclass"]).fillna("")
    return set(S.root_now[S.superclass.isin(["glia", "not_a_neuron"]) & (S.root_now != "")])


def read_tab(ws, tab):
    """data rows of a tab: dict(tab, row, title, hdr (header row), cols, v (values by header))"""
    out, cols, title, hdr = [], None, "", None
    for r, row in enumerate(ws.iter_rows(values_only=True), 1):
        v = [s(x) for x in row]
        if "xyz" in v and ("root_id_curr" in v or "root_id_orig" in v):
            cols, hdr = {h: i for i, h in enumerate(v) if h}, r
            continue
        if v and is_rules(v[0]):  # the block's 'rules: ...' row: not its title
            continue
        if cols is None:
            if v and v[0]:
                title = v[0]
            continue
        vals = {h: (v[i] if i < len(v) else "") for h, i in cols.items()}
        if ID.fullmatch(vals.get("root_id_curr", "")) or ID.fullmatch(vals.get("root_id_orig", "")):
            out.append(dict(tab=tab, row=r, title=title, hdr=hdr, cols=cols, v=vals))
        elif v and v[0] and not any(v[1:4]):
            title = v[0]
    return out


def cell(x):
    """the row's cell NOW: the root at its xyz (looked up when the check runs), else root_id_curr"""
    if x.get("now"):
        return x["now"]
    v = x["v"]
    return v.get("root_id_curr") if ID.fullmatch(v.get("root_id_curr", "")) else v.get("root_id_orig", "")


def tracked(x):
    v = x["v"]
    return v.get("status", "").strip().lower() not in UNTRACKED or bool(v.get("proofreader", "").strip())


def first_int(t):
    m = re.search(r"\d+", t or "")
    return int(m.group()) if m else 0


def ranked(counts, tracked_cells, min_n=1, listed=()):
    """partners by count; ties: cells the block lists already first (a tie carries no information, so a listed cell
    keeps its place - otherwise edits that only change root ids would swap tied rows in and out), then tracked cells,
    then the lower root id (the builders' rule)"""
    listed = set(listed)
    return sorted(((c, n) for c, n in counts.items() if n >= min_n),
                  key=lambda kv: (-kv[1], kv[0] not in listed, kv[0] not in tracked_cells, int(kv[0])))


def analyze(book, census=False, hold=False, max_um=None):
    wb = openpyxl.load_workbook(book, read_only=True)
    tabs = {t: read_tab(wb[t], t) for t in TABS if t in wb.sheetnames}
    crows = read_tab(wb[CENSUS_TAB], CENSUS_TAB) if census and CENSUS_TAB in wb.sheetnames else []
    allrows = [x for rows in list(tabs.values()) + [crows] for x in rows
               if len(re.findall(r"-?\d+(?:\.\d+)?", x["v"].get("xyz", ""))) == 3]
    for x, r in zip(allrows, roots_at_xyz([x["v"]["xyz"] for x in allrows])):
        if r:
            x["now"] = str(int(r))
    moved = sum(1 for x in allrows if x.get("now") and x["now"] != x["v"].get("root_id_curr"))
    print(f"{len(allrows)} rows looked up at their xyz: {moved} on a root other than root_id_curr now", flush=True)
    curr_of = collections.defaultdict(collections.Counter)
    for rows in tabs.values():
        for x in rows:
            o, c = x["v"].get("root_id_orig", ""), cell(x)
            if ID.fullmatch(o) and ID.fullmatch(c):
                curr_of[o][c] += 1
    now_of = lambda i: curr_of[i].most_common(1)[0][0] if curr_of.get(i) else i  # noqa: E731
    tracked_cells = {cell(x) for rows in tabs.values() for x in rows if tracked(x)}
    prs, pr_orig_of, g = collections.defaultdict(set), {}, None
    for row in wb["PRs"].iter_rows(values_only=True):
        a = s(row[0]) if row else ""
        m = re.fullmatch(r"group (\d+)", a)
        if m:
            g = int(m.group(1))
        elif g in (1, 2) and ID.fullmatch(a):
            prs[g].add(a)
    pr_now = {g: {now_of(o) for o in ids} for g, ids in prs.items()}
    pr_class = {x["v"].get("root_id_orig", ""): x["v"].get("class", "") for x in tabs["PRs"]}
    for g, ids in prs.items():
        for o in ids:
            pr_orig_of[now_of(o)] = o
    t5 = tabs["PRg1toT4T5"]
    hop = lambda x: x["v"].get("hop", "")  # noqa: E731
    # rows on a photoreceptor path (column A light blue, set by the T4/T5 sort, David 2026-11-12) pass the T4T5-1 /
    # T4T5-2 rule too: that sort adds such cells whatever their synapses onto the seeds, so removing them here would
    # only have it add them back
    wsf = openpyxl.load_workbook(book)["PRg1toT4T5"]
    for x in t5:
        f = wsf.cell(x["row"], 1).fill
        x["on_path"] = bool(f is not None and f.fill_type == "solid" and f.fgColor.rgb == PATH_FILL)
    targets = {cell(x) for x in t5 if hop(x) == "PR+3"}
    in1 = [x for x in t5 if hop(x) == "T4T5-1"]
    t2title = next((x["title"] for x in t5 if hop(x) == "T4T5-2" and x["title"].startswith("T4T5-2")), "")
    excl = {now_of(i) for i in ID.findall(t2title.split("EXCLUDED", 1)[-1].split("T4T5-1_root_id")[0])}
    # the size scale = the median cable of the T4T5-1 rows people worked on (2026-12-29: with 619 unproofread cells
    # added to the block, many of them short fragments, the median over ALL rows fell so far that 170 cells counted as
    # wide-field and 162 existing T4T5-2 rows lost their seed; until then all but one row were worked on)
    cab = [first_int(x["v"].get("cable_um")) for x in in1 if first_int(x["v"].get("cable_um")) and tracked(x)]
    wide = {cell(x) for x in in1 if cab and first_int(x["v"].get("cable_um")) >= 3 * statistics.median(cab)}
    seeds = {cell(x) for x in in1} - excl - wide
    # the tab's other cells one connection upstream of a target: the wide-field T4T5-1 cells and the PR+2 cells. A
    # T4T5-2 row on a photoreceptor path feeds one of these, not a seed; its list shows them (2026-11-23: listing seeds
    # only blanked 11 such rows' nsyn)
    upstream_other = (excl | wide | {cell(x) for x in t5 if hop(x) == "PR+2"}) - seeds
    not_t = {cell(x) for x in t5 if hop(x).startswith("PR+3, not")}
    # a notT4T5-1 row is recounted onto the cell(s) its own T4T5_root_id lists (2027-01-02: until then onto every
    # 'PR+3, not T4/T5' row's cell, so rows whose removed target has no row of its own got another cell's count)
    not_ids = lambda x: {now_of(i) for i in ID.findall(x["v"].get("T4T5_root_id", ""))}  # noqa: E731
    not_listed = set().union(*[not_ids(x) for x in t5 if hop(x) == "notT4T5-1"] or [set()])
    hop1_U = {}
    for x in tabs["PRg1hop2"]:
        h = x["v"].get("hop1_root_id", "")
        if ID.fullmatch(h):
            hop1_U[h] = now_of(h)
    own = pr_now.get(1, set())
    skip_h1 = {cell(x) for x in tabs["PRg1hop1"] if "glia" in x["v"].get("annotation", "").lower()
               or x["v"].get("status", "").strip().lower() == "stopped"}

    when = datetime.datetime.now(datetime.timezone.utc)
    snap, client = synsnap.Snapshot(), cave_client()
    pre1 = set().union(*pr_now.values()) | set(hop1_U.values())
    E = snap.edges(pre=[int(i) for i in pre1], when=when, client=client)
    out_n = collections.defaultdict(dict)
    for e in E.itertuples():
        out_n[str(e.pre)][str(e.post)] = int(e.n)
    X = {c for U in own for c, n in out_n.get(U, {}).items() if n >= THR}
    # rule B on today's counts -> the hop-1 cells that should have a PRg1hop2 block
    sel = collections.defaultdict(list)  # hop-1 cell -> [(PR orig, n)]
    for U in own:
        d = ranked({c: n for c, n in out_n.get(U, {}).items() if c not in own and c not in skip_h1}, tracked_cells, 2,
                   listed=set(hop1_U.values()))
        strong = [(c, n) for c, n in d if n >= 3]
        for c, n in (strong[:5] if len(strong) >= 3 else d[:3]):
            sel[c].append((pr_orig_of.get(U, U), n))
    new_h1 = sorted(set(sel) - set(hop1_U.values()))
    xrows = {cell(x) for x in t5 if hop(x) == "PR+1"}
    E2 = snap.edges(pre=[int(i) for i in (X | xrows | set(new_h1)) - pre1], when=when, client=client)
    for e in E2.itertuples():
        out_n[str(e.pre)][str(e.post)] = int(e.n)
    # --census-targets: T4T5s-tab cells with a PR group 1 path (see the module docstring) join the targets
    new_targets, cpath, Xc, census_rep, move_rows, cdist = set(), {}, set(), [], {}, None
    if census:
        cen = {}
        for x in crows:
            cen.setdefault(cell(x), x)
        all_prs = {cell(x) for x in tabs["PRs"]}
        glia = seatable_glia()
        Xc = {x for x in X if x not in all_prs and x not in glia and x not in cen}
        ycand = {c for x in Xc for c, n in out_n.get(x, {}).items() if n >= THR} - all_prs - glia - set(cen)
        Ey = snap.edges(pre=[int(i) for i in ycand if i not in out_n], when=when, client=client)
        for e in Ey.itertuples():
            out_n[str(e.pre)][str(e.post)] = int(e.n)
        fed = {y: {t: n for t, n in out_n.get(y, {}).items() if n >= THR and t in cen} for y in ycand}
        wide_y = {y for y, f in fed.items() if len(f) >= CENSUS_WIDE}
        for y, f in fed.items():
            if y not in wide_y:
                for t, n in f.items():
                    cpath.setdefault(t, []).append((y, n))
        # a reached cell that sits on a T4T5-1 / T4T5-2 / PR+1 / PR+2 row already (a T4/T5 that feeds a target or a
        # T4T5-1 cell): its row MOVES to the T4T5 block with everything typed on it (a target is listed as a target,
        # as the other blocks' rules have it); on any other row of the tab it stays where it is
        movable = {cell(x): x for x in t5 if hop(x) in ("T4T5-1", "T4T5-2", "PR+1", "PR+2")}
        on_tab = {cell(x) for x in t5}
        cand = set(cpath) - targets - not_t
        move_rows = {t: movable[t] for t in cand if t in movable}
        elsewhere = sorted((cand & on_tab) - set(move_rows))
        new_targets = cand - set(elsewhere)
        census_rep.append(f"PR+3 from the {CENSUS_TAB} tab: {len(cen)} cells; PR group 1 -> {len(Xc)} cells -> "
                          f"{sum(1 for y, f in fed.items() if f and y not in wide_y)} cells ({len(wide_y)} wide-field left "
                          f"out) -> {len(cpath)} {CENSUS_TAB} cells; targets already {len(set(cpath) & targets)} of "
                          f"{len(targets)}; joining the targets {len(new_targets)}: {len(new_targets) - len(move_rows)} "
                          f"new to the tab, {len(move_rows)} moved from their T4T5-1 / T4T5-2 / PR+1 / PR+2 row"
                          + (f"; with a path but on another row of this tab, left there: {', '.join(elsewhere)}" if elsewhere else ""))

        def cdist(t):
            try:
                return float(cen[t]["v"].get(CENSUS_DIST, "") or cen[t]["v"].get(HC.DIST_OLD, ""))
            except ValueError:
                return float("inf")
    old_targets = set(targets)
    if not hold:
        targets = targets | new_targets
    Ein = snap.edges(post=[int(i) for i in targets | seeds | not_t | not_listed | upstream_other], when=when, client=client)
    in_n = collections.defaultdict(dict)
    for e in Ein.itertuples():
        in_n[str(e.post)][str(e.pre)] = int(e.n)
    n_onto = lambda c, S: max([in_n[t].get(c, 0) for t in S] or [0])  # noqa: E731
    print(f"snapshot caught up to {when:%Y-%m-%d %H:%M} UTC: {len(E) + len(E2)} output edges, {len(Ein)} input edges; "
          f"{len(targets)} targets, {len(seeds)} T4T5-2 seeds ({len(excl | wide)} wide-field left out: {len(excl)} named, "
          f"{len(wide - excl)} by cable >= 3 x {statistics.median(cab) if cab else 0:g} um, the median of {len(cab)} worked-on T4T5-1 rows)",
          flush=True)

    A = dict(book=book, when=when, out_n=out_n, in_n=in_n, targets=targets, seeds=seeds, upstream_other=upstream_other,
             own=own, pr_now=pr_now,
             pr_orig_of=pr_orig_of, pr_class=pr_class, now_of=now_of, hop1_U=hop1_U, sel=sel, rows=[], adds=[],
             blocks=[], titles={}, census=census, Xc=Xc, reports=list(census_rep), cdist=cdist,
             orig_of={cell(x): x["v"].get("root_id_orig", "") for x in t5 if hop(x) in ("PR+1", "PR+2")})
    day = f"{when:%Y-%m-%d}"

    def judge(x, block, n_now, ok, rule, extra=None, action=None):
        tr = tracked(x)
        act = action or ("" if ok else ("move down + note" if tr else "remove (untracked)"))
        A["rows"].append(dict(tab=x["tab"], block=block, row=x["row"], root=cell(x), tracked=tr,
                              nsyn_old=first_int(x["v"].get("nsyn")), nsyn_now=n_now, passes=ok, rule=rule, action=act,
                              x=x, extra=extra or {}))

    def add(tab, block, c, n, rule, extra=None):
        A["adds"].append(dict(tab=tab, block=block, root=c, nsyn_now=n, rule=rule, extra=extra or {}))

    for tab, g in (("PRg1hop1", 1), ("PRg2hop1", 2)):
        by_block = collections.defaultdict(list)
        for x in tabs.get(tab, []):
            by_block[x["v"].get("upstream_PR", "")].append(x)
        for u_orig, rows in by_block.items():
            U = now_of(u_orig)
            top = ranked(out_n.get(U, {}), tracked_cells, listed={cell(x) for x in rows})[:TOP]
            in_top = {c for c, _ in top}
            rule = f"top {TOP} partners of the PR"
            for x in rows:
                judge(x, f"PR {u_orig}", out_n.get(U, {}).get(cell(x), 0), cell(x) in in_top, rule, dict(U=U))
            have = {cell(x) for x in rows}
            for c, n in top:
                if c not in have:
                    add(tab, f"PR {u_orig}", c, n, rule, dict(U=U, u_orig=u_orig, ptype=rows[0]["v"].get("PRtype", rows[0]["v"].get("class", ""))))
    by_block = collections.defaultdict(list)
    for x in tabs.get("PRg1hop2", []):
        by_block[x["v"].get("hop1_root_id", "")].append(x)
    gone = {h for h, U in hop1_U.items() if U not in sel}
    for h_orig, rows in by_block.items():
        U = hop1_U.get(h_orig, h_orig)
        top = ranked(out_n.get(U, {}), tracked_cells, HOP2_MIN, listed={cell(x) for x in rows})[:TOP]
        in_top = {c for c, _ in top}
        rule = f"top {TOP} partners of the hop-1 cell, nsyn >= {HOP2_MIN}"
        for x in rows:
            ok = cell(x) in in_top and h_orig not in gone
            judge(x, f"hop-1 {h_orig}", out_n.get(U, {}).get(cell(x), 0), ok,
                  rule if h_orig not in gone else "its hop-1 cell no longer qualifies (rule B)", dict(U=U))
        if h_orig in gone:
            A["blocks"].append(dict(tab="PRg1hop2", kind="gone", hop1=h_orig, U=U))
            continue
        have = {cell(x) for x in rows}
        for c, n in top:
            if c not in have:
                add("PRg1hop2", f"hop-1 {h_orig}", c, n, rule, dict(U=U, h_orig=h_orig, h1_rows=rows))
    for c in new_h1:
        top = ranked(out_n.get(c, {}), tracked_cells, HOP2_MIN)[:TOP]
        A["blocks"].append(dict(tab="PRg1hop2", kind="new", hop1=c, U=c, prs=sel[c], top=top))

    Y = {c for x in X for c, n in out_n.get(x, {}).items() if n >= THR and n_onto(c, targets) >= THR}
    Xp = {x for x in X if any(out_n.get(x, {}).get(y, 0) >= THR for y in Y)}
    listed = {cell(x) for x in t5}
    for x in t5:
        c, h = cell(x), hop(x)
        lowp = x["title"].startswith("LOW PRIORITY")
        if move_rows.get(c) is x:  # a T4T5s cell with a PR group 1 path: this row leaves its block for the T4T5 block
            judge(x, ("LOW PRIORITY " if lowp and h == "T4T5-2" else "") + h, first_int(x["v"].get("nsyn")), False,
                  f"{CENSUS_TAB} cell on a PR group 1 path: a target", action="move to the T4T5 block (PR+3)")
        elif h == "PR+1":
            n = max([out_n.get(U, {}).get(c, 0) for U in own] or [0])
            judge(x, "PR+1", n, n >= THR and c in Xp, ">= 3 from a PR group 1 PR, on to a target")
        elif h == "PR+2":
            n = max([out_n.get(p, {}).get(c, 0) for p in Xp | xrows] or [0])
            judge(x, "PR+2", n, n >= THR and n_onto(c, targets) >= THR, ">= 3 from a PR+1 cell, >= 3 onto a target")
        elif h == "T4T5-1":
            n = n_onto(c, targets)
            judge(x, "T4T5-1", n, n >= THR or x["on_path"], ">= 3 onto a target, or on a photoreceptor path")
        elif h == "T4T5-2":
            n = n_onto(c, seeds)
            judge(x, "LOW PRIORITY T4T5-2" if lowp else "T4T5-2", n, n >= THR or x["on_path"],
                  ">= 3 onto a T4T5-1 seed, or on a photoreceptor path")
        elif h == "notT4T5-1":
            # none left onto the listed cell (its root may have changed since): the count on the sheet stays
            judge(x, "notT4T5-1", n_onto(c, not_ids(x)) or first_int(x["v"].get("nsyn")), True, "recount only")
        elif h == "PR+3" and census:  # the block's rows stay as they are; listed so that new targets can join them
            judge(x, "PR+3", first_int(x["v"].get("nsyn")), True, "target (row kept as it is)")
    for t in sorted(old_targets):
        if not any(in_n[t].get(y, 0) >= THR for y in Y):
            A.setdefault("reports", []).append(f"PR+3 target {t}: no PR group 1 path at >= 3 synapses per connection now")
    for t in sorted(new_targets, key=lambda t: (cdist(t), int(t))):
        ys = sorted(cpath[t], key=lambda kv: (-kv[1], int(kv[0])))
        add("PRg1toT4T5", "PR+3", t, ys[0][1], f"{CENSUS_TAB} cell on a PR group 1 path", dict(ys=ys, moved=move_rows.get(t)))
    skip5 = listed | targets | new_targets | set().union(*pr_now.values())
    for c in sorted(Xp - skip5):
        add("PRg1toT4T5", "PR+1", c, max(out_n.get(U, {}).get(c, 0) for U in own), "on a PR group 1 path")
    for c in sorted(Y - skip5):
        add("PRg1toT4T5", "PR+2", c, max([out_n.get(p, {}).get(c, 0) for p in Xp] or [0]), "on a PR group 1 path")
    best1 = collections.Counter()
    for t in targets:
        for c, n in in_n[t].items():
            best1[c] = max(best1[c], n)
    for c, n in sorted(best1.items(), key=lambda kv: (-kv[1], int(kv[0]))):
        if n >= THR and c not in skip5 | Y:
            add("PRg1toT4T5", "T4T5-1", c, n, ">= 3 onto a target")
    best2 = collections.Counter()
    for t in seeds:
        for c, n in in_n[t].items():
            best2[c] = max(best2[c], n)
    cand2 = [(c, n) for c, n in sorted(best2.items(), key=lambda kv: (-kv[1], int(kv[0])))
             if n >= THR and c not in skip5 | Y and best1.get(c, 0) < THR]
    # distance of each T4T5-2 candidate from the PR group 1 axis in um (the T4/T5 sort's measure: the median over its
    # synapses onto the seeds it feeds with >= 3, from the newest saved home-column lines); --t4t5-2-max-um N keeps
    # candidates farther than N um out of the block (David 2026-12-29: "Perhaps it should be limited by distance";
    # he picked 5 columns, restated as 25 um when the sheet's distances went to um the same night; the median before
    # rounding is compared). Rows the block already has are never taken out by distance.
    far2 = set()
    max_cols = max_um  # (the name the code below was written with)
    if cand2 and (census or max_cols is not None):
        try:
            lines, col_um, meta = HC.load()
        except FileNotFoundError:
            lines = None
        if lines:
            ids2 = [c for c, _ in cand2]
            df = snap.synapses(pre=[int(c) for c in ids2], post=[int(t) for t in seeds], when=when, positions=True, client=client)
            df = df[df.pre_root != df.post_root]
            pre_s, post_s = df.pre_root.astype(str), df.post_root.astype(str)
            strong = [in_n[t].get(c, 0) >= THR for c, t in zip(pre_s, post_s)]
            df = df[strong]
            P = df[["post_x", "post_y", "post_z"]].to_numpy(float) * HC.VOX
            df = df.assign(x=P[:, 0], y=P[:, 1], z=P[:, 2], np=ol_meshes.assign(P, HC.LABELS) if len(df) else [])
            df = df.assign(d=HC.dist_um(df, lines), pre=df.pre_root.astype(str))
            med = df.groupby("pre").d.median()
            dist2 = {c: (float(med[c]) if c in med.index and med[c] == med[c] else float("nan")) for c in ids2}
            edges = [10, 15, 20, 25, 30, 40, 50]
            v = [d for d in dist2.values() if d == d]
            cum = ", ".join(f"<= {e}: {sum(1 for d in v if d <= e)}" for e in edges)
            A.setdefault("reports", []).append(
                f"T4T5-2 candidates (>= 3 onto a T4T5-1 seed, on no row yet): {len(cand2)}; by distance from the PR group 1 "
                f"axis in um (lines {os.path.basename(meta['path'])}): {cum}, all with a distance {len(v)}, "
                f"none in the right optic lobe {len(dist2) - len(v)}")
            if max_cols is not None:
                far2 = {c for c, d in dist2.items() if d == d and d > max_cols}
                A["reports"].append(f"T4T5-2: {len(far2)} candidates farther than {max_cols:g} um are not added "
                                    f"(--t4t5-2-max-um); {len(cand2) - len(far2)} added")
    for c, n in cand2:
        if c not in far2:
            add("PRg1toT4T5", "T4T5-2", c, n, ">= 3 onto a T4T5-1 seed")
    A["day"] = day
    return A


def report(A, applied=False):
    rows = pd.DataFrame([{k: v for k, v in r.items() if k not in ("x", "extra")} for r in A["rows"]])
    adds = pd.DataFrame([{k: v for k, v in r.items() if k != "extra"} for r in A["adds"]])
    if len(adds):
        adds = adds.assign(row="", tracked=False, nsyn_old="", passes=True, action="add (NEW, by nsyn)")
    R = pd.concat([rows, adds], ignore_index=True)
    path = fig(f"{utc_stamp()}_membership_{'changes' if applied else 'dryrun'}.tsv")
    R.to_csv(path, sep="\t", index=False)
    print(f"\n{'APPLIED' if applied else 'DRY RUN (nothing written to the sheet)'} on {A['book'].rsplit('/', 1)[-1]}")
    for tab, g in R.groupby("tab", sort=False):
        r = g[g.row != ""]
        ch = (r.nsyn_old.astype(int) != r.nsyn_now.astype(int)).sum() if len(r) else 0
        print(f"\n{tab}: {len(r)} rows; nsyn changed {int(ch)}; below the criteria {int((r.passes == False).sum())} -> "  # noqa: E712
              f"removed (untracked) {int((r.action == 'remove (untracked)').sum())}, moved down + noted "
              f"{int((r.action == 'move down + note').sum())}; added {int((g.action == 'add (NEW, by nsyn)').sum())}")
        for b, gb in g.groupby("block", sort=False):
            rb = gb[gb.row != ""]
            k = dict(remove=int((rb.action == "remove (untracked)").sum()), move=int((rb.action == "move down + note").sum()),
                     add=int((gb.action == "add (NEW, by nsyn)").sum()))
            if any(k.values()):
                print(f"   {str(b)[:60]:60s} rows {len(rb):4d}  removed {k['remove']:3d}  moved {k['move']:3d}  added {k['add']:3d}")
    for b in A["blocks"]:
        if b["kind"] == "new":
            print(f"PRg1hop2: new block for hop-1 cell {b['hop1']} ({', '.join(f'PR {p} {n} syn' for p, n in b['prs'])}), "
                  f"{len(b['top'])} rows")
        else:
            print(f"PRg1hop2: block of hop-1 cell {b['hop1']} kept, its cell no longer qualifies")
    for line in A.get("reports", []):
        print(line)
    print(f"written {path}")
    return path


# --------------------------------------------------------------------------------------------------------- apply
def _tib():
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "partners", "target_inputs_block.py")
    spec = importlib.util.spec_from_file_location("target_inputs_block", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def note_with_below(old, day, txt, below):
    """the notes with the 'now below block criteria' part added / updated (date kept) / removed"""
    parts = [p.strip() for p in re.split(r";\s*", old or "") if p.strip()]
    prev = next((BELOW.match(p) for p in parts if BELOW.match(p)), None)
    parts = [p for p in parts if not BELOW.match(p)]
    if below:  # the FIRST note (David 2026-12-29: "not buried in the middle of other notes")
        parts.insert(0, f"{prev.group(1) if prev else day}: now below block criteria ({txt})")
    return "; ".join(parts)


def lists_t4t5_2(c, A, in_n):
    """a T4T5-2 row's list: the seeds it feeds with >= 3; when none, the tab's other cells one connection upstream of
    a target (PR+2, wide-field T4T5-1) it feeds with >= 3 (rows on a photoreceptor path); when none, its strongest
    contacts among both (never an empty list while it has any)"""
    ids, ns, tot = lists_t4t5(c, A["seeds"], in_n, top_below=0)
    if ids:
        return ids, ns, tot
    ids, ns, tot2 = lists_t4t5(c, A["upstream_other"], in_n, top_below=0)
    if ids:
        return ids, ns, tot + tot2
    return lists_t4t5(c, A["seeds"] | A["upstream_other"], in_n)


def lists_t4t5(c, S, in_n, top_below=3):
    """(ids strongest first, counts, total): the cells of S that c feeds with >= THR; when none, its strongest
    contacts (>= 1, at most top_below) so a row below the criteria still shows what it has"""
    n = sorted(((t, in_n[t].get(c, 0)) for t in S if in_n[t].get(c, 0)), key=lambda kv: (-kv[1], kv[0]))
    keep = [kv for kv in n if kv[1] >= THR] or n[:top_below]
    return [k for k, _ in keep], [v for _, v in keep], sum(v for _, v in n)


def apply(A, out_path):
    TIB = _tib()
    wb = openpyxl.load_workbook(A["book"])
    c = cave_client()
    out_n, in_n, day = A["out_n"], A["in_n"], A["day"]
    when_txt = f"{A['when']:%Y-%m-%d %H:%M} UTC"
    rows_by_tab = collections.defaultdict(list)
    for r in A["rows"]:
        rows_by_tab[r["tab"]].append(r)
    adds_by_tab = collections.defaultdict(list)
    for a in A["adds"]:
        adds_by_tab[a["tab"]].append(a)
    new_blocks = [b for b in A["blocks"] if b["kind"] == "new"]
    gone = {b["hop1"] for b in A["blocks"] if b["kind"] == "gone"}

    # new cells: tracking from the other tabs, skeleton geometry, a point on each
    need = sorted({a["root"] for a in A["adds"]} | {cc for b in new_blocks for cc, _ in b["top"]})
    rec, geo, large, xyz = {}, {}, set(), {}
    if need:
        live = TIB.live_rows(wb, c)
        for tab in adds_by_tab.keys() | ({"PRg1hop2"} if new_blocks else set()):
            cells_t = sorted({a["root"] for a in adds_by_tab.get(tab, [])} |
                             ({cc for b in new_blocks for cc, _ in b["top"]} if tab == "PRg1hop2" else set()))
            rec.update({(tab, k): v for k, v in TIB.tracking(cells_t, live, tab).items()})
        sk, geo, large = TIB.geometry(need, LARGE_CABLE, LARGE_OUTSIDE, time.time())
        anyrec = {}
        for (tab, k), v in rec.items():
            anyrec.setdefault(k, v)
        xyz = TIB.find_xyz(need, anyrec, sk, c)
    changed_tabs = []
    log = []
    for tab in ("PRg1hop1", "PRg2hop1", "PRg1hop2", "PRg1toT4T5"):
        if tab not in wb.sheetnames:
            continue
        ws = wb[tab]
        width, last = ws.max_column, ws.max_row
        snap = {r: [(ws.cell(r, j).value, copy.copy(ws.cell(r, j)._style),
                     copy.copy(ws.cell(r, j).hyperlink) if ws.cell(r, j).hyperlink else None) for j in range(1, width + 1)]
                for r in range(1, last + 1)}
        heights = {r: ws.row_dimensions[r].height for r in range(1, last + 1) if ws.row_dimensions[r].height}
        dec = {r["row"]: r for r in rows_by_tab.get(tab, [])}
        upd = collections.defaultdict(dict)  # row -> {column name: value}

        def setv(r, name, val):
            if name in dec[r]["x"]["cols"]:
                upd[r][name] = val

        # value updates of existing rows
        totals = {}
        for r, d in dec.items():
            x, U = d["x"], d["extra"].get("U")
            cc = d["root"]
            if tab in ("PRg1hop1", "PRg2hop1", "PRg1hop2") and U:
                tot = totals.setdefault(U, sum(out_n.get(U, {}).values()))
                n = out_n.get(U, {}).get(cc, 0)
                setv(r, "nsyn", n)
                setv(r, "syn_pct", f"{round(100 * n / tot, 1):g}" if tot else "")
                if tab == "PRg1hop2":
                    hs = set(A["hop1_U"].values()) | {b["hop1"] for b in new_blocks}
                    setv(r, "h1_conv", sum(1 for h in hs if out_n.get(h, {}).get(cc, 0) > 0))
                else:
                    g = 1 if tab == "PRg1hop1" else 2
                    setv(r, "PR_conv", sum(1 for p in A["pr_now"].get(g, ()) if out_n.get(p, {}).get(cc, 0) > 0))
            elif tab == "PRg1toT4T5":
                h = x["v"].get("hop", "")
                if h == "T4T5-1":
                    ids, ns, tot = lists_t4t5(cc, A["targets"], in_n)
                    setv(r, "T4T5_root_id", ", ".join(ids))
                    setv(r, "nsyn", ", ".join(map(str, ns)) or 0)  # no contact left: 0, not blank (David 2026-11-29)
                    setv(r, "nsyn_out", tot)
                    setv(r, "T4T5_reached", len([v for v in ns if v >= THR]))
                elif h == "T4T5-2":
                    ids, ns, tot = lists_t4t5_2(cc, A, in_n)
                    reach = sorted({t for s_ in ids for t in A["targets"] if in_n[t].get(s_, 0) >= THR})
                    setv(r, "T4T5-1_root_id", ", ".join(ids))
                    setv(r, "nsyn", ", ".join(map(str, ns)) or 0)  # no contact left: 0, not blank (David 2026-11-29)
                    setv(r, "nsyn_out", tot)
                    setv(r, "T4T5_root_id", ", ".join(reach))
                    setv(r, "T4T5_reached", len(reach))
                elif h in ("PR+1", "PR+2", "notT4T5-1"):
                    col = {"PR+1": "PR_root_id", "PR+2": "hop1_root_id", "notT4T5-1": None}[h]
                    if col:
                        ids = ID.findall(x["v"].get(col, ""))
                        ns = [out_n.get(A["now_of"](i), {}).get(cc, 0) for i in ids]
                    else:
                        ns = [d["nsyn_now"]]
                    if ns:
                        setv(r, "nsyn", ", ".join(map(str, ns)) if len(ns) > 1 else ns[0])
            if "notes" in x["cols"] and d["block"] != "PR+3":  # PR+3 rows are kept exactly as typed
                txt = (f"nsyn={d['nsyn_now']}" if "no longer qualifies" not in d["rule"]
                       else f"its hop-1 cell no longer qualifies, nsyn={d['nsyn_now']}")
                new = note_with_below(x["v"].get("notes", ""), day, txt, d["action"] == "move down + note")
                if new != x["v"].get("notes", ""):
                    setv(r, "notes", new)
            for k2, v2 in upd[r].items():
                if s(v2) != s(x["v"].get(k2, "")):
                    log.append(dict(tab=tab, row=r, root=cc, column=k2, old=x["v"].get(k2, ""), new=v2,
                                    why="membership: recount / criteria"))

        # runs of data rows (one block's rows); their new order
        runs, cur = [], []
        for r in range(1, last + 1):
            if r in dec:
                cur.append(r)
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        block_of = lambda rr: collections.Counter(dec[q]["block"] for q in rr).most_common(1)[0][0]  # noqa: E731
        names_of = {}
        for rr in runs:
            x0 = dec[rr[0]]["x"]
            names_of[rr[0]] = [n for n, _ in sorted(x0["cols"].items(), key=lambda kv: kv[1])]
        plan, n_removed, n_added = [], 0, 0
        run_at = {rr[0]: rr for rr in runs}
        writer_cache = {}

        def writer_for(rr):
            if rr[0] not in writer_cache:
                x0 = dec[rr[0]]["x"]
                hdr = x0["hdr"]
                names = [s(ws.cell(hdr, j).value) for j in range(1, width + 1)]
                k = max(i for i, nn in enumerate(names) if nn) + 1
                names = names[:k]
                # a plain row: no colored cell from column B on (a white fill counts as none; 2026-12-29: every T4T5-1
                # row carried one, so the block's first row - a path row - served as the pattern)
                colored = lambda cc: TIB.solid(cc) and cc.fill.fgColor.rgb not in ("FFFFFFFF", "00FFFFFF")  # noqa: E731
                plain = next((q for q in rr if not any(colored(ws.cell(q, j)) for j in range(2, k + 1))), rr[0])
                title_r = max(1, hdr - 1)
                # the Writer's columns count from 1; read_tab's from 0 (until 2026-12-29 the 0-based ones were passed:
                # every cell of a new row took the style of the column to its LEFT - a path row's light blue in
                # column B, the date format on proofreader / checker instead of pr_date / chk_date)
                writer_cache[rr[0]] = (TIB.Writer(wb, ws, title_r, hdr, names, plain,
                                                  {k_: v_ + 1 for k_, v_ in x0["cols"].items()}), names)
            return writer_cache[rr[0]]

        def new_row(tab_, a, rr):
            k, ex = a["root"], a["extra"]
            R_ = rec.get((tab_, k)) or {}
            bv = R_["best"]["values"] if R_.get("best") else {}
            d = {"root_id_orig": k, "root_id_curr": k, "xyz": xyz.get(k, ""), "annotation": R_.get("annotation", ""),
                 "status": R_.get("status", "NEW"), "pr_date": bv.get("pr_date"), "proofreader": R_.get("proofreader", ""),
                 "chk_date": bv.get("chk_date"), "checker": R_.get("checker", ""), "notes": "",
                 "SeaTable": R_.get("seatable", ""), "link": R_.get("link", ""), "tracked_in": R_.get("tracked_in", ""),
                 "_src": R_.get("best") or (R_["rows"][0] if R_.get("rows") else None)}
            if tab_ in ("PRg1hop1", "PRg2hop1"):
                U = ex["U"]
                tot = sum(out_n.get(U, {}).values())
                g = 1 if tab_ == "PRg1hop1" else 2
                d.update(upstream_PR=ex["u_orig"], PRtype=ex.get("ptype", ""), **{"class": ex.get("ptype", "")},
                         nsyn=a["nsyn_now"], syn_pct=f"{round(100 * a['nsyn_now'] / tot, 1):g}" if tot else "",
                         PR_conv=sum(1 for p in A["pr_now"].get(g, ()) if out_n.get(p, {}).get(k, 0) > 0))
            elif tab_ == "PRg1hop2":
                U = ex["U"]
                tot = sum(out_n.get(U, {}).values())
                v0 = ex["h1_rows"][0]["v"] if ex.get("h1_rows") else {}
                hs = set(A["hop1_U"].values()) | {b["hop1"] for b in new_blocks}
                d.update(PR_root_id=ex.get("prs_txt", v0.get("PR_root_id", "")), PRtype=ex.get("ptype", v0.get("PRtype", "")),
                         hop1_root_id=ex.get("h_orig", ""), h1_nsyn=ex.get("h1_nsyn", v0.get("h1_nsyn", "")),
                         nsyn=a["nsyn_now"], syn_pct=f"{round(100 * a['nsyn_now'] / tot, 1):g}" if tot else "",
                         h1_conv=sum(1 for h in hs if out_n.get(h, {}).get(k, 0) > 0))
            else:
                gm = geo.get(k, {})
                d.update(hop=a["block"].replace("LOW PRIORITY ", ""),
                         cable_um="" if not gm or gm.get("cable") != gm.get("cable") else int(round(gm["cable"])),
                         neuropils=gm.get("summ", ""))
                if a["block"].endswith("T4T5-1"):
                    ids, ns, tot = lists_t4t5(k, A["targets"], in_n)
                    d.update(T4T5_root_id=", ".join(ids), nsyn=", ".join(map(str, ns)), nsyn_out=tot, T4T5_reached=len(ids))
                elif a["block"].endswith("T4T5-2"):
                    ids, ns, tot = lists_t4t5_2(k, A, in_n)
                    reach = sorted({t for s_ in ids for t in A["targets"] if in_n[t].get(s_, 0) >= THR})
                    d.update(**{"T4T5-1_root_id": ", ".join(ids)}, nsyn=", ".join(map(str, ns)), nsyn_out=tot,
                             T4T5_root_id=", ".join(reach), T4T5_reached=len(reach))
                elif a["block"] == "PR+1":
                    pp = sorted(((A["pr_orig_of"].get(U, U), out_n.get(U, {}).get(k, 0)) for U in A["own"]
                                 if out_n.get(U, {}).get(k, 0) >= THR), key=lambda kv: -kv[1])
                    d.update(PR_root_id=", ".join(p for p, _ in pp), nsyn=", ".join(str(n) for _, n in pp))
                elif a["block"] == "PR+3":  # the row's path: PR+2 cells feeding it (strongest first), their PR+1 cells, the PRs
                    ys = ex["ys"]
                    xs, pp = {}, {}
                    for x_ in A["Xc"]:
                        m = max([out_n.get(x_, {}).get(y, 0) for y, _ in ys] or [0])
                        if m >= THR:
                            xs[x_] = m
                    xl = sorted(xs, key=lambda q: (-xs[q], int(q)))
                    for U in A["own"]:
                        m = max([out_n.get(U, {}).get(x_, 0) for x_ in xl] or [0])
                        if m >= THR:
                            pp[A["pr_orig_of"].get(U, U)] = m
                    pl = sorted(pp, key=lambda q: (-pp[q], int(q)))
                    oo = A["orig_of"]
                    d.update(PR_root_id=", ".join(pl),
                             PRtype=", ".join(dict.fromkeys(A["pr_class"].get(p, "") for p in pl if A["pr_class"].get(p, ""))),
                             hop1_root_id=", ".join(oo.get(q) or q for q in xl),
                             hop2_root_id=", ".join(oo.get(y) or y for y, _ in ys),
                             nsyn=", ".join(str(n) for _, n in ys), T4T5_reached=1)
                    mv = ex.get("moved")
                    if mv:  # the cell's own row of another block moves here: everything typed on it comes along
                        for nme in ("root_id_orig", "root_id_curr", "xyz", "annotation", "status", "pr_date", "proofreader",
                                    "chk_date", "checker", "notes", "SeaTable", "link", "tracked_in", "cable_um", "neuropils"):
                            if nme in mv["cols"]:
                                raw = snap[mv["row"]][mv["cols"][nme]][0]
                                if raw is not None and s(raw) != "":
                                    d[nme] = raw if nme in ("pr_date", "chk_date") else s(raw)
                                elif nme not in ("cable_um", "neuropils", "xyz"):
                                    d[nme] = None
                        d["_moved"] = True
            return ("new", d, writer_for(rr))

        # which run gets which added cells
        # (a run is named by the block most of its rows belong to, never by its first row: on 2027-01-02, 15 T4T5-1 rows
        # at the top of the T4T5-2 block hid that block, and its 34 new cells were dropped without a word)
        label_run = {}
        for rr in runs:
            label_run.setdefault(block_of(rr), rr)
        adds_run, no_run = collections.defaultdict(list), collections.defaultdict(list)
        for a in adds_by_tab.get(tab, []):
            b = a["block"]
            if tab == "PRg1toT4T5" and b == "T4T5-2" and a["root"] in large:
                b = "LOW PRIORITY T4T5-2" if "LOW PRIORITY T4T5-2" in label_run else b
                a["block"] = b
            if tab == "PRg1toT4T5" and b == "PR+2" and a["root"] in large:
                A.setdefault("reports", []).append(f"PR+2 candidate {a['root']} not added: very large, not Tm-sized")
                continue
            if b in label_run:
                adds_run[label_run[b][0]].append(a)
            else:
                no_run[b].append(a["root"])
        for b, cells_ in no_run.items():
            print(f"WARNING {tab}: {len(cells_)} new cells NOT added, no block '{b}' found on the tab: {', '.join(cells_)}", flush=True)
        first_note = next((r for r in range(1, last + 1) if s(snap[r][0][0]).startswith("note:")), None)
        # the T4T5 block's distance column: the column the other blocks' headers use for it
        pr3_dist, pr3_hdr = {}, None
        dc = next((j for q in range(1, last + 1) if s(snap[q][0][0]) == "hop"
                   for j, (v, _, _) in enumerate(snap[q], 1) if HC.is_dist_header(s(v))), None) if tab == "PRg1toT4T5" else None

        def put_dist(i, dist, style_j):
            cc = ws.cell(i, dc)
            cc.value = round(dist, 1) if dist == dist and dist != float("inf") else None
            cc._style = copy.copy(ws.cell(i, style_j)._style)

        r = 1
        while r <= last:
            if tab == "PRg1hop2" and r == first_note and new_blocks:
                hdr_src = dec[runs[-1][0]]["x"]["hdr"]
                title_src = hdr_src - 1
                for b in new_blocks:
                    cls = [A["pr_class"].get(p, "").replace("R1-R6", "R1–R6") for p, _ in b["prs"]]
                    prs_txt = "; ".join(f"PR {p} [{k}] {n} syn" for (p, n), k in zip(b["prs"], cls))
                    tot = sum(out_n.get(b["U"], {}).values())
                    title = (f"hop-1 {b['hop1']} (now {b['hop1']}) <- {prs_txt}: {tot} output synapses across "
                             f"{len(out_n.get(b['U'], {}))} partners (updated {when_txt}; block added {day}: its cell now "
                             f"qualifies)")
                    plan.append(("title", title, title_src))
                    plan.append(("old", hdr_src))
                    fake_rr = runs[-1]
                    for cc, n in b["top"]:
                        a = dict(root=cc, nsyn_now=n, block=f"hop-1 {b['hop1']}",
                                 extra=dict(U=b["U"], h_orig=b["hop1"], prs_txt=", ".join(p for p, _ in b["prs"]),
                                            h1_nsyn=", ".join(str(n2) for _, n2 in b["prs"]),
                                            ptype=", ".join(dict.fromkeys(cls))))
                        plan.append(new_row(tab, a, fake_rr))
                        n_added += 1
                    plan.append(("blank",))
            if r in run_at:
                rr = run_at[r]
                ok = [q for q in rr if dec[q]["passes"]]
                down = [q for q in rr if not dec[q]["passes"] and dec[q]["action"] == "move down + note"]
                n_removed += sum(1 for q in rr if dec[q]["action"] == "remove (untracked)")
                new = [new_row(tab, a, rr) for a in adds_run.get(rr[0], [])]
                n_added += len(new)
                if tab in ("PRg1hop1", "PRg2hop1", "PRg1hop2"):
                    key = lambda q: (-dec[q]["nsyn_now"], not dec[q]["tracked"], int(dec[q]["root"]))  # noqa: E731
                    items = [(-dec[q]["nsyn_now"], 0, int(dec[q]["root"]), ("old", q)) for q in ok]
                    items += [(-it[1]["nsyn"], 1, int(it[1]["root_id_curr"]), it) for it in new]
                    items.sort(key=lambda t: t[:3])
                    plan += [t[3] for t in items] + [("old", q) for q in sorted(down, key=key)]
                elif A.get("census") and block_of(rr) == "PR+3":
                    # the T4T5 block: every row by its distance from the PR group 1 column (the T4T5s tab's number;
                    # David 2026-12-29: "okay to move down the blue PR+3 cases and up purple"), no distance last
                    cd = A["cdist"]
                    pr3_hdr = dec[rr[0]]["x"]["hdr"]
                    ent = [((cd(dec[q]["root"]), int(dec[q]["root"])), ("old", q)) for q in ok]
                    for a_, it in zip(adds_run.get(rr[0], []), new):
                        it[1]["_dist"] = cd(a_["root"])
                        ent.append(((it[1]["_dist"], int(a_["root"])), it))
                    ent.sort(key=lambda e: e[0])
                    plan += [e[1] for e in ent] + [("old", q) for q in down]
                    pr3_dist.update({q: cd(dec[q]["root"]) for q in ok})
                else:  # PRg1toT4T5: the T4/T5 sort orders the T4T5 blocks afterwards (rows below the criteria last)
                    plan += [("old", q) for q in ok] + new + [("old", q) for q in down]
                r = rr[-1] + 1
                continue
            plan.append(("old", r))
            r += 1
        # block titles: counts and update times
        title_upd = {}
        for rr in runs:
            t_row = next((q for q in range(rr[0] - 1, 0, -1) if s(snap[q][0][0]) and not s(snap[q][1][0]) and q not in dec
                          and s(snap[q][0][0]) not in ("hop", "upstream_PR", "PR_root_id") and not is_rules(snap[q][0][0])), None)
            if t_row is None:
                continue
            t = s(snap[t_row][0][0])
            n_ok = sum(1 for q in rr if dec[q]["passes"]) + len(adds_run.get(rr[0], []))
            n_dn = sum(1 for q in rr if dec[q]["action"] == "move down + note")
            if tab in ("PRg1hop1", "PRg2hop1", "PRg1hop2"):
                U = dec[rr[0]]["extra"].get("U")
                if U:
                    t2 = re.sub(r"\d+ output synapses across \d+ partners \(updated [^)]*\)",
                                f"{sum(out_n.get(U, {}).values())} output synapses across {len(out_n.get(U, {}))} partners "
                                f"(updated {when_txt})", t)
                    h1 = dec[rr[0]]["x"]["v"].get("hop1_root_id", "")
                    if tab == "PRg1hop2" and h1 in gone and "no longer qualifies" not in t2:
                        t2 += f"; {day}: its hop-1 cell no longer qualifies for a block (rule B)"
                    title_upd[t_row] = t2
            elif re.match(r"(T4T5-1|T4T5-2|PR\+1|PR\+2|LOW PRIORITY)", t):
                t2 = re.sub(r"\(\+ \d+ now below the criteria[^)]*\)\s*", "", t)
                t2 = re.sub(r"(: )(\d+)( cells)", lambda m: f"{m.group(1)}{n_ok}{m.group(3)}", t2, count=1)
                if n_dn:
                    t2 = re.sub(r"(: \d+ cells)", rf"\1 (+ {n_dn} now below the criteria, noted, at the bottom)", t2, count=1)
                title_upd[t_row] = t2
            elif A.get("census") and block_of(rr) == "PR+3" and re.match(r"(T4T5|PR\+3) \(", t):
                if f"from the {CENSUS_TAB} tab" in t:  # a later run: only the count
                    t2 = re.sub(r"\): \d+ T4/T5 cells", f"): {n_ok} T4/T5 cells", t, count=1)
                else:
                    t2 = PR3_TITLE.format(n=n_ok, n0=len(rr), day=day)
                if t2 != t:
                    title_upd[t_row] = t2
        # write the plan
        blank_r = next((q for q in range(1, last + 1) if not any(s(v) for v, _, _ in snap[q])), None)
        for i, it in enumerate(plan, 1):
            ws.row_dimensions[i].height = None
            if it[0] == "old":
                q = it[1]
                for j, (v, st, hl) in enumerate(snap[q], 1):
                    cc = ws.cell(i, j)
                    cc.hyperlink = hl
                    cc.value, cc._style = v, copy.copy(st)
                if q in title_upd:
                    ws.cell(i, 1).value = title_upd[q]
                if q in upd:
                    cols = dec[q]["x"]["cols"]
                    for nme, val in upd[q].items():
                        ws.cell(i, cols[nme] + 1).value = val
                if q in heights:
                    ws.row_dimensions[i].height = heights[q]
                if dc and pr3_hdr and q == pr3_hdr:  # the T4T5 block's header gets the distance column
                    ws.cell(i, dc).value = CENSUS_DIST
                    ws.cell(i, dc)._style = copy.copy(ws.cell(i, dc - 1)._style)
                elif dc and q in pr3_dist:
                    put_dist(i, pr3_dist[q], dec[q]["x"]["cols"].get("cable_um", 0) + 1)
            elif it[0] == "new":
                d, (w, names) = it[1], it[2]
                for j in range(1, width + 1):
                    ws.cell(i, j).hyperlink = None
                    ws.cell(i, j).value = None
                w.row(i, d, names)
                if dc and "_dist" in d:
                    put_dist(i, d["_dist"], (names.index("cable_um") if "cable_um" in names else 0) + 1)
                # one-off highlight of the TARGET rows this run adds: column A and the status cell (David 2026-12-29:
                # "Not all 1599 new rows should be in purple. The top PR+3 cases that are T4/T5 should be"; the other
                # blocks' new rows are led by the pink priority marks of scripts/sheets/t4t5_priority.py)
                # (targets that moved in from another block too: David, "Why are there NEW PR+3 target cases that
                # aren't purple?")
                if A.get("new_fill") and tab == "PRg1toT4T5" and d.get("hop") == "PR+3":
                    for j in {1, names.index("status") + 1} if "status" in names else {1}:
                        ws.cell(i, j).fill = PatternFill("solid", fgColor=A["new_fill"])
                log.append(dict(tab=tab, row="", root=d["root_id_curr"], column="(row)", old="", new="added",
                                why="membership: now passes its block's rule"))
            elif it[0] == "title":
                src = snap[it[2]]
                for j, (v, st, hl) in enumerate(src, 1):
                    cc = ws.cell(i, j)
                    cc.hyperlink = None
                    cc.value, cc._style = (it[1] if j == 1 else None), copy.copy(st)
            else:  # blank
                for j in range(1, width + 1):
                    cc = ws.cell(i, j)
                    cc.hyperlink = None
                    cc.value = None
                    if blank_r:
                        cc._style = copy.copy(snap[blank_r][j - 1][1])
        for i in range(len(plan) + 1, last + 1):
            ws.row_dimensions[i].height = None
            for j in range(1, width + 1):
                cc = ws.cell(i, j)
                cc.hyperlink = None
                cc.value = None
                if blank_r:
                    cc._style = copy.copy(snap[blank_r][j - 1][1])
        if upd or n_removed or n_added or title_upd:
            changed_tabs.append(tab)
        print(f"{tab}: {sum(1 for q in upd if upd[q])} rows updated, {n_removed} removed, {n_added} added", flush=True)
    # PRg1toT4T5's top title says when its blocks were last recounted (David 2026-12-04: "refresh the date each
    # update"): '... both blocks recounted at every sheet update, last YYYY-MM-DD' -> today (UTC); this step is the
    # recount, so the date is true whenever it runs
    # the title sits on A2 since 2026-12-19, below one empty row (t4t5_sort keeps it): the first '>>>' cell of rows 1-5
    c = next((wb["PRg1toT4T5"].cell(r, 1) for r in range(1, 6) if "PRg1toT4T5" in wb.sheetnames
              and isinstance(wb["PRg1toT4T5"].cell(r, 1).value, str)
              and wb["PRg1toT4T5"].cell(r, 1).value.startswith(">>>")), None)
    if c is not None:
        today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        new = re.sub(r"\blast \d{4}-\d{2}-\d{2}\b", f"last {today}", c.value)
        if new != c.value:
            log.append(dict(tab="PRg1toT4T5", row=c.row, root="", column="title", old=c.value, new=new,
                            why="recount date"))
            c.value = new
            if "PRg1toT4T5" not in changed_tabs:
                changed_tabs.append("PRg1toT4T5")
    wb.save(out_path)
    pd.DataFrame(log).to_csv(fig(f"{utc_stamp()}_membership_changes_cells.tsv"), sep="\t", index=False)
    print(f"changed tabs: {' '.join(changed_tabs)}")
    print(f"full workbook {out_path}")


def main():
    book = sys.argv[1]
    do = "--apply" in sys.argv
    arg = lambda k: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else None  # noqa: E731
    A = analyze(book, census="--census-targets" in sys.argv, hold="--hold-target-inputs" in sys.argv,
                max_um=float(arg("--t4t5-2-max-um")) if arg("--t4t5-2-max-um") else None)
    A["new_fill"] = sys.argv[sys.argv.index("--new-fill") + 1] if "--new-fill" in sys.argv else ""
    if do:
        out = os.path.join(TMP, f"{utc_stamp()}_membership_full.xlsx")
        apply(A, out)
    report(A, applied=do)


if __name__ == "__main__":
    main()
