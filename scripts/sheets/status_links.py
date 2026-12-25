"""Reconstruction numbers + three Spelunker links (David 2026-12-22). Read-only: a sheet backup, a SeaTable snapshot
(scripts/sheets/seatable_fetch.py), the roster (team flag only; no names printed); CAVE: is_latest_roots in batches of
500 (5 s apart) and one get_latest_roots per stale root (15 s apart), only for the cells that go into a link.

numbers  distinct cells per status on every tracking tab of the sheet (statuses in the update's spelling, so review
         variants count as to_review, NEW-DUP as NEW; a cell on several rows takes its most advanced status:
         twigs_reviewed > proofread > adequate > checked > to_review > in progress > needs_extending > stopped > NEW > candidate >
         other > blank), per PRg1toT4T5 block, and SeaTable's optic-lobe superclasses by status.
path     PR group 1 photoreceptors -> PR+1 -> PR+2 -> the T4/T5 targets (PR+3), from the PR+3 rows' PR_root_id /
         hop1_root_id / hop2_root_id lists: every cell on a path, ANY status, one layer per step.
team     ol_intrinsic cells (SeaTable superclass) with status adequate, proofread, or twigs_reviewed, an optic-lobe team member as
         proofreader, on one side (--side, default R: SeaTable side; David 2026-12-22 "only include R side"); plus
         sheet cells SeaTable lacks whose sheet annotation says ol_intrinsic (right-side tabs only for R, i.e. not
         Mi1s_L); random sample of SAMPLE if more (layers 'N of M cells').
new      every sheet cell whose status is NEW, by tab (PRg1toT4T5 by block); random sample of SAMPLE if more.
Links go to TMP/<stamp>_<name>_ng.txt (+ _ids.tsv); short links: scripts/tools/ng_short_link.py.
Usage: status_links.py BOOK SEATABLE.tsv [--only=path,team,new] [--side=R|L|both] [--no-cave]"""
import collections
import datetime as dt
import importlib.util
import json
import os
import random
import re
import sys
import time

import numpy as np
import openpyxl
import pandas as pd

from faab import nglink
from faab.config import TMP
from faab.partners.sheet import cell_text

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opt = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[1:] if a.startswith("--"))
book, snap = args
use_cave = "no-cave" not in opt
ONLY = set(opt.get("only", "path,team,new").split(","))
SIDE = opt.get("side", "R")
SAMPLE, SEED = 115, 1  # this Mac's Spelunker loads ~115 cells (memory: big links)
ID18 = re.compile(r"^\d{18}$")
_spec = importlib.util.spec_from_file_location("ss", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                  "seatable_sync.py"))
SS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SS)
ORDER = ["twigs_reviewed", "proofread", "adequate", "checked", "to_review", "in progress", "needs_extending", "stopped",
         "NEW", "candidate", "other", "(blank)"]  # twigs_reviewed: after twig capture, the team's most complete (2026-12-24)
DONE = ["twigs_reviewed", "proofread", "adequate"]  # most advanced first
SKIP_TABS = {"SynBox", "SynCutouts", "TwigSub", "Users"}  # SynBox = SynCutouts renamed (2026-12-25 backup); TwigSub = David's twig capture run list
LEFT_TABS = {"Mi1s_L"}
stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dd%H%M%StUTC")


def words(t):
    out = set()
    for p in re.split(r"\s*[;,]\s*", str(t or "").strip()):
        if not p:
            continue
        w = SS.status_spelling(p)
        out.add(w if w in ORDER else ("NEW" if w.upper() in ("NEW", "NEW-DUP") else "other"))
    return out or {"(blank)"}


def best(ws_):
    return next(o for o in ORDER if o in ws_)


# ---------------------------------------------------------------- the sheet
wb = openpyxl.load_workbook(book, read_only=True)
rows = []
for ws in wb.worksheets:
    if ws.title in SKIP_TABS or re.search(r"_b\d{6}d?$", ws.title):
        continue
    hdr, block = None, ""
    for r, row in enumerate(ws.iter_rows(values_only=True), 1):
        sv = [cell_text(x) for x in row]
        if "root_id_curr" in sv or "root_id_orig" in sv:
            hdr = {n: j for j, n in enumerate(sv) if n}
            if ws.title == "PRg1toT4T5":
                block = ("T4T5-2" if "T4T5-1_root_id" in hdr else "T4T5-1" if "T4T5_root_id" in hdr else "path")
            continue
        if not hdr or "status" not in hdr:
            continue
        get = lambda n: sv[hdr[n]] if n in hdr and hdr[n] < len(sv) else ""  # noqa: E731
        cu, o = get("root_id_curr"), get("root_id_orig")
        root = cu if ID18.match(cu) else o
        if not ID18.match(root):
            continue
        hop = get("hop")
        rows.append(dict(tab=ws.title, block=(hop if ws.title == "PRg1toT4T5" and hop in ("PR+1", "PR+2", "PR+3")
                                              else block), root=root, status=words(get("status")),
                         proofreader=get("proofreader"), annotation=get("annotation"), hop=hop,
                         PR=get("PR_root_id"), h1=get("hop1_root_id"), h2=get("hop2_root_id")))
R = pd.DataFrame(rows)


def table(df, by):
    g = df.groupby(by + ["root"]).status.apply(lambda s: best(set().union(*s))).reset_index()
    t = pd.crosstab([g[b] for b in by], g.status).reindex(columns=[o for o in ORDER if o in set(g.status)], fill_value=0)
    t["cells"] = t.sum(axis=1)
    return t


allc = R.groupby("root").status.apply(lambda s: best(set().union(*s)))
print(f"SHEET {os.path.basename(book)}: distinct cells by status (a cell on several rows / tabs counted once, at its "
      "most advanced status)")
tot = allc.value_counts().reindex([o for o in ORDER if o in set(allc)]).to_frame("all tabs").T
tot["cells"] = tot.sum(axis=1)
print(tot.to_string())
print("\nper tab (a cell counted once per tab):")
print(table(R, ["tab"]).to_string())
print("\nPRg1toT4T5 per block:")
print(table(R[R.tab == "PRg1toT4T5"], ["block"]).to_string())

# ---------------------------------------------------------------- SeaTable
st = pd.read_csv(snap, sep="\t", dtype=str).fillna("")
OLSC = ["ol_intrinsic", "visual_projection", "visual_centrifugal", "ol_sensory", "ol_bilateral"]
o = st[st.superclass.isin(OLSC)]
print(f"\nSEATABLE {os.path.basename(snap)}: optic-lobe superclasses by status (rows)")
print(pd.crosstab(o.superclass, o.status.replace("", "(blank)")).to_string())

# ---------------------------------------------------------------- roster (team flag only)
roster = json.load(open(os.path.expanduser("~/.config/faab-ol-bot/people.json")))
look = {}
for key, v in roster.items():
    if isinstance(v, dict):
        team = "partly" if v.get("teamOL") == "partly" else "team" if v.get("teamOL") is True else "outside"
        for n in [key, v.get("name") or "", *(v.get("aliases") or [])]:
            if n and n != "?":
                look[n.strip().lower()] = team


def team_of(t):
    """'team' if any named proofreader is on the optic-lobe team, 'partly', 'blank' (nobody named), else 'other'"""
    names = {w.strip().strip("?").strip().lower() for w in re.split(r"[,;/&+]|\band\b", str(t or "")) if w.strip()}
    names.discard("")
    if not names:
        return "blank"
    k = {look.get(n, "unknown") for n in names}
    return "team" if "team" in k else "partly" if "partly" in k else "other"


# ---------------------------------------------------------------- CAVE: today's roots
cl = None


def today(ids):
    ids = list(dict.fromkeys(ids))
    now = {i: [i] for i in ids}
    if not use_cave or not ids:
        return now
    global cl
    if cl is None:
        from faab.clients.cave import client as cave_client
        cl = cave_client()
    ok = []
    for b in range(0, len(ids), 500):
        if b:
            time.sleep(5)
        ok += list(np.asarray(cl.chunkedgraph.is_latest_roots([int(i) for i in ids[b:b + 500]])).astype(bool))
    stale = [i for i, f in zip(ids, ok) if not f]
    print(f"   CAVE: {len(ids) - len(stale)} roots current, {len(stale)} changed since the backup")
    for i in stale:
        time.sleep(15)
        now[i] = [str(x) for x in np.atleast_1d(cl.chunkedgraph.get_latest_roots(int(i)))]
    return now


def write(name, spec):
    state = nglink.build(spec)
    url = nglink.to_url(state)
    out = os.path.join(TMP, f"{stamp}_{name}_ng.txt")
    open(out, "w").write(url + "\n")
    with open(out.replace("_ng.txt", "_ids.tsv"), "w") as f:
        f.write("root_id\tlayer\n")
        for L in spec["neurons"]:
            for i in L["ids"]:
                f.write(f"{i}\t{L['name']}\n")
    print(f"   {sum(len(L['ids']) for L in spec['neurons'])} cells, {len(url)} chars -> {out}")


RIGHT = dict(position=[7182, 17639, 4180], scale=16000)
OL_R = {"kind": "OL", "segments": ["21", "22", "23", "24"]}
OL_BOTH = {"kind": "OL", "segments": ["11", "12", "13", "14", "21", "22", "23", "24"]}

# ---------------------------------------------------------------- link 1: the paths
if "path" in ONLY:
    P3 = R[(R.tab == "PRg1toT4T5") & (R.hop == "PR+3")]
    ids_of = lambda col: [x for t in P3[col] for x in re.findall(r"\d{18}", t)]  # noqa: E731
    steps = [("PR group 1 photoreceptors", ids_of("PR"), "#D55E00"), ("PR+1", ids_of("h1"), "#56B4E9"),
             ("PR+2", ids_of("h2"), "#F0E442"), ("T4/T5 targets (PR+3)", list(P3.root), "#CC79A7")]
    seen = set()
    print("\nLINK 1 (paths from PR group 1 to the T4/T5 targets, any status):")
    now = today([i for _, ids, _ in steps for i in ids])
    layers = []
    for name, ids, col in steps:
        ids = [i for i in dict.fromkeys(ids) if i not in seen]
        seen |= set(ids)
        live = list(dict.fromkeys(x for i in ids for x in now[i]))
        layers.append({"name": f"{name}, {len(ids)} cells", "color": col, "ids": live})
        stt = collections.Counter(best(set().union(*R[R.root == i].status)) if (R.root == i).any() else "not on the sheet"
                                  for i in ids)
        print(f"   {name}: {len(ids)} cells; status {dict(stt)}")
    write("PRg1_paths_to_T4T5", dict(meshes=[OL_R], neurons=layers, layout="3d", compact=True,
                                     select=layers[0]["name"], **RIGHT))

# ---------------------------------------------------------------- link 2: team-done ol_intrinsic
if "team" in ONLY:
    print(f"\nLINK 2 (ol_intrinsic, adequate / proofread / twigs_reviewed, optic-lobe team proofreader, side {SIDE}):")
    oi = st[(st.superclass == "ol_intrinsic") & st.status.isin(DONE) & st.root_now.str.match(ID18)]
    oi = oi.assign(team=oi.proofreader.map(team_of))
    print("   SeaTable ol_intrinsic adequate / proofread rows by proofreader:", oi.team.value_counts().to_dict(),
          "| by side:", oi.side.value_counts().to_dict(), "| by status:", oi.status.value_counts().to_dict())
    if SIDE != "both":
        oi = oi[oi.side == SIDE]
    done = {}
    for _, r in oi[oi.team == "team"].iterrows():
        done.setdefault(r.root_now, r.status)
    in_st = set(st.root_now)
    sh = R[R.status.map(lambda s: bool(s & set(DONE)))]
    sh = sh[~sh.root.isin(in_st) & sh.annotation.str.contains("ol_intrinsic") & sh.proofreader.map(team_of).eq("team")]
    if SIDE == "R":
        sh = sh[~sh.tab.isin(LEFT_TABS)]
    elif SIDE == "L":
        sh = sh[sh.tab.isin(LEFT_TABS)]
    sheet_only = sh.groupby("root").status.apply(lambda s: next(d for d in DONE if d in set().union(*s)))
    print(f"   team-done in SeaTable {len(done)} cells; sheet-only (annotation ol_intrinsic, not in SeaTable by this "
          f"root) {len(sheet_only)}")
    pop = [(r, s, "SeaTable") for r, s in done.items()] + [(r, s, "sheet") for r, s in sheet_only.items() if r not in done]
    keep = pop if len(pop) <= SAMPLE else random.Random(SEED).sample(pop, SAMPLE)
    now = today([r for r, _, src in keep if src == "sheet"])
    layers = []
    for stt, col in (("adequate", "#0072B2"), ("proofread", "#E69F00"), ("twigs_reviewed", "#009E73")):
        allk = [p for p in pop if p[1] == stt]
        k = [p for p in keep if p[1] == stt]
        if k:
            ids = list(dict.fromkeys(x for r, _, src in k for x in (now[r] if src == "sheet" else [r])))
            nm = f"{stt}, {len(k)} of {len(allk)} cells" if len(pop) > SAMPLE else f"{stt}, {len(k)} cells"
            side = {"R": "right ", "L": "left "}.get(SIDE, "")
            layers.append({"name": f"{side}optic lobe intrinsic, {nm}", "color": col, "ids": ids})
            print(f"   layer {nm}")
    where = dict(meshes=[OL_R], **RIGHT) if SIDE == "R" else dict(meshes=[OL_BOTH])
    write(f"OL_team_done_ol_intrinsic_{SIDE}" + (f"_sample{SAMPLE}" if len(pop) > SAMPLE else ""),
          dict(neurons=layers, layout="3d", compact=True, select=layers[0]["name"], **where))

# ---------------------------------------------------------------- link 3: NEW
if "new" in ONLY:
    print("\nLINK 3 (sheet cells with status NEW):")
    cur = R.groupby("root").status.apply(lambda s: best(set().union(*s)))
    newc = set(cur[cur == "NEW"].index)
    grp = {}
    for _, r in R[R.root.isin(newc)].iterrows():
        grp.setdefault(r.root, f"{r.tab} {r.block}".strip() if r.tab == "PRg1toT4T5" else r.tab)
    print("   NEW cells by tab / block (first row):", collections.Counter(grp.values()).most_common())
    popn = list(grp)
    keep = set(popn if len(popn) <= SAMPLE else random.Random(SEED).sample(popn, SAMPLE))
    now = today([r for r in popn if r in keep])
    cols = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#999999"]
    layers = []
    for (g, n), col in zip(collections.Counter(grp.values()).most_common(), cols):
        k = [r for r in popn if grp[r] == g and r in keep]
        if k:
            ids = list(dict.fromkeys(x for r in k for x in now[r]))
            nm = f"{g}, {len(k)} of {n} cells" if len(popn) > SAMPLE else f"{g}, {n} cells"
            layers.append({"name": f"NEW: {nm}", "color": col, "ids": ids})
            print(f"   layer NEW: {nm}")
    write("sheet_NEW" + (f"_sample{SAMPLE}" if len(popn) > SAMPLE else ""),
          dict(meshes=[OL_BOTH], neurons=layers, layout="3d", compact=True, select=layers[0]["name"]))
