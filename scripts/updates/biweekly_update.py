"""The two-week progress update of the optic lobe team (David 2026-12-25: "an every-two-weeks update run that builds a
small slide deck including outputs metrics for the last 2 weeks (number of cells proofread to 'adequate' or
'proofread' state... etc) with nice neuroglancer images"; same day: not only the PR group 1 cases, "slightly more
general ... particular for the 'pathway so far' cases", and "maybe completeness should be number of merge/split edits
that are not twig capture"). Nothing here names a person: proofreaders appear by the initials they type on the sheet,
CAVE users by the roster's initials.

  metrics BOOK.xlsx [--since YYYY-MM-DD] [--until YYYY-MM-DD] [--baseline OLD_BOOK.xlsx | --state OLD_state.tsv]
        counts for the window (default: the 14 days up to today) from the sheet's tracking tabs, the newest SeaTable
        snapshot and the local synapse copy (CAVE only to follow a few old ids forward):
          done        cells with status adequate / twigs_reviewed / proofread (one cell = one root_id_curr, its best
                      status over its rows); new in the window = done now and not done in the baseline (an older
                      workbook or the state file of the last run), else done with a pr_date in the window
          T4 / T5     the T4T5s tab by putative type and confidence
          inputs      for ALL proofread T4 cells, and for all proofread T5 cells: the cells that make >= 3 synapses
                      onto one of them, by kind (Mi-like, Tm-like, lamina cells, ... from the annotation or the
                      SeaTable label), each with its total, its proofread count and what is new in the window; the
                      ones on neither the sheet nor SeaTable ('not listed') split into whole cells and small pieces
                      (cell-sized = at least the output synapses of the smallest 5% of the proofread partners);
                      and the share of the input synapses that comes from proofread cells. The PR group 1 targets
                      are reported as a subset (partners have been listed for the home column only).
          pathways    ON = proofread photoreceptors -> proofread lamina cells -> proofread medulla cells -> proofread
                      T4 cells, every step >= 3 synapses; OFF = the same onto T5 cells. 'chain' = per step the
                      proofread cells (new in the window; Mi-like / Tm-like / other for the medulla step) and the
                      listed cells still to proofread (not started / in work): the deck's diagram
          proofreaders  top initials by cells proofread and by cells checked in the window
        -> figures/updates/<stamp>_biweekly_metrics.json, _scenes.json (cells per picture), _state.tsv (cell, status:
           the baseline of the next run)
  edits METRICS.json
        'completeness' per person = merge and split edits in the window that are NOT twig capture. Twig capture =
        an edit whose operation id the CAVE table twig_capture_decisions lists (op=... in tag2; since 2026-12-27;
        one table query); only if that table cannot be read, the older guess: a
        machine-paced run (>= TWIG_RUN merges by one person, each within TWIG_GAP s) on a cell of the TwigSub list. CAVE
        read-only: creation times of the tracked roots (2,000 per call), then the change log of every root made in
        the window (10 roots per call, 5 s apart, kept in figures/updates/biweekly_ops.parquet). Adds 'edits' to the
        metrics file, with 'ranking': everyone on the roster by edits made by hand (edits, merges, splits, cells).
  links SCENES.json [--scale N] [--side-scale N] [--only SCENE ... [--keep LINKS.json]]
        one Spelunker link per scene, framed for screenshots (at most MAX_CELLS cells, a seeded random sample beyond
        that; axis lines off, no side panel). Scenes with view 'side' (the pathways, and the new cells one kind per
        picture) are seen from the side of the optic lobe: view direction orthogonal to the neuropils' long axis,
        lamina on top (side_view). A per-kind picture is cropped to its cells (frame_on: the cells' synapse positions
        in the local synapse snapshot, which pulls new checkpoints first) when they fill less than the lobe view.
        Every picture draws the neuropils in light grey with outlines (PIC_MESH). CAVE read-only: one is_latest_roots call,
        get_latest_roots for stale ids (15 s apart), one state upload per scene. -> <stamp>_biweekly_links.json
  crop SHOTS.json LINKS.json OUT_DIR
        the screenshots (SHOTS.json: scene -> file) cut to the 3D view at the slides' picture shapes -> OUT_DIR/<scene>.jpg
  deck METRICS.json LINKS.json IMAGES.json OUT_DIR
        the files of a Slides deck (project/deck.json, deck.css, slides/*.html) from the numbers, the links and the
        uploaded pictures' addresses (IMAGES.json: scene -> address)
"""
import argparse
import collections
import datetime
import glob
import html
import json
import os
import re
import time
import zlib

import numpy as np
import openpyxl
import pandas as pd

from faab.config import fig
from faab.partners.sheet import cell_text as s, scan_book, utc_stamp

DONE = ("adequate", "twigs_reviewed", "proofread")
NOT_STARTED = ("", "new", "new-dup", "candidate")
STOPPED = ("stopped", "merge_error", "missing soma")
RANK = {"checked": 0, "twigs_reviewed": 1, "proofread": 1, "complete": 2, "adequate": 2, "review": 3, "to_review": 3, "in progress": 4,
        "needs_extending": 5, "incomplete": 5, "missing soma": 6, "stopped": 7, "new": 8, "candidate": 8, "": 9}
TABS = ("PRg1toT4T5", "PRs", "PRg1hop1", "PRg1hop2", "PRg2hop1", "LMCs", "T4T5s", "T2T3s")
ID = re.compile(r"\d{18}")
MAX_CELLS = 110          # what the 4 GB graphics card of David's Mac loads in full (memory: ~115)
TWIG_RUN, TWIG_GAP = 8, 3.0
TWIG_WINDOW = 120.0      # s: a merge this close to an accepted twig capture decision on the same cell is twig capture
OKABE = {"blue": "#0072B2", "sky": "#56B4E9", "green": "#009E73", "orange": "#E69F00", "vermilion": "#D55E00", "purple": "#CC79A7",
         "yellow": "#F0E442", "grey": "#999999"}
GROUPS = ["Mi-like", "Tm-like", "lamina cells", "T4 / T5", "photoreceptors", "other typed", "unknown", "not yet tracked"]
COLOR = {"Mi-like": OKABE["blue"], "Tm-like": OKABE["orange"], "lamina cells": OKABE["sky"], "T4 / T5": OKABE["vermilion"],
         "photoreceptors": OKABE["yellow"], "other typed": OKABE["green"], "unknown": OKABE["grey"], "not yet tracked": OKABE["grey"],
         "T4": OKABE["vermilion"], "T5": OKABE["purple"], "medulla cells": OKABE["green"]}
VOXNM = np.array([16.0, 16.0, 45.0])
SLUG = {"Mi-like": "mi", "Tm-like": "tm", "lamina cells": "lamina", "T4 / T5": "t4t5", "photoreceptors": "pr", "other typed": "other",
        "unknown": "untyped", "not yet tracked": "unlisted"}
NICE = {"unknown": "not yet typed", "other typed": "other typed cells", "T4 / T5": "T4 or T5 cells"}
SIDE_SCALE = 17000       # projection scale of the side view: the lamina to the lobula plate, with room for the photoreceptor axons
SIDE_DROP = 25000.0      # nm: how far below the neuropils' middle the side view is centered
SHOT, TILE = (880, 600), (296, 266)  # picture shapes on the slides (px): one picture beside a table; one small picture per kind
FRAME_PAD = (0.15, 12000.0)  # room around the cells a per-kind picture is cropped to: a share of their extent + nm, per side
FRAME_MIN = 3500         # the closest a per-kind picture zooms in (projection scale; the view is ~56 um high)
PIC_MESH = (0.50, 3.5, "#D0D4DC")  # neuropil meshes in every picture: opacity, outline sharpness (lower = broader), one light grey
#                          (the links' default, 0.03 in the scene's dark colors with no outline, hardly shows on black)


def side_view(side="R"):
    """(quaternion [x, y, z, w], center in voxels, (width, height) of the neuropils in um) of a view from the side of
    one optic lobe (David 2026-12-25: "a better view that is orthogonal to the long axes of the neuropils").

    The lamina, medulla, lobula and lobula plate are all long along one shared direction (within ~12 degrees), and the
    anterior view looks almost down it (32 degrees off), which stacks the columns on top of each other. Here the view
    direction is orthogonal to that long axis and to the lamina -> lobula direction: the picture has the long axis
    across and the pathway running down, lamina on top. From the neuropil meshes (faab.ol_meshes; HTTP once, no CAVE).
    In neuroglancer the quaternion turns the screen's right / down / into-the-screen into data directions (in nm)."""
    from faab import ol_meshes
    V = {n: ol_meshes.mesh(f"{n}_{side}")[0] for n in ("LA", "ME", "LO", "LOP")}
    S = np.zeros((3, 3))
    for v in V.values():
        w, U = np.linalg.eigh(np.cov((v - v.mean(0)).T))
        S += w[-1] * np.outer(U[:, -1], U[:, -1])
    long_ = np.linalg.eigh(S)[1][:, -1]
    path = (V["LO"].mean(0) + V["LOP"].mean(0)) / 2 - V["LA"].mean(0)
    down = path - (path @ long_) * long_
    down /= np.linalg.norm(down)
    right = long_
    if np.cross(right, down)[0] * (1 if side == "R" else -1) < 0:  # look from outside the lobe toward the midline
        right = -right
    R = np.array([right, down, np.cross(right, down)]).T
    qw = np.sqrt(max(0.0, 1 + np.trace(R))) / 2
    if qw > 1e-6:
        q = [(R[2, 1] - R[1, 2]) / (4 * qw), (R[0, 2] - R[2, 0]) / (4 * qw), (R[1, 0] - R[0, 1]) / (4 * qw), qw]
    else:  # a half turn: the axis is the eigenvector of R with eigenvalue 1
        ax = np.linalg.eigh((R + R.T) / 2)[1][:, -1]
        q = [ax[0], ax[1], ax[2], 0.0]
    allv = np.vstack(list(V.values()))
    a, b = allv @ right, allv @ down
    # the middle of the neuropils, moved SIDE_DROP down the picture: the T4 / T5 cell bodies lie below the lobula plate
    mid = right * (a.min() + a.max()) / 2 + down * ((b.min() + b.max()) / 2 + SIDE_DROP) + np.cross(right, down) * np.median(allv @ np.cross(right, down))
    return ([round(float(x), 5) for x in q], (mid / VOXNM).round(0).tolist(), (float(np.ptp(a)) / 1000, float(np.ptp(b)) / 1000),
            np.array([right, down, np.cross(right, down)]))


def frame_on(ids, axes, snap, shape=TILE):
    """(center in voxels, projection scale, cells with synapses) of a side view cropped to some cells (David
    2026-12-27: the per-kind pictures were "not cropped to the added cells"), or None when too few of them have
    synapses in the local synapse snapshot (ids edited after its newest checkpoint have none there).

    The box is the middle 98% of the cells' synapse positions along the picture's right and down directions, plus
    FRAME_PAD (cell bodies and bare fibers lie outside the synapses). The crop of a screenshot shows about 0.9 of the
    view's height, and a view is about projectionScale x 16 nm high."""
    q = [int(i) for i in ids]
    P, have = [], set()
    for side in ("pre", "post"):
        s = snap.synapses(**{side: q}, positions=True)
        if len(s):
            P.append(s[[f"{side}_x", f"{side}_y", f"{side}_z"]].to_numpy(float) * VOXNM)
            have |= set(s[f"{side}_root"].astype(str))
    if len(have) < max(1, len(q) // 2):
        return None
    P = np.vstack(P) @ axes.T  # along the picture's right, down, and into-the-picture directions (nm)
    lo, hi = np.percentile(P[:, :2], 1, axis=0), np.percentile(P[:, :2], 99, axis=0)
    size = (hi - lo) * (1 + 2 * FRAME_PAD[0]) + 2 * FRAME_PAD[1]
    mid = np.r_[(lo + hi) / 2, np.median(P[:, 2])] @ axes
    scale = max(size[1], size[0] * shape[1] / shape[0]) / (0.9 * 16.0)
    return (mid / VOXNM).round(0).tolist(), int(round(scale, -2)), len(have)


def ids_in(text):
    return ID.findall(s(text))


def group_of(annotation, tabs=()):
    """the kind of a tracked cell, from its annotation text (SeaTable label or what a person typed) and its tabs"""
    a = s(annotation)
    if re.search(r"(?<![A-Za-z])T[45](?![0-9A-Za-z-])", a) or re.search(r"(?<![A-Za-z])T[45][a-d]\b", a):
        return "T4 / T5"
    if "PRs" in tabs or re.search(r"(?<![A-Za-z])R[1-8](?![0-9])|R1-R6|R7|R8|photorec|OLSN|ol_sensory", a):
        return "photoreceptors"
    if re.search(r"(?<![A-Za-z])L[1-5](?![0-9A-Za-z])|LMC", a):
        return "lamina cells"
    if re.search(r"(?<![A-Za-z])Mi(?![a-z])", a):
        return "Mi-like"
    if re.search(r"(?<![A-Za-z])T[mM](?![a-z])|TmY", a):
        return "Tm-like"
    rest = [p.strip() for p in re.split(r"[/;,]", a) if p.strip()]
    rest = [p for p in rest if p.lower() not in ("ol_intrinsic", "visual", "visual_projection", "visual_centrifugal")]
    return "other typed" if rest else "unknown"


def people(text):
    return [p for p in (x.strip() for x in re.split(r"[;,/&]", s(text))) if re.fullmatch(r"[A-Za-z]{2,4}", p)]


def cells_of(book):
    """{cell: dict(status, pr_date, chk_date, proofreaders, checkers, tabs, annotation, orig, xyz)} over the tracking
    tabs, and the scanned rows"""
    wb = openpyxl.load_workbook(book)
    rows = [x for x in scan_book(wb) if x["tab"] in TABS]
    C = {}
    for x in rows:
        v = x["values"]
        cell = s(v.get("root_id_curr")) or s(v.get("root_id_orig"))
        if not ID.fullmatch(cell):
            continue
        st = s(v.get("status")).lower()
        e = C.setdefault(cell, dict(status="", pr_date=None, chk_date=None, proofreaders=set(), checkers=set(), tabs=[], annotation="",
                                    orig=set(), xyz=None))
        if RANK.get(st, 8) < RANK.get(e["status"], 9):
            e["status"] = st
        for k in ("pr_date", "chk_date"):
            d = v.get(k)
            if isinstance(d, datetime.datetime) and (e[k] is None or d > e[k]):
                e[k] = d
        e["proofreaders"] |= set(people(v.get("proofreader")))
        e["checkers"] |= set(people(v.get("checker")))
        if x["tab"] not in e["tabs"]:
            e["tabs"].append(x["tab"])
        a = s(v.get("annotation")) or s(v.get("putative_type")) or s(v.get("class"))
        if len(a) > len(e["annotation"]):
            e["annotation"] = a
        if ID.fullmatch(s(v.get("root_id_orig"))):
            e["orig"].add(s(v.get("root_id_orig")))
        p = re.findall(r"-?\d+(?:\.\d+)?", s(v.get("xyz")))
        if e["xyz"] is None and len(p) == 3:
            e["xyz"] = [float(q) for q in p]
    return C, rows, wb


def cmd_metrics(a):
    stamp = utc_stamp()
    until = datetime.datetime.strptime(a.until, "%Y-%m-%d") if a.until else datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    since = datetime.datetime.strptime(a.since, "%Y-%m-%d") if a.since else until - datetime.timedelta(days=14)
    day = lambda d: d.strftime("%Y-%m-%d")  # noqa: E731
    C, rows, wb = cells_of(a.book)
    done = {c for c, e in C.items() if e["status"] in DONE}
    # ---- SeaTable: cells that are not on the sheet still count as tracked (and as done, by their status there)
    f = sorted(glob.glob(fig("*_seatable_aedes_main.tsv")))[-1]
    ST = pd.read_csv(f, sep="\t", dtype=str).fillna("")
    ST = ST[ST.root_now.str.fullmatch(r"\d{18}")].drop_duplicates("root_now").set_index("root_now")
    st_label = {r: " / ".join(v for v in (ST.at[r, c] for c in ("superclass", "class", "subclass", "type")) if v) for r in ST.index}
    st_done = {r for r in ST.index if ST.at[r, "status"].lower() in DONE}
    is_done = lambda c: c in done or (c not in C and c in st_done)  # noqa: E731
    tracked = lambda c: c in C or c in ST.index  # noqa: E731

    def state(c):
        """done / not listed (on neither the sheet nor SeaTable) / not started / in work / stopped"""
        if is_done(c):
            return "done"
        if not tracked(c):
            return "not listed"
        st = C[c]["status"] if c in C else ST.at[c, "status"].lower()
        return "not started" if st in NOT_STARTED else "stopped" if st in STOPPED else "in work"

    def grp(c):
        if c in C:
            g = group_of(C[c]["annotation"], C[c]["tabs"])
            return group_of(st_label.get(c, ""), C[c]["tabs"]) if g == "unknown" and c in st_label else g
        return group_of(st_label[c]) if c in ST.index else "not yet tracked"

    # ---- what is new in the window
    base, how = None, ""
    if a.baseline:
        B, _, _ = cells_of(a.baseline)
        base = {c: e["status"] for c, e in B.items()}
        base.update({o: e["status"] for c, e in B.items() for o in e["orig"]})
        how = f"against the workbook {os.path.basename(a.baseline)[:19]}"
    elif a.state:
        t = pd.read_csv(a.state, sep="\t", dtype=str).fillna("")
        base = dict(zip(t.cell, t.status))
        how = f"against the state of the last run ({os.path.basename(a.state)[:19]})"
    in_window = {c for c in done if C[c]["pr_date"] is not None and since <= C[c]["pr_date"] <= until + datetime.timedelta(days=1)}
    if base is not None:
        was = lambda c, w: any(base.get(k, "") in w for k in {c} | C[c]["orig"])  # noqa: E731
        new_done = {c for c in done if not was(c, DONE) and not (C[c]["pr_date"] is not None and C[c]["pr_date"] < since)}
        new_twigs = {c for c in done if C[c]["status"] == "twigs_reviewed" and not was(c, ("twigs_reviewed",))}
    else:
        new_done, new_twigs, how = in_window, set(), "by pr_date in the window (no baseline)"
    M = dict(stamp=stamp, book=os.path.abspath(a.book), seatable=os.path.basename(f), since=day(since), until=day(until), new_how=how,
             cells_tracked=len(C), done_now=len(done), done_new=len(new_done), done_new_by_pr_date=len(in_window),
             twigs_now=sum(C[c]["status"] == "twigs_reviewed" for c in done), twigs_new=len(new_twigs),
             in_progress_now=sum(e["status"] == "in progress" for e in C.values()),
             to_review_now=sum(e["status"] in ("to_review", "review") for e in C.values()))
    # ---- T4 / T5: the census tab, and the proofread ones
    census = collections.defaultdict(collections.Counter)
    T = {"T4": set(), "T5": set()}
    for x in rows:
        v = x["values"]
        c = s(v.get("root_id_curr"))
        if x["tab"] == "T4T5s" and s(v.get("putative_type")) in T:
            k = s(v.get("putative_type"))
            census[k][s(v.get("confidence")).lower() or "?"] += 1
            census[k]["all"] += 1
            if c in done:
                T[k].add(c)
        if x["tab"] == "PRg1toT4T5" and s(v.get("hop")) == "PR+3" and c in done:
            ann = s(v.get("annotation"))
            k = "T4" if re.search(r"\bT4", ann) else "T5" if re.search(r"\bT5", ann) else ""
            if k:
                T[k].add(c)
    home = {k: {s(x["values"].get("root_id_curr")) for x in rows if x["tab"] == "PRg1toT4T5" and s(x["values"].get("hop")) == "PR+3"} & T[k] for k in T}
    for k in T:
        census[k]["done"] = len(T[k])
        census[k]["done_new"] = len(T[k] & new_done)
    M["t4t5_census"] = {k: dict(v) for k, v in census.items()}
    # ---- inputs and pathways from the local synapse copy
    from faab import synsnap
    snap = synsnap.Snapshot(log=lambda *_: None)
    tag = snap.at("latest")

    def strong_inputs(cells):
        """(pairs with >= 3 synapses [pre, post, n], all synapses onto the cells [pre, post])"""
        I = snap.synapses(post=[int(c) for c in cells], when=tag)
        I = I[I.pre_root != I.post_root]
        I = pd.DataFrame(dict(pre=I.pre_root.astype(str).to_numpy(), post=I.post_root.astype(str).to_numpy()))
        n = I.groupby(["pre", "post"]).size().rename("n").reset_index()
        return n[n.n >= 3], I

    def outputs_of(ids):
        """{cell: its output synapses in the whole data set}: how big a piece is"""
        if not ids:
            return {}
        O = snap.synapses(pre=[int(c) for c in ids], when=tag)
        n = O.groupby(O.pre_root.astype(str)).size()
        return {c: int(n.get(c, 0)) for c in ids}

    def stage(name, cells, **more):
        """one step of a chain: its proofread cells (and how many are new), and the listed ones still to proofread"""
        cells = sorted(set(cells))
        st = collections.Counter(state(c) for c in cells)
        d = [c for c in cells if is_done(c)]
        return dict(stage=name, done=len(d), new=len(set(d) & new_done), not_started=st["not started"], in_work=st["in work"],
                    stopped=st["stopped"], not_listed=st["not listed"], **more)

    M["inputs"], M["pathway"], M["chain"], scenes = {}, {}, {}, {}
    for k, name in (("T4", "ON"), ("T5", "OFF")):
        P, I = strong_inputs(T[k])
        pre = sorted(set(P.pre))
        g = {c: grp(c) for c in pre}
        by = collections.Counter(g.values())
        by_done = collections.Counter(g[c] for c in pre if is_done(c))
        by_new = collections.Counter(g[c] for c in pre if c in new_done)
        by_wait = collections.Counter(g[c] for c in pre if state(c) in ("not started", "in work"))
        hp = P[P.post.isin(home[k])]
        # the partners that are on neither the sheet nor SeaTable: whole cells nobody listed yet, or small pieces?
        # 'cell-sized' = at least as many output synapses as the smallest 5% of the proofread partners
        size = outputs_of([c for c in pre if is_done(c) or not tracked(c)])
        mark = float(np.percentile([size[c] for c in pre if is_done(c)], 5)) if any(is_done(c) for c in pre) else 0.0
        un = [c for c in pre if not tracked(c)]
        big = {c for c in un if size[c] >= mark}
        on_T = P.groupby("pre").n.sum()
        M["inputs"][k] = dict(cells_of_kind=len(T[k]), partners=len(pre), partners_done=sum(is_done(c) for c in pre),
                              partners_new=len(set(pre) & new_done), by_group=dict(by), done_by_group=dict(by_done),
                              new_by_group=dict(by_new), waiting_by_group=dict(by_wait),
                              not_listed=dict(cell_sized=len(big), small=len(un) - len(big), size_mark=round(mark),
                                              synapses_cell_sized=int(on_T.reindex(sorted(big)).sum()),
                                              synapses_small=int(on_T.reindex(sorted(set(un) - big)).sum())),
                              synapses=int(len(I)), synapses_from_done=int(I.pre.map(is_done).sum()),
                              synapses_from_tracked=int(I.pre.map(tracked).sum()), synapses_strong=int(P.n.sum()), checkpoint=tag,
                              home=dict(targets=len(home[k]), partners=int(hp.pre.nunique()), partners_done=int(sum(is_done(c) for c in set(hp.pre)))))
        # the pathway: proofread cells only, >= 3 synapses at every step
        med_all = [c for c in pre if g[c] not in ("T4 / T5", "lamina cells", "photoreceptors")]
        med = [c for c in pre if is_done(c) and g[c] in ("Mi-like", "Tm-like", "other typed", "unknown")]
        lam_direct = [c for c in pre if g[c] == "lamina cells"]
        P2, _ = strong_inputs(med) if med else (pd.DataFrame(columns=["pre", "post", "n"]), None)
        lam_all = sorted({c for c in set(P2.pre) if tracked(c) and grp(c) == "lamina cells"} | set(lam_direct))
        lam = [c for c in lam_all if is_done(c)]
        P3, _ = strong_inputs(lam) if lam else (pd.DataFrame(columns=["pre", "post", "n"]), None)
        prs_all = sorted({c for c in set(P3.pre) if tracked(c) and grp(c) == "photoreceptors"})
        prs = [c for c in prs_all if is_done(c)]
        M["pathway"][name] = {"photoreceptors": len(prs), "lamina cells": len(lam), "medulla cells": len(med), f"{k} cells": len(T[k])}
        kinds = collections.Counter("Mi-like" if g[c] == "Mi-like" else "Tm-like" if g[c] == "Tm-like" else "other" for c in med)
        # every step: the cells that make >= 3 synapses onto a proofread cell of the next step (kind from the labels,
        # so the lamina and photoreceptor steps count listed cells only)
        M["chain"][name] = [stage("photoreceptors", prs_all), stage("lamina cells", lam_all),
                            stage("medulla cells", med_all, kinds=dict(kinds), not_listed_cell_sized=len(big & set(med_all))),
                            dict(stage=f"{k} cells", done=len(T[k]), new=len(T[k] & new_done), candidates=int(census[k]["all"]))]
        lay = lambda nm, ids, col: dict(name=nm, color=col, ids=sorted(ids))  # noqa: E731
        scenes[f"inputs_{k}"] = dict(title=f"Proofread cells presynaptic to the {k} cells", layers=[lay(f"{k} cells", T[k], COLOR[k])] + [
            lay(n, [c for c in pre if is_done(c) and g[c] == n], COLOR[n]) for n in GROUPS if n not in ("T4 / T5", "not yet tracked")
            and any(is_done(c) and g[c] == n for c in pre)])
        scenes[f"pathway_{name}"] = dict(title=f"{name} pathway so far", view="side", layers=[
            lay("photoreceptors", prs, COLOR["photoreceptors"]), lay("lamina cells", lam, COLOR["lamina cells"]),
            lay("medulla cells", med, COLOR["medulla cells"]), lay(f"{k} cells", T[k], COLOR[k])])
    # ---- scenes: what is new, and the T4 / T5 we have
    newc = collections.defaultdict(list)
    for c in sorted(new_done):
        newc[grp(c)].append(c)
    scenes["new_done"] = dict(title="Cells proofread in these two weeks", layers=[dict(name=k, color=COLOR[k], ids=newc[k]) for k in GROUPS if newc[k]])
    scenes["t4t5_done"] = dict(title="Proofread T4 and T5 cells", layers=[dict(name=k, color=COLOR[k], ids=sorted(T[k])) for k in ("T4", "T5")])
    for k in GROUPS:  # the new cells again, one picture per kind (David 2026-12-25: "separate images showing the different categories")
        if newc[k]:
            scenes[f"new_{SLUG[k]}"] = dict(title=f"Proofread in these two weeks: {NICE.get(k, k)}", view="side", kind=k,
                                            layers=[dict(name=k, color=COLOR[k], ids=newc[k])])
    M["new_done_groups"] = {k: len(v) for k, v in newc.items() if v}
    # where each cell is, for framing the pictures (voxels; sheet xyz, else SeaTable's point)
    xyz = {}
    for sc in scenes.values():
        for l in sc["layers"]:
            for c in l["ids"]:
                if c in C and C[c]["xyz"]:
                    xyz[c] = C[c]["xyz"]
                elif c in ST.index:
                    p = re.findall(r"-?\d+(?:\.\d+)?", ST.at[c, "point_xyz"])
                    if len(p) == 3:
                        xyz[c] = [float(q) for q in p]
        pts = np.array([xyz[c] for l in sc["layers"] for c in l["ids"] if c in xyz])
        if len(pts):
            sc["center"] = np.median(pts, axis=0).round(0).tolist()
            sc["extent_um"] = float(np.percentile(np.linalg.norm((pts - np.median(pts, axis=0)) * VOXNM / 1000.0, axis=1), 95))
    # ---- proofreaders (initials as typed on the sheet)
    pr, ck = collections.Counter(), collections.Counter()
    for c in new_done:
        for p in C[c]["proofreaders"]:
            pr[p] += 1
    for c, e in C.items():
        if e["chk_date"] is not None and since <= e["chk_date"] <= until + datetime.timedelta(days=1):
            for p in e["checkers"]:
                ck[p] += 1
    M["proofreaders_top"], M["checkers_top"], M["people_active"] = pr.most_common(5), ck.most_common(5), len(pr)
    if a.edits_from:  # a rerun on the same workbook and window: keep the edit counts instead of asking CAVE again
        old = json.load(open(a.edits_from))
        if (old.get("book"), old.get("since"), old.get("until")) != (M["book"], M["since"], M["until"]):
            raise SystemExit("--edits-from: that metrics file is of another workbook or window; run the edits command instead")
        M["edits"] = old["edits"]
    out = fig(f"{stamp}_biweekly_metrics.json")
    json.dump(M, open(out, "w"), indent=1)
    json.dump(scenes, open(out.replace("_metrics.json", "_scenes.json"), "w"), indent=1)
    pd.DataFrame([dict(cell=c, status=e["status"]) for c, e in sorted(C.items())]).to_csv(out.replace("_metrics.json", "_state.tsv"), sep="\t", index=False)
    print(json.dumps({k: v for k, v in M.items() if k not in ("proofreaders_top", "checkers_top", "edits")}, indent=1))
    print("top proofreaders / checkers: counted, in the metrics file (initials are not printed)")
    print("scenes:", {k: (sum(len(l["ids"]) for l in v["layers"]), round(v.get("extent_um", 0))) for k, v in scenes.items()})
    print("written", out)


def twig_by_record(c, W):
    """per edit of W: is it a twig capture edit by the record? The CAVE table twig_capture_decisions writes op=<operation
    id> into tag2 of every executed decision, so an edit is twig capture exactly when its operation id is listed there.
    Read-only, ONE table query. (2026-12-27, window 12-11 to 12-25: 1,619 edits by id = 1,618 merges + 1 split; the
    older rule below, an accepted decision on the same cell within 2 minutes, had given 1,619 merges.) Falls back to
    that rule when the table carries no operation ids."""
    D = c.materialize.query_table("twig_capture_decisions", limit=500000)
    ops = set(D.tag2.astype(str).str.extract(r"op=(\d+)")[0].dropna().astype("int64"))
    if not ops:
        return twig_by_record_window(c, W, D=D)
    return W.operation_id.astype("int64").isin(ops).to_numpy()


def twig_by_record_window(c, W, window_s=TWIG_WINDOW, D=None):
    """per edit of W (root, when, is_merge): is it a twig capture merge by the record? = a merge with an accepted
    decision (tag 'merge') of the CAVE table twig_capture_decisions on the same cell (today's roots) within window_s
    seconds. Read-only: one table query, one get_roots for the decisions' points, is_latest_roots for the cells,
    get_latest_roots for the edited ones (15 s apart)."""
    if D is None:
        D = c.materialize.query_table("twig_capture_decisions", limit=500000)
    D = D[D.tag.astype(str) == "merge"]
    when = pd.to_datetime(D.created, utc=True).astype("int64").to_numpy()
    time.sleep(5)
    roots = sorted({int(r) for r in W.root})
    ok = np.asarray(c.chunkedgraph.is_latest_roots(roots)).astype(bool)
    now = {}
    for r, f in zip(roots, ok):
        if f:
            now[r] = (r,)
        else:
            time.sleep(15)
            now[r] = tuple(int(x) for x in np.atleast_1d(c.chunkedgraph.get_latest_roots(r)))
    time.sleep(15)
    cell = np.asarray(c.chunkedgraph.get_roots(D.pt_supervoxel_id.astype(np.int64).to_numpy())).astype(np.int64)
    by = {k: np.sort(when[cell == k]) for k in np.unique(cell)}
    out = np.zeros(len(W), bool)
    for i, (r, t, m) in enumerate(zip(W.root, W.when.astype("int64").to_numpy(), W.is_merge)):
        if not m:
            continue
        for k in now[int(r)]:
            a_ = by.get(k)
            if a_ is None:
                continue
            j = np.searchsorted(a_, t)
            near = min(abs(a_[j - 1] - t) if j > 0 else np.inf, abs(a_[j] - t) if j < len(a_) else np.inf)
            if near <= window_s * 1e9:
                out[i] = True
                break
    return out


def cmd_edits(a):
    """merge / split edits in the window that are not twig capture, per person (CAVE read-only)"""
    from faab.clients.cave import client as cave_client
    from faab.partners import people as PE
    M = json.load(open(a.metrics))
    since = datetime.datetime.strptime(M["since"], "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
    until = datetime.datetime.strptime(M["until"], "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc) + datetime.timedelta(days=1)
    C, _, _ = cells_of(M["book"])
    roots = sorted(C)
    c = cave_client()
    made = {}
    for k in range(0, len(roots), 2000):
        part = roots[k:k + 2000]
        time.sleep(5)
        ts = c.chunkedgraph.get_root_timestamps([int(r) for r in part])
        made.update(dict(zip(part, ts)))
    edited = [r for r in roots if made[r] is not None and made[r] >= since]
    path = fig("biweekly_ops.parquet")
    old = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=["root", "operation_id", "when", "user_id", "is_merge"])
    have = set(old.root) | (set(open(path + ".done").read().split()) if os.path.exists(path + ".done") else set())
    todo = [r for r in edited if r not in have]
    print(f"tracked cells {len(roots)}; edited in the window (root made since {M['since']}) {len(edited)}; change logs to fetch {len(todo)} "
          f"({(len(todo) + 9) // 10} calls, about {(len(todo) + 9) // 10 * 6 / 60:.0f} min)", flush=True)
    parts = [old]
    for k in range(0, len(todo), 10):
        part = todo[k:k + 10]
        time.sleep(5)
        try:
            logs = c.chunkedgraph.get_tabular_change_log([int(r) for r in part])
        except Exception as e:  # a server error: wait 5 minutes, one retry, then stop (CAVE rule)
            print(f"   batch {k}: {str(e)[:100]}; waiting 5 min, one retry", flush=True)
            time.sleep(300)
            logs = c.chunkedgraph.get_tabular_change_log([int(r) for r in part])
        for r, df in logs.items():
            if df is not None and len(df):
                when = pd.to_datetime(df.timestamp, unit="ms", utc=True) if not str(df.timestamp.dtype).startswith("datetime") else pd.to_datetime(df.timestamp, utc=True)
                parts.append(pd.DataFrame(dict(root=str(r), operation_id=df.operation_id.astype("int64").to_numpy(), when=when.to_numpy(),
                                               user_id=df.user_id.astype(str).to_numpy(), is_merge=df.is_merge.astype(bool).to_numpy())))
        O = pd.concat(parts, ignore_index=True)
        O.to_parquet(path)
        open(path + ".done", "a").write("\n".join(part) + "\n")
        if (k // 10) % 20 == 0:
            print(f"   {min(k + 10, len(todo))}/{len(todo)}", flush=True)
    O = pd.concat(parts, ignore_index=True)
    O["when"] = pd.to_datetime(O.when, utc=True)
    W = O[O.root.isin(edited) & (O.when >= since) & (O.when < until)].drop_duplicates("operation_id").sort_values(["user_id", "when"])
    # twig capture = a machine-paced run of merges by one person
    gap = W.groupby("user_id").when.diff().dt.total_seconds()
    start = ~(W.is_merge & W.groupby("user_id").is_merge.shift(1, fill_value=False) & (gap <= TWIG_GAP))
    run = start.cumsum()
    size = W.groupby(run).operation_id.transform("size")
    W = W.assign(twig=W.is_merge & (size >= TWIG_RUN))
    # fast hand proofreading is paced like twig capture too (the main CT1, 2026-12-16), so where the sheet has David's
    # twig capture run list (TwigSub tab) a run only counts as twig capture on a cell of that list
    wb = openpyxl.load_workbook(M["book"], read_only=True)
    if "TwigSub" in wb.sheetnames:
        listed = {s(v) for row in wb["TwigSub"].iter_rows(min_col=1, max_col=2, values_only=True) for v in row if ID.fullmatch(s(v))}
        W["twig"] = W.twig & W.root.isin(listed)
        print(f"twig capture run list: {len(listed)} ids; paced runs on other cells count as edits by hand")
    # 2026-12-27: the record itself decides where it can be read. The CAVE table twig_capture_decisions has one row
    # per human decision on a candidate twig (tag 'merge' = accepted). First window checked that way (12-11 to
    # 12-25): 1,619 merges have an accepted decision on the same cell within 2 minutes; the pacing rule had found
    # 706 (657 of them right), and NONE of the 1,286 paced merges on cells off the list has one (fast hand merging).
    rule, paced = "paced", int(W.twig.sum())
    try:
        W["twig"] = twig_by_record(c, W)
        rule = "record"
        print(f"twig capture by the decisions record: {int(W.twig.sum())} merges (the pacing rule gave {paced})")
    except Exception as e:  # the table could not be read: the pacing rule stays
        print(f"twig capture decisions not read ({str(e)[:100]}): the pacing rule stays ({paced} merges)")
    names = pd.read_csv(sorted(glob.glob(fig("*_cave_user_names.csv")))[-1], dtype=str).fillna("")
    idc = next(k for k in names.columns if k.lower() in ("id", "user_id", "user"))
    nmc = next(k for k in names.columns if "name" in k.lower())
    res = PE.resolver(PE.load())
    ini = {}
    for i, n in zip(names[idc], names[nmc]):
        t = PE.to_initials(n, res)
        t = t[0] if isinstance(t, tuple) else t
        if t and t != n:
            ini[str(i)] = t
    per = W.groupby("user_id").agg(manual=("twig", lambda x: int((~x).sum())), manual_merges=("is_merge", "sum"), twig=("twig", "sum"), cells=("root", "nunique"))
    per["manual_merges"] = [int(((W.user_id == u) & W.is_merge & ~W.twig).sum()) for u in per.index]
    per["who"] = [ini.get(u, "") for u in per.index]
    per["manual_cells"] = W[~W.twig].groupby("user_id").root.nunique().reindex(per.index).fillna(0).astype(int)
    team = per[per.who != ""].sort_values("manual", ascending=False)
    rest = per[(per.who == "") & (per.manual > 0)]
    M["edits"] = dict(cells_edited=len(edited), edits=int(len(W)), manual=int((~W.twig).sum()), twig_capture=int(W.twig.sum()), twig_rule=rule,
                      people=int((per.manual > 0).sum()), people_on_roster=int(len(team)),
                      top=[(r.who, int(r.manual)) for r in team.head(5).itertuples()],
                      # everyone on the roster by edits made by hand (David 2026-12-25: "a table at the end for user
                      # ranking with # edit events trying to exclude twig capture cases"): [initials, edits, merges,
                      # splits, cells edited by hand, twig capture merges left out]
                      ranking=[(r.who, int(r.manual), int(r.manual_merges), int(r.manual - r.manual_merges), int(r.manual_cells), int(r.twig))
                               for r in team.itertuples() if r.manual > 0 or r.twig > 0],
                      others=dict(people=int(len(rest)), manual=int(rest.manual.sum())),
                      twig_top=[(r.who, int(r.twig)) for r in team.sort_values("twig", ascending=False).head(3).itertuples() if r.twig > 0])
    json.dump(M, open(a.metrics, "w"), indent=1)
    print(f"edits in the window on tracked cells: {len(W)}; manual {M['edits']['manual']}, twig capture {M['edits']['twig_capture']}; people who "
          f"edited {M['edits']['people']} (on the roster {len(team)}); added to {os.path.basename(a.metrics)} (initials are not printed)")


def cmd_links(a):
    from faab import nglink
    from faab.clients.cave import client as cave_client
    scenes = json.load(open(a.scenes))
    cs = [v["center"] for v in scenes.values() if v.get("center")]
    common = np.median(np.array(cs), axis=0).round(0).tolist() if cs else None
    path = a.scenes.replace("_scenes.json", "_links.json")
    out = {}
    if a.only:  # some scenes only: the others keep the links (and pictures) they have
        out = json.load(open(a.keep or path))
        scenes = {k: v for k, v in scenes.items() if k in a.only}
        if set(a.only) - set(scenes):
            raise SystemExit(f"--only: no such scene {sorted(set(a.only) - set(scenes))}")
    side = side_view() if any(v.get("view") == "side" for v in scenes.values()) else None
    snap = None  # the local synapse snapshot, opened for the first per-kind picture
    c = cave_client()
    ids = sorted({i for v in scenes.values() for l in v["layers"] for i in l["ids"]})
    ok = dict(zip(ids, np.asarray(c.chunkedgraph.is_latest_roots([int(i) for i in ids])).astype(bool)))
    now = {i: [i] for i in ids if ok[i]}
    stale = [i for i in ids if not ok[i]]
    print(f"cells {len(ids)}; edited since the sheet was written {len(stale)}", flush=True)
    for i in stale:
        time.sleep(15)
        try:
            now[i] = [str(int(x)) for x in np.atleast_1d(c.chunkedgraph.get_latest_roots(int(i)))]
        except ValueError:
            now[i] = []
    for name, v in scenes.items():
        rng = np.random.default_rng(zlib.crc32(name.encode()))  # a scene's sample does not depend on the other scenes
        total = sum(len(l["ids"]) for l in v["layers"])
        share = min(1.0, MAX_CELLS / max(total, 1))
        layers = []
        for l in v["layers"]:
            cur = sorted({n for i in l["ids"] for n in now.get(i, [])[:1]})
            keep = cur if share >= 1 else [cur[j] for j in sorted(rng.choice(len(cur), max(1, round(len(cur) * share)), replace=False))] if cur else []
            if keep:
                layers.append({"name": f"{l['name']} ({len(keep)}" + (f" of {len(cur)})" if len(keep) < len(cur) else ")"), "color": l["color"], "ids": keep})
        spec = {"meshes": [{"kind": "OL", "segments": ["21", "22", "23", "24"], "alpha": PIC_MESH[0], "color": PIC_MESH[2]}],
                "neuropil_alpha_scale": 1.0, "neurons": layers, "layout": "3d", "view": "anterior"}
        if v.get("center"):
            # one framing for every picture of a deck (--scale): the middle of all scenes' cells. Without it each
            # scene is framed on its own cells, 68 x their 95% radius in um (a cell's point says little about how
            # far its arbor reaches, so this can cut wide cells)
            spec["position"] = common if a.scale else v["center"]
            spec["scale"] = a.scale or max(4000, round(68 * v.get("extent_um", 80)))
        if v.get("view") == "side":  # from the side of the optic lobe, framed on its neuropils (the same for every such scene)
            spec["view"], spec["position"], spec["scale"] = side[0], side[1], a.side_scale or SIDE_SCALE
        framed = None
        if v.get("view") == "side" and v.get("kind"):
            # a per-kind picture: cropped to its cells when they fill less than the lobe view
            if snap is None:
                from faab import synsnap
                snap = synsnap.Snapshot()
            framed = frame_on({i for l in v["layers"] for i in l["ids"]} | {i for l in layers for i in l["ids"]}, side[3], snap)
            if framed and framed[1] < 0.8 * spec["scale"]:
                spec["position"], spec["scale"] = framed[0], max(FRAME_MIN, framed[1])
        state = nglink.clean_state(nglink.build(spec))
        for L_ in state["layers"]:  # the neuropils' outlines
            if L_.get("name") == nglink.BASE_MESH["OL"]:
                L_["meshSilhouetteRendering"] = PIC_MESH[1]
        state["showAxisLines"] = False
        state["selectedLayer"] = {"visible": False}
        if name.startswith("inputs_"):  # wide-field cells (CT1 and the like) would hide the rest: see-through
            for L_ in state["layers"]:
                if str(L_.get("name", "")).startswith("other typed"):
                    L_["objectAlpha"] = 0.2
        time.sleep(3)
        url = c.state.build_neuroglancer_url(c.state.upload_state_json(state), ngl_url="https://spelunker.cave-explorer.org")
        out[name] = dict(title=v["title"], url=url, shown=sum(len(l["ids"]) for l in layers), total=total, view=v.get("view", "anterior"),
                         layers=[dict(name=l["name"], color=l["color"], n=len(l["ids"])) for l in layers], **({"kind": v["kind"]} if v.get("kind") else {}))
        note = f", cropped to the cells ({framed[2]} with synapses)" if framed and spec["scale"] != (a.side_scale or SIDE_SCALE) else ""
        print(f"  {name}: {out[name]['shown']} of {total} cells, scale {spec.get('scale')}{note}  {url}", flush=True)
    json.dump(out, open(path, "w"), indent=1)
    print("written", path)


def cmd_crop(a):
    """the screenshots of the Spelunker window -> the 3D view only (no layer bar), at the deck's picture shapes"""
    from PIL import Image
    shots, L = json.load(open(a.shots)), json.load(open(a.links))
    os.makedirs(a.out, exist_ok=True)
    for name, f in shots.items():
        sw, sh = TILE if L.get(name, {}).get("kind") else SHOT
        im = Image.open(f).convert("RGB")
        w, h = im.size
        top = round(h * 100 / 728)  # below the layer bar (up to three rows of layer tabs in a 728 px high window)
        cw = min(w, round((h - top) * sw / sh))
        x0 = (w - cw) // 2
        out = im.crop((x0, top, x0 + cw, h))
        clean = Image.new("RGB", out.size)  # a fresh image: no metadata goes along
        clean.paste(out)
        p = os.path.join(a.out, f"{name}.jpg")
        clean.save(p, "JPEG", quality=92)
        print(f"  {name}: {im.size} -> {out.size}, {os.path.getsize(p) // 1024} KB")


# ---------------------------------------------------------------- the deck
# Slides format notes (2026-12-25): a slide is 1920 x 1080 with 128 px margins (1664 x 824 inside); tables draw their
# own hairlines (no cell borders, no zero paddings); words inside a line keep only color / bold / italic, so a legend
# is a colored dot typed in front of its label; nothing under 24 px.
CSS = """
section { padding: 128px; background: #F6F4EF; color: #1F2430; font-family: 'Inter', sans-serif; }
section.dark { background: #1F2430; color: #F6F4EF; }
h1 { font-family: 'Space Grotesk', sans-serif; font-size: 112px; line-height: 1.05; margin: 0 0 40px 0; font-weight: 600; }
h2 { font-family: 'Space Grotesk', sans-serif; font-size: 64px; line-height: 1.1; margin: 0 0 48px 0; font-weight: 600; }
h3 { font-size: 32px; margin: 0 0 16px 0; font-weight: 600; }
p { font-size: 30px; line-height: 1.35; margin: 0 0 16px 0; }
.lede { font-size: 44px; line-height: 1.3; }
.small { font-size: 24px; color: #5A6070; }
.dark .small { color: #B8BCC8; }
.cols { display: flex; gap: 64px; align-items: flex-start; }
.left { width: 720px; }
.third { width: 512px; }
.right { width: 880px; }
.shot { width: 880px; height: 600px; object-fit: cover; background: #0B0D12; border-radius: 12px; }
.nums { display: flex; gap: 32px; margin: 0 0 32px 0; }
.card { background: #FFFFFF; border-radius: 12px; padding: 28px 32px; width: 344px; box-sizing: border-box; }
.card .big { font-family: 'Space Grotesk', sans-serif; font-size: 88px; line-height: 1; font-weight: 600; color: #0072B2; margin: 0 0 12px 0; }
.card .what { font-size: 26px; line-height: 1.25; margin: 0; }
table { width: 720px; font-size: 28px; margin: 0 0 24px 0; }
.third table { width: 512px; }
.link { font-size: 26px; margin: 16px 0 0 0; }
.chain { display: flex; gap: 16px; align-items: stretch; margin: 0 0 24px 0; }
.stage { background: #FFFFFF; border-radius: 12px; padding: 20px 22px; width: 300px; box-sizing: border-box; }
.stage.wide { width: 548px; }
.stage p { font-size: 24px; line-height: 1.25; margin: 0; }
.stage .name { font-size: 26px; font-weight: 600; margin: 0 0 6px 0; }
.stage .top { display: flex; gap: 16px; align-items: center; margin: 0 0 6px 0; }
.stage .big { font-family: 'Space Grotesk', sans-serif; font-size: 64px; line-height: 1; font-weight: 600; color: #0072B2; margin: 0; }
.arrow { font-size: 48px; line-height: 1; width: 40px; margin: 0; align-self: center; text-align: center; color: #5A6070; }
.side { width: 344px; }
.side .card { padding: 20px 24px; margin: 0 0 20px 0; }
.side .card .big { font-size: 72px; margin: 0 0 8px 0; }
.tiles { width: 1256px; }
.tilerow { display: flex; gap: 24px; margin: 0 0 24px 0; }
.tile { width: 296px; }
.tileshot { display: block; width: 296px; height: 266px; object-fit: cover; background: #0B0D12; border-radius: 10px; }
.cap { font-size: 24px; line-height: 1.25; margin: 8px 0 0 0; }
.half { width: 800px; }
.half table { width: 800px; font-size: 26px; margin: 0 0 20px 0; }
"""


def esc(t):
    return html.escape(str(t), quote=True)


DOT = {"#F0E442": "#B8A600"}  # the yellow of the pictures is shown dark on a light slide: a deeper yellow for the legend


def dot(color):
    return f'<span style="color:{DOT.get(color, color)}">&#9679;</span> ' if color else ""


def shot(images, links, name):
    src = images.get(name, "")
    alt = f'{links[name]["title"]}: the cells in 3D inside the outlines of the right optic lobe'
    img = f'<img class="shot" src="{esc(src)}" alt="{esc(alt)}">' if src else '<div class="shot"></div>'
    n = links[name]
    cap = f'Open these {n["shown"]} cells in neuroglancer' + (f' (a sample of {n["total"]:,})' if n["shown"] < n["total"] else "")
    return img + f'<p class="link"><a href="{esc(n["url"])}">{cap}</a></p>'


def cmd_deck(a):
    M, L, IMG = json.load(open(a.metrics)), json.load(open(a.links)), json.load(open(a.images))
    d0, d1 = (datetime.datetime.strptime(M[k], "%Y-%m-%d") for k in ("since", "until"))
    span = f"{d0:%B} {d0.day} to {d1:%B} {d1.day}, {d1.year}"
    pct = lambda x, y: f"{round(100 * x / y)}%" if y else "n/a"  # noqa: E731
    S = collections.OrderedDict()
    S["cover"] = (f'<section id="cover" class="dark">\n<h1>Optic lobe: two weeks of progress</h1>\n<p class="lede">{span}</p>\n'
                  f'<p class="small">FAAB optic lobe team. Numbers from the OL targets sheet of {d1:%B} {d1.day}.</p>\n</section>')
    grp = M.get("new_done_groups", {})
    new_txt = ", ".join(f'{dot(COLOR.get(k, "#999999"))}{n} {esc(NICE.get(k, k))}' for k, n in sorted(grp.items(), key=lambda kv: -kv[1]) if n)
    # one small picture per kind of new cell, in pathway order (when the links file has those scenes)
    tiles = []
    for k in ("photoreceptors", "lamina cells", "Mi-like", "Tm-like", "T4 / T5", "other typed", "unknown", "not yet tracked"):
        key = f"new_{SLUG[k]}"
        if key in L and grp.get(k):
            alt = f'New cells, {NICE.get(k, k)}: {grp[k]} in 3D, the right optic lobe seen from the side'
            img = f'<img class="tileshot" src="{esc(IMG[key])}" alt="{esc(alt)}">' if IMG.get(key) else '<div class="tileshot"></div>'
            tiles.append(f'<div class="tile">{img}<p class="cap">{dot(COLOR[k])}<a href="{esc(L[key]["url"])}">{grp[k]} {esc(NICE.get(k, k))}</a></p></div>')
    if tiles:
        rows_ = "".join('<div class="tilerow">' + "".join(tiles[i:i + 4]) + "</div>\n" for i in range(0, len(tiles), 4))
        more = (f'{M["twigs_now"]} cells have also been through twig capture. ' if M.get("twigs_now") else "") + \
            f'{M["in_progress_now"]} cells are in progress, and {M["to_review_now"]} wait for review.'
        S["done"] = (f'<section id="done">\n<h2>Since two weeks ago</h2>\n<div class="cols">\n<div class="side">\n'
                     f'<div class="card"><p class="big">{M["done_new"]}</p><p class="what">cells newly proofread to adequate or better</p></div>\n'
                     f'<div class="card"><p class="big">{M["done_now"]:,}</p><p class="what">proofread cells on the sheet in all</p></div>\n'
                     f'<p class="small">{more}</p>\n'
                     f'<p class="link"><a href="{esc(L["new_done"]["url"])}">Open the new cells together</a></p>\n</div>\n'
                     f'<div class="tiles">\n{rows_}</div>\n</div>\n</section>')
    else:  # a links file without the per-kind scenes: one picture of all new cells
        S["done"] = (f'<section id="done">\n<h2>Since two weeks ago</h2>\n<div class="cols">\n<div class="left">\n<div class="nums">\n'
                     f'<div class="card"><p class="big">{M["done_new"]}</p><p class="what">cells newly proofread to adequate or better</p></div>\n'
                     f'<div class="card"><p class="big">{M["done_now"]:,}</p><p class="what">proofread cells on the sheet in all</p></div>\n</div>\n'
                     f'<p>New: {new_txt}.</p>\n'
                     + (f'<p>{M["twigs_now"]} cells have also been through twig capture.</p>\n' if M.get("twigs_now") else "")
                     + f'<p class="small">{M["in_progress_now"]} cells are in progress, and {M["to_review_now"]} wait for review.</p>\n</div>\n'
                     f'<div class="right">{shot(IMG, L, "new_done")}</div>\n</div>\n</section>')
    cz = M["t4t5_census"]
    trs = "".join(f'<tr><td>{dot(COLOR[k])}{k}</td><td>{cz[k].get("all", 0):,}</td><td>{cz[k].get("annotated", 0) + cz[k].get("high", 0):,}</td>'
                  f'<td>{cz[k].get("done", 0)}</td><td>{cz[k].get("done_new", 0)}</td></tr>' for k in ("T4", "T5") if k in cz)
    S["t4t5"] = (f'<section id="t4t5">\n<h2>The T4 and T5 cells we have</h2>\n<div class="cols">\n<div class="left">\n'
                 f'<table><tr><th>type</th><th>candidates</th><th>confident</th><th>proofread</th><th>new</th></tr>{trs}</table>\n'
                 f'<p class="small">Candidates send most of their output to the lobula plate. Confident: typed by a person, or matching T4 or T5 in wiring, '
                 f'size, and shape.</p>\n</div>\n<div class="right">{shot(IMG, L, "t4t5_done")}</div>\n</div>\n</section>')
    plus = lambda n: f"+{n:,}" if n else "0"  # noqa: E731
    for k in ("T4", "T5"):
        x = M["inputs"][k]
        show = [n for n in GROUPS if x["by_group"].get(n) and n != "not yet tracked"]
        drawn = {re.sub(r" \(\d+.*\)$", "", l["name"]) for l in L["inputs_" + k]["layers"]}  # a dot only for what the picture shows
        nice = dict(NICE, **{"T4 / T5": "other T4 or T5 cells"})
        rows_ = "".join(f'<tr><td>{dot(COLOR[n] if n in drawn else "")}{esc(nice.get(n, n))}</td><td>{x["by_group"].get(n, 0):,}</td>'
                        f'<td>{x["done_by_group"].get(n, 0):,}</td><td>{plus(x.get("new_by_group", {}).get(n, 0))}</td></tr>' for n in show)
        nl = x.get("not_listed")
        if nl:  # on neither the sheet nor SeaTable: whole cells nobody listed yet, and small pieces
            rows_ += (f'<tr><td>not listed: large</td><td>{nl["cell_sized"]:,}</td><td>0</td><td>0</td></tr>'
                      f'<tr><td>not listed: small</td><td>{nl["small"]:,}</td><td>0</td><td>0</td></tr>')
        elif x["by_group"].get("not yet tracked"):
            rows_ += f'<tr><td>not listed yet</td><td>{x["by_group"]["not yet tracked"]:,}</td><td>0</td><td>0</td></tr>'
        rest = x["cells_of_kind"] - x["home"]["targets"]
        S[f"in{k}"] = (f'<section id="in{k}">\n<h2>What feeds the {k} cells</h2>\n<div class="cols">\n<div class="left">\n'
                       f'<p>{x["partners"]:,} cells or pieces make 3 or more synapses onto one of our {dot(COLOR[k])}{x["cells_of_kind"]} proofread {k} cells. '
                       f'{x["partners_done"]:,} are proofread, {x["partners_new"]:,} of them in these two weeks.</p>\n'
                       f'<table><tr><th>kind</th><th>all</th><th>proofread</th><th>new</th></tr>{rows_}</table>\n'
                       f'<p class="small">Listed so far: the partners of the home column ({x["home"]["targets"]} {k} cells, {x["home"]["partners"]} partners, '
                       f'{x["home"]["partners_done"]} proofread), not those of the other {rest}. Large: the size of a cell. '
                       f'Proofread cells make {pct(x["synapses_from_done"], x["synapses"])} of all input synapses.</p>\n</div>\n'
                       f'<div class="right">{shot(IMG, L, "inputs_" + k)}</div>\n</div>\n</section>')
    # the fly circuit beside the Aedes circuit so far (hand-written state, scripts/updates/circuit_slides.py)
    import circuit_slides
    S.update(circuit_slides.slides())
    # the chain as a diagram: one row of boxes per pathway
    ch = M.get("chain")
    if ch:
        def box(st, color, wide=False):
            waiting = st.get("not_started", 0) + st.get("in_work", 0)
            lines = [f'<p class="name">{dot(color)}{esc(st["stage"])}</p>',
                     f'<div class="top"><p class="big">{st["done"]:,}</p><div class="by"><p>proofread</p><p>{plus(st["new"])} new</p></div></div>']
            if "kinds" in st:
                lines.append("<p>" + ", ".join(f'{st["kinds"].get(n, 0)} {n}' for n in ("Mi-like", "Tm-like", "other")) + "</p>")
            if "candidates" in st:
                lines.append(f'<p>of {st["candidates"]:,} candidates</p>')
            elif wide:
                lines.append(f'<p>{waiting:,} more listed ({st.get("not_started", 0):,} not started)</p>')
                if st.get("not_listed_cell_sized"):
                    lines.append(f'<p>{st["not_listed_cell_sized"]:,} cell-sized pieces not listed yet</p>')
            else:
                lines += [f'<p>{waiting:,} more listed</p>', f'<p>({st.get("not_started", 0):,} not started)</p>']
            return f'<div class="stage{" wide" if wide else ""}">' + "".join(lines) + "</div>"

        rows_ = ""
        for name, k in (("ON", "T4"), ("OFF", "T5")):
            cols = [COLOR["photoreceptors"], COLOR["lamina cells"], COLOR["medulla cells"], COLOR[k]]
            boxes = [box(st, c, wide="kinds" in st) for st, c in zip(ch[name], cols)]
            rows_ += f'<h3>{name} pathway</h3>\n<div class="chain">' + '<p class="arrow">&#8594;</p>'.join(boxes) + "</div>\n"
        S["chain"] = (f'<section id="chain">\n<h2>From photoreceptors to T4 and T5</h2>\n{rows_}'
                      f'<p class="small">Each step: cells that make 3 or more synapses onto a proofread cell of the next step. New: proofread in these two weeks.</p>\n</section>')
    for name, k in (("ON", "T4"), ("OFF", "T5")):
        p = M["pathway"][name]
        col = {"photoreceptors": COLOR["photoreceptors"], "lamina cells": COLOR["lamina cells"], "medulla cells": COLOR["medulla cells"], f"{k} cells": COLOR[k]}
        if ch:
            rows_ = "".join(f'<tr><td>{dot(col[st["stage"]])}{esc(st["stage"])}</td><td>{st["done"]:,}</td><td>{plus(st["new"])}</td></tr>' for st in ch[name])
            head = "<tr><th>stage</th><th>proofread</th><th>new</th></tr>"
        else:
            rows_ = "".join(f'<tr><td>{dot(col[n])}{esc(n)}</td><td>{v:,}</td></tr>' for n, v in p.items())
            head = "<tr><th>stage</th><th>proofread cells</th></tr>"
        seen = (f' Picture: the right optic lobe from the side, photoreceptors on top and {k} cells at the bottom.'
                if L["pathway_" + name].get("view") == "side" else "")
        S[f"path{name}"] = (f'<section id="path{name}">\n<h2>The {name} pathway so far</h2>\n<div class="cols">\n<div class="left">\n'
                            f'<p>Every proofread cell on a chain from photoreceptors to {k} cells, with 3 or more synapses at each step.</p>\n'
                            f'<table>{head}{rows_}</table>\n<p class="small">New: proofread in these two weeks.{seen}</p>\n</div>\n'
                            f'<div class="right">{shot(IMG, L, "pathway_" + name)}</div>\n</div>\n</section>')
    top = lambda lst: "".join(f'<tr><td>{esc(p)}</td><td>{n:,}</td></tr>' for p, n in lst[:3])  # noqa: E731
    E = M.get("edits")
    third = (f'<div class="third">\n<h3>Edits by hand</h3>\n<table><tr><th>proofreader</th><th>edits</th></tr>{top(E["top"])}</table>\n</div>\n' if E else "")
    foot = (f'{M["people_active"]} people proofread at least one cell in these two weeks. Cells count for every name on their row. '
            + (f'Edits by hand are merges and splits that are not twig capture: {E["manual"]:,} in all, next to {E["twig_capture"]:,} twig capture merges.' if E else ""))
    S["people"] = (f'<section id="people">\n<h2>Who proofread the most</h2>\n<div class="cols">\n<div class="third">\n<h3>Cells proofread</h3>\n'
                   f'<table><tr><th>proofreader</th><th>cells</th></tr>{top(M["proofreaders_top"])}</table>\n</div>\n'
                   f'<div class="third">\n<h3>Cells checked</h3>\n<table><tr><th>checker</th><th>cells</th></tr>{top(M["checkers_top"])}</table>\n</div>\n{third}</div>\n'
                   f'<p class="small">{foot}</p>\n</section>')
    # everyone's edits by hand, ranked (two tables side by side)
    rk = (E or {}).get("ranking")
    if rk:
        rows_ = [f'<tr><td>{i + 1}</td><td>{esc(who)}</td><td>{n:,}</td><td>{mg:,}</td><td>{sp:,}</td><td>{cl:,}</td></tr>'
                 for i, (who, n, mg, sp, cl, _) in enumerate(rk)]
        ot = E.get("others", {})
        if ot.get("manual"):
            rows_.append(f'<tr><td></td><td>{ot["people"]} not on the roster</td><td>{ot["manual"]:,}</td><td></td><td></td><td></td></tr>')
        half = (len(rows_) + 1) // 2
        head = "<tr><th>rank</th><th>who</th><th>edits</th><th>merges</th><th>splits</th><th>cells</th></tr>"
        tabs = "".join(f'<div class="half">\n<table>{head}{"".join(part)}</table>\n</div>\n' for part in (rows_[:half], rows_[half:]) if part)
        S["edits"] = (f'<section id="edits">\n<h2>Edits by hand, by person</h2>\n<div class="cols">\n{tabs}</div>\n'
                      f'<p class="small">Merges and splits on tracked cells in these two weeks: {E["manual"]:,} in all. Left out: {E["twig_capture"]:,} twig capture '
                      + ("edits (the edits recorded as made by twig capture)." if E.get("twig_rule") == "record" else
                         f"merges (machine-paced runs of {TWIG_RUN} or more merges on a cell of the twig capture list).")
                      + ' Cells: cells edited by hand.</p>\n</section>')
    os.makedirs(os.path.join(a.out, "project", "slides"), exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    index = {"v": 5, "createdOnFiles": {"v": 1, "at": now}, "lists": "css", "format": {"v": 1, "shared": ["project/deck.css"]},
             "title": f"Optic lobe progress, {M['since']} to {M['until']}", "order": list(S), "cover": "cover",
             "sections": {"s1": {"description": "What the team proofread in two weeks", "start": "cover"},
                          "s2": {"description": "The T4 and T5 cells and what feeds them", "start": "t4t5"},
                          "s3": {"description": "The ON and OFF pathways, and the people", "start": "chain" if "chain" in S else "pathON"}},
             "faces": {"inter": {"family": "Inter", "href": "https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap"},
                       "space-grotesk": {"family": "Space Grotesk", "href": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600&display=swap"}},
             "designSystems": []}
    json.dump(index, open(os.path.join(a.out, "project", "deck.json"), "w"), indent=1)
    open(os.path.join(a.out, "project", "deck.css"), "w").write(CSS.strip() + "\n" + circuit_slides.CSS.strip() + "\n")
    for k, v in S.items():
        open(os.path.join(a.out, "project", "slides", f"{k}.html"), "w").write(v + "\n")
    print(f"deck files in {a.out}: {len(S)} slides ({', '.join(S)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("metrics")
    p.add_argument("book")
    p.add_argument("--since")
    p.add_argument("--until")
    p.add_argument("--baseline")
    p.add_argument("--state")
    p.add_argument("--edits-from", help="a metrics file of the same workbook and window whose edit counts to keep")
    p = sub.add_parser("edits")
    p.add_argument("metrics")
    p = sub.add_parser("links")
    p.add_argument("scenes")
    p.add_argument("--scale", type=float, help="one projection scale for every scene (default: from each scene's extent)")
    p.add_argument("--side-scale", type=float, help=f"projection scale of the side-view scenes (default {SIDE_SCALE})")
    p.add_argument("--only", nargs="+", help="build these scenes only; the others keep their links")
    p.add_argument("--keep", help="with --only: the links file whose other links to keep (default: this run's own)")
    p = sub.add_parser("crop")
    p.add_argument("shots", help="JSON: scene -> screenshot file")
    p.add_argument("links")
    p.add_argument("out")
    p = sub.add_parser("deck")
    p.add_argument("metrics")
    p.add_argument("links")
    p.add_argument("images")
    p.add_argument("out")
    a = ap.parse_args()
    {"metrics": cmd_metrics, "edits": cmd_edits, "links": cmd_links, "crop": cmd_crop, "deck": cmd_deck}[a.cmd](a)


if __name__ == "__main__":
    main()
