"""Pick the T2T3s tab's priority block again, in um (David 2026-12-29: "re-pick T2T3 with 15um limit").

The tab was built when distances were in columns (priority = within 3 columns of the home column, or a connection of
3 or more synapses with a PR+1 / PR+2 / PR+3 cell). scripts/sheets/distance_um.py converted the values to um but kept
the blocks' members. This applies the rule again, on the tab as it stands in BOOK:

  priority  a cell of the two candidate blocks whose distance from the PR group 1 axis is <= NEAR um (the exact
            median distance of its synapse sites in the right medulla and lobula, not the listed, rounded value),
            or that has a connection of >= 3 synapses, in either direction, with one cell of the PRg1toT4T5 tab's
            PR+1, PR+2 or PR+3 (T4T5) blocks as they are now
  other     every other cell of the two blocks
The 'likely Tm cells' block keeps its members. In all three blocks distance_um (nearest 25 um) and pathway_synapses
(totals today, from / onto the PR+1, PR+2, PR+3 and T4T5-1 cells) are written again, and rows go nearest first. Rows
move with everything typed on them. The two block titles get the new counts and new links (the priority cells; the
nearest 100 others). Read-only toward CAVE except for the two link states (state server, as the tab's builder does).
Writes tmp/<stamp>_t2t3_repick_full.xlsx and prints 'changed tabs: T2T3s' and 'full workbook ...'.
Usage: t2t3_repick.py BOOK.xlsx [--near 15] [--dry-run]"""
import argparse
import collections
import importlib.util
import os
import re

import numpy as np
import openpyxl
import pandas as pd

from faab import synsnap
from faab.clients.cave import client as cave_client
from faab.config import TMP
from faab.partners import home_column as HC
from faab.partners.sheet import cell_text as s, utc_stamp
from faab.pr.prs_tab import restore, snapshot

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


HS, TT = _load("home_column_sort"), _load("t2t3_tab")
MAIN, HOPS = ("PR+1", "PR+2", "PR+3"), ("PR+1", "PR+2", "PR+3", "T4T5-1")
THR = 3


def path_cells(wb):
    """{hop: {root_id_curr}} for the PR+1 / PR+2 / PR+3 / T4T5-1 rows of PRg1toT4T5"""
    out, cols = collections.defaultdict(set), None
    for row in wb["PRg1toT4T5"].iter_rows(values_only=True):
        v = [s(x) for x in row]
        if "xyz" in v and "root_id_curr" in v and "hop" in v:
            cols = {h: i for i, h in enumerate(v) if h}
            continue
        if cols and v[cols["hop"]] in HOPS and HS.IDS.fullmatch(v[cols["root_id_curr"]]):
            out[v[cols["hop"]]].add(v[cols["root_id_curr"]])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("book")
    ap.add_argument("--near", type=float, default=TT.NEAR)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--distance-only", action="store_true",
                    help="priority = within --near um only; the connection clause is dropped (with the 166 targets of "
                         "2026-12-29 it alone put 116 cells up to 95 um away into the block)")
    a = ap.parse_args()
    wb = openpyxl.load_workbook(a.book)
    ws = wb[TT.TAB]
    blocks = HS.tab_blocks(ws)
    kind = lambda t: next((k for k, w in (("priority", "priority"), ("other", "other candidates"), ("tm", "likely Tm"))  # noqa: E731
                           if s(ws.cell(t, 1).value).startswith(w)), None) if t else None
    B = {kind(t): (t, h, rows) for t, h, rows in blocks if kind(t)}
    if set(B) != {"priority", "other", "tm"} or not B["priority"][0] < B["other"][0] < B["tm"][0]:
        raise SystemExit(f"T2T3s: expected the blocks priority, other candidates, likely Tm in this order; found {list(B)}")
    hdr = {k: {s(ws.cell(h, j).value): j for j in range(1, ws.max_column + 1) if s(ws.cell(h, j).value)} for k, (_, h, _) in B.items()}
    for k in B:
        for need in ("root_id_curr", "root_id_orig", "distance_um", "pathway_synapses", "putative_type", "link"):
            if need not in hdr[k]:
                raise SystemExit(f"T2T3s {k} block: no column '{need}'")
    root_of = {}
    for k, (_, _, rows) in B.items():
        for r in rows:
            cu = s(ws.cell(r, hdr[k]["root_id_curr"]).value)
            root_of[r] = cu if HS.IDS.fullmatch(cu) else s(ws.cell(r, hdr[k]["root_id_orig"]).value)
    lines, _, meta = HC.load()
    print(f"home-column lines {os.path.basename(meta['path'])}; T2T3s: {len(root_of)} rows; live roots:", flush=True)
    c = cave_client()
    snap = synsnap.Snapshot(log=lambda *_: None)
    cur = HS.live_roots(c, root_of.values())
    pieces = sorted({p for v in cur.values() for p in v})
    S = pd.concat([HS.synapse_sites(snap, c, pieces, "pre"), HS.synapse_sites(snap, c, pieces, "post")])
    S = S[S.np.isin(["ME_R", "LO_R"])]
    S = S.assign(d=HC.dist_um(S, lines))
    med = S.groupby("cell").d.median().to_dict()
    dist = {}
    for r, root in root_of.items():
        v = [med[p] for p in cur.get(root, []) if p in med]
        dist[r] = float(np.median(v)) if v else np.nan

    # ---- connections with the path cells of PRg1toT4T5, today
    P = path_cells(wb)
    print(f"PRg1toT4T5 path cells: { {h: len(P[h]) for h in HOPS} }; live roots:", flush=True)
    pcur = HS.live_roots(c, sorted({x for h in HOPS for x in P[h]}))
    hops_of = collections.defaultdict(set)  # live piece -> hops
    for h in HOPS:
        for x in P[h]:
            for p in pcur.get(x, []):
                hops_of[p].add(h)
    ppieces = sorted(hops_of)
    e_on = snap.edges(pre=pieces, post=ppieces, when="now", client=c)   # candidate -> path cell
    e_fr = snap.edges(pre=ppieces, post=pieces, when="now", client=c)   # path cell -> candidate
    print(f"  connections candidate -> path cell {len(e_on)}, path cell -> candidate {len(e_fr)}", flush=True)
    tot = collections.defaultdict(lambda: collections.Counter())  # candidate piece -> {(way, hop): synapses}
    strong = collections.Counter()                                # candidate piece -> connections of >= THR with a main cell
    strong_how = collections.defaultdict(collections.Counter)     # candidate piece -> {'onto PR+3': n connections, ...}
    for way, E, me, other in (("onto", e_on, "pre", "post"), ("from", e_fr, "post", "pre")):
        for x in E.itertuples(index=False):
            k, q, n = int(getattr(x, me)), int(getattr(x, other)), int(x.n)
            if k == q:
                continue
            for h in hops_of.get(q, ()):
                tot[k][(way, h)] += n
            if n >= THR and hops_of.get(q, set()) & set(MAIN):
                strong[k] += 1
                strong_how[k].update(f"{way} {h}" for h in sorted(hops_of[q] & set(MAIN)))

    def pathway(root):
        t = collections.Counter()
        for p in cur.get(root, []):
            t.update(tot.get(p, {}))
        return "; ".join(f"{way} {h}: {t[(way, h)]}" for way in ("from", "onto") for h in HOPS if t[(way, h)] > 0)

    n_strong = {r: sum(strong.get(p, 0) for p in cur.get(root, [])) for r, root in root_of.items()}
    # ---- values written again, rows of each block in order
    changed = collections.Counter()
    for k, (_, _, rows) in B.items():
        for r in rows:
            for name, v in (("distance_um", HC.round_um(dist[r]) if dist[r] == dist[r] else None), ("pathway_synapses", pathway(root_of[r]) or None)):
                cell = ws.cell(r, hdr[k][name])
                if s(cell.value) != s(v):
                    changed[name] += 1
                    cell.value = v
    key = lambda r: (HC.round_um(dist[r]) if dist[r] == dist[r] else 10 ** 6, dist[r] if dist[r] == dist[r] else 0.0, r)  # noqa: E731
    was = {r: k for k in ("priority", "other") for r in B[k][2]}
    pick = lambda r: (dist[r] == dist[r] and dist[r] <= a.near) or (n_strong[r] >= 1 and not a.distance_only)  # noqa: E731
    new_p = sorted((r for r in was if pick(r)), key=key)
    new_o = sorted((r for r in was if not pick(r)), key=key)
    into = [r for r in new_p if was[r] == "other"]
    out_ = [r for r in new_o if was[r] == "priority"]
    by = collections.Counter("near and connected" if (dist[r] <= a.near and n_strong[r]) else ("near" if dist[r] <= a.near else "connected") for r in new_p)
    print(f"priority block: was {len(B['priority'][2])} cells, now {len(new_p)} ({dict(by)}); moved in {len(into)}, moved out {len(out_)}; "
          f"other candidates: was {len(B['other'][2])}, now {len(new_o)}")
    far = [r for r in new_p if not dist[r] <= a.near]
    how = collections.Counter()
    for r in far:
        how.update({k for p in cur.get(root_of[r], []) for k in strong_how.get(p, {})})
    dd = np.array([dist[r] for r in far])
    print(f"priority cells beyond {a.near:g} um (there for a connection only): {len(far)}; cells by kind of connection {dict(how)}; "
          f"their distance: <= 25 um {int((dd <= 25).sum())}, 25-50 um {int(((dd > 25) & (dd <= 50)).sum())}, > 50 um {int((dd > 50).sum())}")
    for word, rr in (("moved in", into[:8]), ("moved out", out_[:8])):
        for r in rr:
            print(f"  {word}: {root_of[r]}  distance {dist[r]:.1f} um, connections of >= {THR} with PR+1 / PR+2 / PR+3 cells {n_strong[r]}, "
                  f"status {s(ws.cell(r, hdr[was[r]]['status']).value) or '(blank)'}")
    print(f"cells rewritten: {dict(changed)}")
    # ---- the two blocks' region, rows in the new order (the region keeps its length)
    (t0, h0, r0), (t1, h1, r1) = B["priority"], B["other"]
    region = list(range(t0, r1[-1] + 1))
    gap = list(range(r0[-1] + 1, t1))
    order = [t0, h0] + new_p + gap + [t1, h1] + new_o
    assert sorted(order) == region, "the two blocks are not one unbroken region"
    snaps = {r: snapshot(ws, r) for r in region}
    for dst, src in zip(region, order):
        if dst != src:
            restore(ws, dst, snaps[src])
    pos = dict(zip(order, region))
    # the Tm block, nearest first
    tm_rows = B["tm"][2]
    tm_new = sorted(tm_rows, key=key)
    if tm_new != tm_rows:
        sn = {r: snapshot(ws, r) for r in tm_rows}
        for dst, src in zip(tm_rows, tm_new):
            if dst != src:
                restore(ws, dst, sn[src])
    # ---- titles and links
    typ = lambda r, k: s(snaps[r][0][hdr[k]["putative_type"] - 1][0])  # noqa: E731
    counts = lambda rows: ", ".join(f"{k} {n}" for k in TT.COLOR  # noqa: E731
                                    for n in [sum(1 for r in rows if typ(r, was[r]) == k)] if n)
    T0 = (f"priority: {len(new_p)} cells within {a.near:g} µm of the PR group 1 axis"
          + ("" if a.distance_only else ", or with a connection of 3 or more synapses to a PR+1 / PR+2 / PR+3 cell")
          + f" ({counts(new_p)})")
    T1 = f"other candidates: {len(new_o)} cells ({counts(new_o)}); the link shows the nearest 100"
    ws.cell(pos[t0], 1).value, ws.cell(pos[t1], 1).value = T0, T1
    print(T0)
    print(T1)
    if a.dry_run:
        print("dry run: no links made, nothing written")
        return
    R = pd.DataFrame([dict(block=0 if r in set(new_p) else 1, putative_type=typ(r, was[r]), root_id_curr=root_of[r]) for r in new_p + new_o])
    stamp = utc_stamp()
    L = TT.links(R, stamp)
    for name, t, k in (("priority", t0, "priority"), ("others", t1, "other")):
        if name in L:
            cell = ws.cell(pos[t], hdr[k]["link"])
            if cell.hyperlink:
                cell.hyperlink = L[name]
                if s(cell.value).startswith("http"):
                    cell.value = L[name]
            else:
                cell.value = L[name]
    out = os.path.join(TMP, f"{stamp}_t2t3_repick_full.xlsx")
    wb.save(out)
    print(f"changed tabs: {TT.TAB}")
    print(f"full workbook {out}")


if __name__ == "__main__":
    main()
