"""The sheet's two 'distance_columns' columns in um (David 2026-12-29: "Replace distance_columns with a um metric";
the other distances went to um the same night: "we don't have a good column measurement yet, so we may as well not
pretend to"; "Round the distance to 25 um").

 T2T3s   per cell, measured again: the median distance of its synapse sites in the right medulla and lobula (inputs
         at their post site, outputs at their pre site) from the newest home-column lines, in um (the tab's builder
         measured the same sites in columns). Header 'distance_um', values to the nearest 25 um. Inside each block the
         rows go nearest first (the listed value, then the exact one, then the old order); cells with no such sites
         last. Blocks keep their rows: the priority block's distance limit was 3 columns when the tab was built
         (16.5 um in the medulla), worded 'about 15 um' now, and is not applied again here. Title and note reworded.
 PRs     the '>>> additional R7 candidates' subtable: each value was measured in ONE neuropil (tmp/r7_candidates_dist.tsv
         'measured_in'; the lamina when a cell is not in that table), so it converts exactly: columns x that neuropil's
         column spacing, to the nearest 25 um. Header 'distance_um'. Row order unchanged.
Read-only toward CAVE (live roots, synapse snapshot caught up to now). Writes tmp/<stamp>_distance_um_full.xlsx and
prints 'full workbook ...' and 'changed tabs: ...'. Tabs already converted are left alone.
Usage: distance_um.py BOOK.xlsx [--r7-table TSV]"""
import argparse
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

_spec = importlib.util.spec_from_file_location("home_column_sort", os.path.join(os.path.dirname(os.path.abspath(__file__)), "home_column_sort.py"))
HS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(HS)

OLD, NEW = "distance_columns", "distance_um"
NOTE_NEW = ("note: distance_um = median distance of the cell's synapses in the right medulla and lobula from the PR group "
            "1 axis (the line through the PR group 1 path), in µm, to the nearest 25 µm; ")


def t2t3(wb, c, snap, lines):
    ws = wb["T2T3s"]
    blocks = HS.tab_blocks(ws)
    hdr = {h: {s(ws.cell(h, j).value): j for j in range(1, ws.max_column + 1) if s(ws.cell(h, j).value)} for _, h, _ in blocks}
    if not blocks or not all(OLD in hdr[h] for _, h, _ in blocks):
        print(f"T2T3s: no '{OLD}' column in every block (converted already?); left as it is")
        return False
    root_of = {}
    for _, h, rows in blocks:
        for r in rows:
            cu = s(ws.cell(r, hdr[h]["root_id_curr"]).value)
            root_of[r] = cu if HS.IDS.fullmatch(cu) else s(ws.cell(r, hdr[h]["root_id_orig"]).value)
    print(f"T2T3s: {len(root_of)} rows in {len(blocks)} blocks; live roots:", flush=True)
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
    have = [d for d in dist.values() if d == d]
    print(f"T2T3s: {len(have)} of {len(dist)} cells with synapses in the right medulla / lobula; distance median {np.median(have):.1f} um; "
          f"listed values {pd.Series([HC.round_um(d) for d in have]).value_counts().sort_index().head(8).to_dict()}", flush=True)
    moved = 0
    for title, h, rows in blocks:
        j = hdr[h][OLD]
        ws.cell(h, j).value = NEW
        old_vals = {r: ws.cell(r, j).value for r in rows}
        for r in rows:
            ws.cell(r, j).value = HC.round_um(dist[r])
        key = {r: (HC.round_um(dist[r]) if dist[r] == dist[r] else 10 ** 6, dist[r] if dist[r] == dist[r] else 0.0, i)
               for i, r in enumerate(rows)}
        new = sorted(rows, key=lambda r: key[r])
        if new != rows:
            snaps = {r: snapshot(ws, r) for r in rows}
            for dst, src in zip(rows, new):
                if dst != src:
                    restore(ws, dst, snaps[src])
            moved += sum(a != b for a, b in zip(rows, new))
        t = s(ws.cell(title, 1).value) if title else ""
        if t.startswith("priority"):
            cols_then = [float(v) for v in old_vals.values() if isinstance(v, (int, float))]
            far = sum(1 for r in rows if dist[r] == dist[r] and dist[r] > 15)
            print(f"T2T3s priority block: {len(rows)} rows; was within 3 columns (median {np.median(cols_then):.1f} columns); "
                  f"now beyond 15 um: {far} (kept: a pathway connection of 3 or more synapses, or 3 columns reach farther than "
                  f"15 um in the medulla)", flush=True)
            u = re.sub(r"within \d+(?:\.\d+)? columns of the home column", "within about 15 µm of the PR group 1 axis", t)
            if u != t:
                ws.cell(title, 1).value = u
    for r in range(1, ws.max_row + 1):
        t = s(ws.cell(r, 1).value)
        if t.startswith(">>>") and "home column" in t:
            ws.cell(r, 1).value = t.replace("PR group 1 home column", "PR group 1 axis").replace("home column", "PR group 1 axis")
        elif t.startswith("note: distance_columns ="):
            ws.cell(r, 1).value = NOTE_NEW + t.split("; ", 1)[1] if "; " in t else NOTE_NEW.rstrip("; ")
    print(f"T2T3s: column renamed '{NEW}', {len(dist)} values in um, {moved} rows moved inside their blocks", flush=True)
    return True


def prs_r7(wb, col_um, table):
    ws = wb["PRs"]
    where = {}
    if table and os.path.exists(table):
        T = pd.read_csv(table, sep="\t", dtype=str).fillna("")
        where = dict(zip(T.root, T.measured_in)) if "measured_in" in T.columns else {}
    n = n_unknown = 0
    for r in range(1, ws.max_row + 1):
        names = [s(ws.cell(r, j).value) for j in range(1, ws.max_column + 1)]
        if OLD not in names:
            continue
        j = names.index(OLD) + 1
        ids = [k + 1 for k, t in enumerate(names) if t in ("root_id_orig", "root_id_curr")]
        ws.cell(r, j).value = NEW
        q = r + 1
        while q <= ws.max_row and any(HS.IDS.fullmatch(s(ws.cell(q, k).value)) for k in ids):
            v = ws.cell(q, j).value
            if isinstance(v, (int, float)):
                L = next((where[s(ws.cell(q, k).value)] for k in ids if where.get(s(ws.cell(q, k).value))), "")
                n_unknown += L not in col_um
                ws.cell(q, j).value = HC.round_um(float(v) * col_um.get(L, col_um["LA_R"]))
                n += 1
            q += 1
    if n:
        print(f"PRs: R7 candidates subtable: {n} values converted to um, column renamed '{NEW}'"
              + (f" ({n_unknown} cells not in the distance table: taken as measured in the lamina)" if n_unknown else ""), flush=True)
    else:
        print(f"PRs: no '{OLD}' column (converted already?); left as it is")
    return bool(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("book")
    ap.add_argument("--r7-table", default=os.path.join(TMP, "r7_candidates_dist.tsv"))
    a = ap.parse_args()
    wb = openpyxl.load_workbook(a.book)
    lines, col_um, meta = HC.load()
    print(f"home-column lines {os.path.basename(meta['path'])}", flush=True)
    c = cave_client()
    snap = synsnap.Snapshot(log=lambda *_: None)
    changed = []
    if "T2T3s" in wb.sheetnames and t2t3(wb, c, snap, lines):
        changed.append("T2T3s")
    if "PRs" in wb.sheetnames and prs_r7(wb, col_um, a.r7_table):
        changed.append("PRs")
    out = os.path.join(TMP, f"{utc_stamp()}_distance_um_full.xlsx")
    wb.save(out)
    print(f"changed tabs: {' '.join(changed)}")
    print(f"full workbook {out}")


if __name__ == "__main__":
    main()
