"""Add PRg1toT4T5 cells labeled T4 / T5 to the T4T5s tab (David 2026-12-13: "Add all 13"; 2026-12-19 update).

Usage: t4t5s_add.py BOOK.xlsx IDS.txt [--lines JSON] [--cap N]
IDS.txt: one root id per line (current roots, as tmp/t4t5_block_vs_list.py lists them). For each id not yet on the
T4T5s tab, the first PRg1toT4T5 row of that cell (a row with a status first) gives root_id_orig, root_id_curr, xyz,
annotation, status, pr_date, proofreader, chk_date, checker and notes; side R, putative_type T4 or T5 (from the
annotation), confidence 'annotated', tracked_in PRg1toT4T5 and a reason saying why it was added. The row goes into
its block ('putative T4' / 'putative T5') where the home-column sort would put it: the cell's distance from the PR
group 1 column is measured as scripts/sheets/home_column_sort.py does (median distance of its synapses in the right
LA / ME / LO / LOP; local synapse snapshot, one live-root check), and the row goes after the PR group 1 target rows,
in its whole column, first among the other rows of that column (annotated is the first confidence tier), by
distance. Rows below move down with their values, styles, links and heights. The block titles and the tab title get
the new counts. Writes tmp/<stamp>_t4t5s_add_full.xlsx (prints 'full workbook ...' and 'changed tabs: T4T5s', as the
other update steps do) and figures/sheets/<stamp>_t4t5s_add.tsv (the rows added). Network: CAVE read-only."""
import argparse
import copy
import importlib.util
import os
import re
import sys

import numpy as np
import openpyxl
import pandas as pd

from faab import synsnap
from faab.clients.cave import client as cave_client
from faab.config import TMP, fig
from faab.partners import home_column as HC
from faab.partners.sheet import cell_text as s, utc_stamp
from faab.pr.prs_tab import restore, snapshot

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("home_column_sort", os.path.join(HERE, "home_column_sort.py"))
HS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(HS)

ID = re.compile(r"\d{18}")
T45 = re.compile(r"(?:^|[\s/])(T[45])[a-d]?\??$")
TARGET_FILL = "FFCCE8F8"  # column A of the PR group 1 target rows (home_column_sort --targets-first)
COPY = ["root_id_orig", "root_id_curr", "xyz", "annotation", "status", "pr_date", "proofreader", "chk_date", "checker",
        "notes"]


def header_rows(ws):
    """[(header row, {name: col})] for every block header (a row with root_id_curr)"""
    out = []
    for r in range(1, ws.max_row + 1):
        vals = {s(ws.cell(r, c).value).strip(): c for c in range(1, ws.max_column + 1) if s(ws.cell(r, c).value).strip()}
        if "root_id_curr" in vals:
            out.append((r, vals))
    return out


def source_rows(ws):
    """{root_id_curr: (row, header)} of PRg1toT4T5, a row with a status first"""
    out, hdr = {}, None
    hdrs = dict(header_rows(ws))
    for r in range(1, ws.max_row + 1):
        if r in hdrs:
            hdr = hdrs[r]
            continue
        if not hdr:
            continue
        cu = s(ws.cell(r, hdr["root_id_curr"]).value).strip()
        if not ID.fullmatch(cu):
            continue
        has = bool(s(ws.cell(r, hdr["status"]).value).strip()) if "status" in hdr else False
        if cu not in out or (has and not out[cu][2]):
            out[cu] = (r, hdr, has)
    return {k: v[:2] for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("book")
    ap.add_argument("ids")
    ap.add_argument("--lines")
    ap.add_argument("--cap", type=int, default=400)
    a = ap.parse_args()
    stamp, date = utc_stamp(), utc_stamp()[:8]
    ids = list(dict.fromkeys(ln.strip() for ln in open(a.ids) if ID.fullmatch(ln.strip())))
    wb = openpyxl.load_workbook(a.book)
    ws, src_ws = wb["T4T5s"], wb["PRg1toT4T5"]
    if ws.merged_cells.ranges:
        print(f"note: T4T5s has merged cells {[str(m) for m in ws.merged_cells.ranges]}: rows move, merges do not")
    blocks = HS.tab_blocks(ws)  # [(title row, header row, [rows])]
    hdr = {h: {s(ws.cell(h, j).value).strip(): j for j in range(1, ws.max_column + 1) if s(ws.cell(h, j).value).strip()}
           for _, h, _ in blocks}
    kind = {}
    for t, h, _ in blocks:
        m = re.match(r"putative (T[45])", s(ws.cell(t, 1).value)) if t else None
        if m:
            kind[m.group(1)] = (t, h)
    on_tab = {s(ws.cell(r, hdr[h][c]).value).strip() for _, h, rows in blocks for r in rows
              for c in ("root_id_curr", "root_id_orig") if c in hdr[h]}
    src = source_rows(src_ws)
    todo, skipped = [], []
    for i in ids:
        if i in on_tab:
            skipped.append((i, "already on T4T5s"))
            continue
        if i not in src:
            skipped.append((i, "not on PRg1toT4T5"))
            continue
        r, sh = src[i]
        ann = s(src_ws.cell(r, sh["annotation"]).value).strip()
        m = T45.search(ann)
        if not m:
            skipped.append((i, f"annotation '{ann}' names no T4 / T5"))
            continue
        orig = s(src_ws.cell(r, sh["root_id_orig"]).value).strip() if "root_id_orig" in sh else ""
        if orig and orig in on_tab:  # on T4T5s under an older root_id_curr (the sync's root update finds it there)
            skipped.append((i, f"already on T4T5s (root_id_orig {orig})"))
            continue
        todo.append(dict(id=i, row=r, hdr=sh, type=m.group(1),
                         vals={c: src_ws.cell(r, sh[c]).value for c in COPY if c in sh},
                         # number formats travel with the values: a date written into a neighbor's General-format
                         # cell is saved as a bare serial (46372), which the sync then moves into notes as text
                         fmts={c: src_ws.cell(r, sh[c]).number_format for c in COPY if c in sh}))
    for i, why in skipped:
        print(f"skipped {i}: {why}")
    if not todo:
        print("nothing to add")
        return

    # ---- distance from the PR group 1 column, as home_column_sort measures it
    lines, col_um, meta = HC.load(a.lines)
    c = cave_client()
    snap = synsnap.Snapshot(log=lambda *_: None)
    cur = HS.live_roots(c, [t["id"] for t in todo])
    pieces = sorted({p for v in cur.values() for p in v})
    S = pd.concat([HS.synapse_sites(snap, c, pieces, "pre", a.cap), HS.synapse_sites(snap, c, pieces, "post", a.cap)])
    S = S[S.np.isin(HC.LABELS)]
    S = S.assign(d=HC.dist_um(S, lines))  # um since 2026-12-29; rows are placed by the distance as listed (nearest 25 um)
    med = S.groupby("cell").d.median().to_dict()
    for t in todo:
        v = [med[p] for p in cur.get(t["id"], []) if p in med]
        t["dist"] = float(np.median(v)) if v else np.nan

    # ---- where each new row goes: after the target rows, in its whole column, first among that column's rows
    def key_existing(r, h):
        dc = hdr[h].get(HS.DIST)
        if dc is None:  # a tab still in columns (before 2026-12-29) cannot be compared with um: run the home sort first
            raise SystemExit(f"T4T5s has no '{HS.DIST}' column yet: run home_column_sort.py --tabs T4T5s first")
        d = ws.cell(r, dc).value if dc else None
        d = float(d) if isinstance(d, (int, float)) else np.nan
        conf = HS.CONF.get(s(ws.cell(r, hdr[h]["confidence"]).value).lower(), len(HS.CONF))
        is_t = (ws.cell(r, 1).fill.fgColor.rgb == TARGET_FILL) if ws.cell(r, 1).fill.fill_type == "solid" else False
        return (0 if is_t else 1, HC.round_um(d) if not np.isnan(d) else 10 ** 6, conf,
                d if not np.isnan(d) else 0.0)

    def key_new(t):
        d = t["dist"]
        return (1, HC.round_um(d) if not np.isnan(d) else 10 ** 6, HS.CONF["annotated"],
                d if not np.isnan(d) else 0.0)

    inserts = {}  # existing row before which new rows go (or block end + 1) -> [todo]
    for t in sorted(todo, key=key_new):
        tr, h = kind[t["type"]]
        rows = next(b[2] for b in blocks if b[1] == h)
        k = key_new(t)
        at = next((r for r in rows if key_existing(r, h) > k), rows[-1] + 1)
        inserts.setdefault(at, []).append(t)

    # ---- build the new rows' snapshots from a neighbor's style
    def new_snap(t, like):
        h = kind[t["type"]][1]
        cells, height = snapshot(ws, like)
        cells = [(None, st, None) for _, st, _ in cells]
        put = dict(t["vals"])
        put.update(side="R", putative_type=t["type"], confidence="annotated", tracked_in="PRg1toT4T5",
                   reason=f"labeled {t['type']} on the PRg1toT4T5 tab (T4T5-2 block) but missing here; added {date} "
                          f"(David 2026-12-13)")
        if not np.isnan(t["dist"]):
            put[HS.DIST] = HC.round_um(t["dist"])
        for name, v in put.items():
            j = hdr[h].get(name)
            if j:
                cells[j - 1] = (v, cells[j - 1][1], None)
        other = ws.cell(like, 2)._style  # column A without the target fill
        cells[0] = (cells[0][0], copy.copy(other), None)
        fmts = {hdr[h][c]: f for c, f in t["fmts"].items()
                if hdr[h].get(c) and hasattr(t["vals"].get(c), "year") and f and f != "General"}
        return cells, height, fmts

    first = min(inserts)
    old = list(range(first, ws.max_row + 1))
    snaps = {r: snapshot(ws, r) for r in old}
    seq = []
    for r in old:
        for t in inserts.get(r, []):
            like = r if r in snaps and any(r in b[2] for b in blocks) else r - 1
            seq.append(new_snap(t, like))
        seq.append(snaps[r])
    for r in [x for x in inserts if x > old[-1]]:  # (block end at the sheet's end)
        for t in inserts[r]:
            seq.append(new_snap(t, r - 1))
    for i, sn in enumerate(seq):
        if len(sn) == 3:  # a new row: (cells, height, {col: date number format})
            restore(ws, first + i, sn[:2])
            for j, f in sn[2].items():
                ws.cell(first + i, j).number_format = f
        else:
            restore(ws, first + i, sn)

    # ---- counts in the titles
    n_new = {k: sum(1 for t in todo if t["type"] == k) for k in ("T4", "T5")}
    for k, (tr, _) in kind.items():
        tr2 = tr + sum(len(v) for r, v in inserts.items() if r <= tr)
        t = s(ws.cell(tr2, 1).value)
        u = re.sub(r"(putative T[45]: )(\d+)( cells \(annotated )(\d+)",
                   lambda m: f"{m.group(1)}{int(m.group(2)) + n_new[k]}{m.group(3)}{int(m.group(4)) + n_new[k]}", t)
        ws.cell(tr2, 1).value = u
        print(f"title row {tr2}: {u[:80]}")
    for r in range(1, blocks[0][1]):
        t = s(ws.cell(r, 1).value)
        if t.startswith(">>>"):
            ws.cell(r, 1).value = re.sub(r"(\d+) cells by", lambda m: f"{int(m.group(1)) + len(todo)} cells by", t, count=1)
            print(f"tab title: {s(ws.cell(r, 1).value)[:90]}")

    out = os.path.join(TMP, f"{stamp}_t4t5s_add_full.xlsx")
    wb.save(out)
    rep = pd.DataFrame([dict(root_id=t["id"], type=t["type"], source_row=t["row"],
                             distance_columns=round(t["dist"], 2) if not np.isnan(t["dist"]) else "",
                             status=s(t["vals"].get("status")), proofreader=s(t["vals"].get("proofreader")))
                        for t in todo])
    tsv = fig(f"{stamp}_t4t5s_add.tsv")
    rep.to_csv(tsv, sep="\t", index=False)
    print(rep.to_string(index=False))
    print(f"added {len(todo)} rows (T4 {n_new['T4']}, T5 {n_new['T5']}); skipped {len(skipped)}; report {tsv}")
    print(f"full workbook {out}")
    print("changed tabs: T4T5s")


if __name__ == "__main__":
    main()
