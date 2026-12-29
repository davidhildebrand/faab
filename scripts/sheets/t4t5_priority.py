"""Mark the T4T5-2 rows to proofread first (David 2026-12-22: "focus proofreading on T4T5-2 NEW [rows] ... fit in the
same PRg1toT4T5 format but perhaps highlight the rows in a specific color"; "The pink status plan is otherwise fine").

In the T4T5-2 block of PRg1toT4T5 (header with 'T4T5-1_root_id'): the TOP rows whose status is NEW, ranked by nsyn_out
(the row's synapses onto ALL T4T5-1 cells, weaker contacts too; recounted by every update, so no query here), get a
pale pink STATUS cell (FFF0D5E6, a tint of Okabe-Ito reddish purple; column A light blue stays the photoreceptor-path
mark, yellow the update's change mark). Rows are NOT re-sorted. Pink on any other status cell of the tab is cleared
(a row that left NEW, or fell out of the top), so the mark follows the sheet at every update.
Run on the update's full workbook (tmp/<stamp>_..._full.xlsx). Writes tmp/<stamp>_priority_full.xlsx, the tab alone to
figures/sheets/<stamp>_FAABopticlobetargets-PRg1toT4T5.xlsx, and figures/sheets/<stamp>_t4t5_priority.tsv (the marked
rows, with the share of the NEW rows' synapses they hold).
Usage: t4t5_priority.py FULL.xlsx [--top 100] [--dry-run]"""
import argparse
import os

import openpyxl
import pandas as pd
from openpyxl.styles import PatternFill

from faab.config import TMP, fig
from faab.partners.sheet import cell_text as s, utc_stamp

TAB = "PRg1toT4T5"
PINK = "FFF0D5E6"


def is_pink(c):
    return c.fill is not None and c.fill.fill_type == "solid" and c.fill.fgColor.rgb == PINK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("book")
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    wb = openpyxl.load_workbook(a.book)
    ws = wb[TAB]
    hdr, in2, rows, status_cells, last_text = None, False, [], [], ""
    for r in range(1, ws.max_row + 1):
        vals = [s(ws.cell(r, c).value) for c in range(1, ws.max_column + 1)]
        if "root_id_curr" in vals and "status" in vals:
            hdr = {n: j + 1 for j, n in enumerate(vals) if n}
            # the main T4T5-2 block only: its 'LOW PRIORITY' twin (very large cells) is not marked
            in2 = "T4T5-1_root_id" in hdr and not last_text.upper().startswith("LOW PRIORITY")
            continue
        if not hdr or not vals[hdr["root_id_curr"] - 1].isdigit():
            # the block's title: its 'inclusion criteria: ...' row (2026-12-29, between title and header) is not one
            last_text = next((v for v in vals if v and not v.startswith("inclusion criteria:")), last_text)
            continue
        status_cells.append((r, hdr["status"]))
        if in2 and vals[hdr["status"] - 1].strip().upper() == "NEW":
            try:
                n = int(float(vals[hdr["nsyn_out"] - 1]))
            except ValueError:
                n = 0
            rows.append(dict(row=r, col=hdr["status"], root=vals[hdr["root_id_curr"] - 1], nsyn_out=n,
                             feeds=len([x for x in vals[hdr["T4T5-1_root_id"] - 1].split(",") if x.strip()])))
    R = pd.DataFrame(rows).sort_values(["nsyn_out", "row"], ascending=[False, True]).reset_index(drop=True)
    top = R.head(a.top)
    keep = set(zip(top.row, top.col))
    added = cleared = 0
    for r, c in status_cells:
        cell = ws.cell(r, c)
        if (r, c) in keep:
            if not is_pink(cell):
                cell.fill, added = PatternFill("solid", fgColor=PINK), added + 1
        elif is_pink(cell):
            cell.fill, cleared = PatternFill(fill_type=None), cleared + 1
    tot = int(R.nsyn_out.sum())
    print(f"{TAB} T4T5-2 block: {len(R)} NEW rows, {tot:,} synapses onto the T4T5-1 cells; top {len(top)} hold "
          f"{int(top.nsyn_out.sum()):,} ({top.nsyn_out.sum() / max(tot, 1):.0%}); nsyn_out of the marked rows "
          f"{int(top.nsyn_out.min())}-{int(top.nsyn_out.max())}; sheet rows {int(top.row.min())}-{int(top.row.max())}")
    print(f"status cells made pink {added}, pink cleared {cleared}")
    for k in (25, 50, 100, 150, 200):
        if k <= len(R):
            print(f"   top {k}: {R.nsyn_out.head(k).sum() / max(tot, 1):.0%} of the NEW rows' synapses")
    if a.dry_run:
        return
    stamp = utc_stamp()
    full = os.path.join(TMP, f"{stamp}_priority_full.xlsx")
    wb.save(full)
    w2 = openpyxl.load_workbook(full)
    for other in list(w2.worksheets):
        if other.title != TAB:
            w2.remove(other)
    out = fig(f"{stamp}_FAABopticlobetargets-{TAB}.xlsx")
    w2.save(out)
    top.assign(rank=range(1, len(top) + 1))[["rank", "root", "nsyn_out", "feeds", "row"]].to_csv(
        fig(f"{stamp}_t4t5_priority.tsv"), sep="\t", index=False)
    print(f"full workbook {full}\nwrote {out}")


if __name__ == "__main__":
    main()
