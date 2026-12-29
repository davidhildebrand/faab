"""Mark the rows of PRg1toT4T5 to proofread first with a pale pink STATUS cell (FFF0D5E6, a tint of Okabe-Ito reddish
purple; column A light blue stays the photoreceptor-path mark, yellow the update's change mark). Rows are NOT re-sorted.
David 2026-12-22: "focus proofreading on T4T5-2 NEW [rows] ... fit in the same PRg1toT4T5 format but perhaps highlight
the rows in a specific color"; 2026-12-29: "The top 100 of the T4T5-1 should be pink and pink status NEW. For T4T5-2,
use the moving pink targets to pick the top 100 at a given time."

  T4T5-1 block   the FIRST rows whose status is NEW, in sheet order (David 2026-12-29, the same day: "switch pink to
                 the first 100 NEW rows in sheet order"). The update orders the block by photoreceptor-path rows first,
                 then listed distance from the PR group 1 axis, then nsyn_out, so the marks agree with the order and
                 people can work from the top down. Before that the top rows by nsyn_out alone were marked, which
                 left NEW path rows at the top of the block unmarked
  T4T5-2 block   the FIRST rows in sheet order whose status is NEW (main block; its LOW PRIORITY twin is not marked)
                 and that list a contact (T4T5-1_root_id / nsyn, contacts of >= 3) onto a PINK T4T5-1 cell (David
                 2026-12-29: "Switch T4T5-2 pink to the first 100 in sheet order"; until then the rows with the most
                 synapses onto the pink cells were marked, scattered through the block). Places left when fewer rows
                 reach a pink cell go to the next NEW rows in sheet order. As pink T4T5-1 rows leave NEW, the next
                 ones turn pink and the T4T5-2 marks follow them.
Pink on any other status cell of the tab is cleared (a row that left NEW, or fell out of the top), so the marks follow
the sheet at every update (the last step of update_book.py).

  T4T5 block     (the targets) a row whose status is NEW is light purple in column A and its status cell (FFD9D2E9,
                 Google's 'light purple 3'; David 2026-12-29: "Make the NEW targets that are T4/T5 as purple"); a
                 target whose status is anything else loses the purple. Column A stays light blue where it is.
Run on the update's full workbook (tmp/<stamp>_..._full.xlsx). Writes tmp/<stamp>_priority_full.xlsx, the tab alone to
figures/sheets/<stamp>_FAABopticlobetargets-PRg1toT4T5.xlsx, and figures/sheets/<stamp>_t4t5_priority.tsv (the marked
rows of both blocks).
Usage: t4t5_priority.py FULL.xlsx [--top 100] [--dry-run]"""
import argparse
import os
import re

import openpyxl
import pandas as pd
from openpyxl.styles import PatternFill

from faab.config import TMP, fig
from faab.partners.sheet import cell_text as s, utc_stamp

TAB = "PRg1toT4T5"
PINK = "FFF0D5E6"
PURPLE = "FFD9D2E9"  # Google's 'light purple 3': the NEW targets
BLUE = "FFCCE8F8"    # column A's photoreceptor-path / first-target mark
ID = re.compile(r"\d{15,}")


def fill_of(c):
    return c.fill.fgColor.rgb if c.fill is not None and c.fill.fill_type == "solid" else None


def is_pink(c):
    return fill_of(c) == PINK


def ints(t):
    return [int(x) for x in re.findall(r"\d+", t)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("book")
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    wb = openpyxl.load_workbook(a.book)
    ws = wb[TAB]
    hdr, low, rows, status_cells, last_text, targets = None, False, [], [], "", []
    for r in range(1, ws.max_row + 1):
        vals = [s(ws.cell(r, c).value) for c in range(1, ws.max_column + 1)]
        if "root_id_curr" in vals and "status" in vals:
            hdr = {n: j + 1 for j, n in enumerate(vals) if n}
            low = last_text.upper().startswith("LOW PRIORITY")  # the 'LOW PRIORITY' blocks (very large cells) are not marked
            continue
        if not hdr or not vals[hdr["root_id_curr"] - 1].isdigit():
            # the block's title: its 'inclusion criteria: ...' row (2026-12-29, between title and header) is not one
            last_text = next((v for v in vals if v and not v.startswith("inclusion criteria:")), last_text)
            continue
        status_cells.append((r, hdr["status"]))
        hop = vals[hdr["hop"] - 1] if "hop" in hdr else ""
        if hop == "PR+3":
            targets.append((r, hdr["status"], vals[hdr["status"] - 1].strip().upper() == "NEW"))
        if low or hop not in ("T4T5-1", "T4T5-2") or vals[hdr["status"] - 1].strip().upper() != "NEW":
            continue
        fed = ID.findall(vals[hdr["T4T5-1_root_id"] - 1]) if "T4T5-1_root_id" in hdr else []
        rows.append(dict(block=hop, row=r, col=hdr["status"], root=vals[hdr["root_id_curr"] - 1],
                         nsyn_out=(ints(vals[hdr["nsyn_out"] - 1]) or [0])[0], fed=fed,
                         ns=ints(vals[hdr["nsyn"] - 1]) if fed else [], was_pink=is_pink(ws.cell(r, hdr["status"]))))
    R = pd.DataFrame(rows)
    R1 = R[R.block == "T4T5-1"].sort_values("row")  # sheet order = the update's priority order
    top1 = R1.head(a.top)
    pink1 = set(top1.root)
    R2 = R[R.block == "T4T5-2"].copy()
    R2["onto_pink"] = [sum(n for f, n in zip(x.fed, x.ns) if f in pink1) for x in R2.itertuples()]
    # sheet order, rows with a listed contact onto a pink T4T5-1 cell first; places left over go to the next NEW rows
    R2 = R2.assign(no_pink=R2.onto_pink == 0).sort_values(["no_pink", "row"])
    top2 = R2.head(a.top)
    keep = set(zip(top1.row, top1.col)) | set(zip(top2.row, top2.col))
    added = cleared = 0
    for r, c in status_cells:
        cell = ws.cell(r, c)
        if (r, c) in keep:
            if not is_pink(cell):
                cell.fill, added = PatternFill("solid", fgColor=PINK), added + 1
        elif is_pink(cell):
            cell.fill, cleared = PatternFill(fill_type=None), cleared + 1
    if len(top1):
        print(f"{TAB} T4T5-1 block: {len(R1)} NEW rows; the first {len(top1)} in sheet order pink (sheet rows "
              f"{int(top1.row.min())}-{int(top1.row.max())}; nsyn_out {int(top1.nsyn_out.min())}-{int(top1.nsyn_out.max())}; "
              f"{top1.nsyn_out.sum() / max(R1.nsyn_out.sum(), 1):.0%} of the NEW rows' synapses onto the targets); "
              f"{int(top1.was_pink.sum())} were pink already")
    if len(top2):
        print(f"{TAB} T4T5-2 block: {len(R2)} NEW rows, {int((R2.onto_pink > 0).sum())} with a listed contact onto a pink "
              f"T4T5-1 cell; the first {len(top2)} of those in sheet order pink (sheet rows {int(top2.row.min())}-"
              f"{int(top2.row.max())}; synapses onto pink T4T5-1 cells {int(top2.onto_pink.min())}-"
              f"{int(top2.onto_pink.max())}; {int((top2.onto_pink == 0).sum())} without such a contact); "
              f"{int(top2.was_pink.sum())} were pink already")
    print(f"status cells made pink {added}, pink cleared {cleared}")
    # the targets: purple follows the status NEW
    p_set = p_clear = 0
    for r, c, is_new in targets:
        for col in (1, c):
            cell = ws.cell(r, col)
            now = fill_of(cell)
            if is_new and now != PURPLE and not (col == 1 and now == BLUE):
                cell.fill, p_set = PatternFill("solid", fgColor=PURPLE), p_set + 1
            elif not is_new and now == PURPLE:
                cell.fill, p_clear = PatternFill(fill_type=None), p_clear + 1
    print(f"{TAB} T4T5 block: {len(targets)} targets, {sum(1 for t in targets if t[2])} with status NEW (purple); "
          f"cells made purple {p_set}, purple cleared {p_clear}")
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
    marked = pd.concat([top1.assign(onto_pink=""), top2])
    marked = marked.assign(rank=marked.groupby("block").cumcount() + 1)
    marked[["block", "rank", "root", "nsyn_out", "onto_pink", "row"]].to_csv(fig(f"{stamp}_t4t5_priority.tsv"), sep="\t", index=False)
    print(f"full workbook {full}\nwrote {out}")


if __name__ == "__main__":
    main()
