"""Write a set of tab import files under ONE stamp (David 2026-12-01: "Generate new tab import files with the same date
for clarity"): each named tab of a full workbook, plus any single-tab files given with --also, as
figures/sheets/<stamp>_FAABopticlobetargets-<tab>.xlsx. Contents are copied unchanged (openpyxl load / save).
Usage: export_tabs.py FULL.xlsx TAB [TAB ...] [--also SINGLE_TAB.xlsx ...]"""
import sys

import openpyxl

from faab.config import fig
from faab.partners.sheet import utc_stamp

args = sys.argv[1:]
also = args[args.index("--also") + 1:] if "--also" in args else []
full, tabs = args[0], (args[1:args.index("--also")] if "--also" in args else args[1:])
stamp = utc_stamp()
for tab in tabs:
    wb = openpyxl.load_workbook(full)
    for other in list(wb.worksheets):
        if other.title != tab:
            wb.remove(other)
    out = fig(f"{stamp}_FAABopticlobetargets-{tab}.xlsx")
    wb.save(out)
    print(f"wrote {out}")
for path in also:
    wb = openpyxl.load_workbook(path)
    for ws in wb.worksheets:
        w2 = openpyxl.load_workbook(path)
        for other in list(w2.worksheets):
            if other.title != ws.title:
                w2.remove(other)
        out = fig(f"{stamp}_FAABopticlobetargets-{ws.title}.xlsx")
        w2.save(out)
        print(f"wrote {out}")
