"""Carry the cells people changed on the live sheet since an update's base backup into the update's built workbook.

An update runs on a backup (BASE) and takes a while, and people may keep typing in the live sheet meanwhile.  Before
the built tabs replace the live ones, this takes a new backup (LIVE) and, for every cell whose VALUE differs between
BASE and LIVE, writes the LIVE value into the BUILT workbook.  Rows are matched by root id and columns by header name,
never by row number, because an update moves rows.  A cell is carried only when the built tab holds that root id on
exactly one row (or on exactly one row under the same block title).  Everything else is listed for a decision by hand:
  - rows people added (a root id that the base did not hold)
  - rows people removed
  - cells outside a table's data rows (titles, headers, free notes)
  - cells on a root id the built tab holds several times, or not at all
  - cells where the update itself changed the value, and it is neither the base's nor the live value (both printed,
    the LIVE value wins)
Fills are not carried: they follow the update's rules.  Fill differences are counted so nothing is silent.

Usage: carry_edits.py BASE.xlsx LIVE.xlsx BUILT_FULL.xlsx [--tabs A,B] [--dry-run]
Writes tmp/<stamp>_carried_full.xlsx and prints 'full workbook <path>'."""
import argparse
import datetime
import os
import re
from collections import defaultdict

import openpyxl

from faab.config import TMP
from faab.partners import home_column as HC
from faab.partners.sheet import utc_stamp

ID = re.compile(r"\d{18}")
ID_COLS = ("root_id_orig", "root_id_curr", "root_id")


def norm(v):
    if v is None:
        return ""
    if isinstance(v, datetime.datetime):
        return f"{v:%Y-%m-%d}"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def fill(c):
    f = c.fill.fgColor.rgb if c.fill is not None and c.fill.fill_type == "solid" and isinstance(c.fill.fgColor.rgb, str) else ""
    return "" if f in ("FFFFFFFF", "00000000", "00FFFFFF") else f


def head_name(h):
    """Header names compared across workbooks: every distance header counts as one column."""
    return "distance" if HC.is_dist_header(h) or h in ("distance_columns", "distance_um") else h


def table(ws):
    """Data rows of a tab: list of dict(row, id, title, cols {header name: column}), plus every non-data cell."""
    rows, other, cols, idc, title = [], {}, None, None, ""
    for r in range(1, ws.max_row + 1):
        v = [norm(c.value) for c in ws[r]]
        if "xyz" in v and any(k in v for k in ID_COLS):
            cols = {}
            for j, h in enumerate(v):
                if h:
                    cols.setdefault(head_name(h), j + 1)
            idc = next(cols[k] for k in ID_COLS if k in cols)
            continue
        if cols and idc - 1 < len(v) and ID.fullmatch(v[idc - 1]):
            rows.append(dict(row=r, id=v[idc - 1], title=title, cols=cols))
            continue
        if v and v[0] and not v[0].startswith("inclusion criteria:"):
            title = v[0]
        for j, x in enumerate(v):
            if x:
                other[(r, j + 1)] = x
    return rows, other


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("live")
    ap.add_argument("built")
    ap.add_argument("--tabs", default="", help="comma-separated tab names (default: every tab the three workbooks share)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    B, L = openpyxl.load_workbook(a.base), openpyxl.load_workbook(a.live)
    W = openpyxl.load_workbook(a.built)
    tabs = [t for t in (a.tabs.split(",") if a.tabs else L.sheetnames) if t in B.sheetnames and t in W.sheetnames]
    total = dict(carried=0, same=0, hand=0, fills=0)
    for tab in tabs:
        b, lv, w = B[tab], L[tab], W[tab]
        rb, ob = table(b)
        rl, ol = table(lv)
        rw, _ = table(w)
        # occurrence-aware keys: (id, title, n-th row of that id under that title)
        def keyed(rows):
            seen, out = defaultdict(int), {}
            for x in rows:
                k = (x["id"], x["title"])
                out[(x["id"], x["title"], seen[k])] = x
                seen[k] += 1
            return out
        kb, kl = keyed(rb), keyed(rl)
        by_id = defaultdict(list)
        for x in rw:
            by_id[x["id"]].append(x)
        lines, n = [], dict(carried=0, same=0, hand=0)
        ids_b, ids_l = {x["id"] for x in rb}, {x["id"] for x in rl}
        for i in sorted(ids_l - ids_b):
            x = next(y for y in rl if y["id"] == i)
            lines.append(f"  BY HAND: row added by a person: {i} under {x['title']!r} (live row {x['row']}): "
                         f"{[norm(c.value) for c in lv[x['row']]][:14]}")
            n["hand"] += 1
        for i in sorted(ids_b - ids_l):
            x = next(y for y in rb if y["id"] == i)
            lines.append(f"  BY HAND: row removed by a person: {i} under {x['title']!r} (base row {x['row']})")
            n["hand"] += 1
        for k, xl in kl.items():
            xb = kb.get(k)
            if xb is None:
                if k[0] in ids_b:
                    lines.append(f"  BY HAND: {k[0]} sits under another title on the live tab ({k[1]!r}, live row {xl['row']})")
                    n["hand"] += 1
                continue
            for h, jl in xl["cols"].items():
                jb = xb["cols"].get(h)
                vl = norm(lv.cell(xl["row"], jl).value)
                vb = norm(b.cell(xb["row"], jb).value) if jb else ""
                if vl == vb:
                    continue
                cand = by_id.get(k[0], [])
                if len(cand) > 1:
                    cand = [y for y in cand if y["title"] == k[1]]
                if len(cand) != 1 or h not in cand[0]["cols"]:
                    lines.append(f"  BY HAND: {k[0]} {h}: base {vb!r} -> live {vl!r}; the built tab holds this id on "
                                 f"{len(by_id.get(k[0], []))} rows" + ("" if len(cand) != 1 else f" but has no column {h!r}"))
                    n["hand"] += 1
                    continue
                cell = w.cell(cand[0]["row"], cand[0]["cols"][h])
                vw = norm(cell.value)
                if vw == vl:
                    n["same"] += 1
                    continue
                lines.append(f"  {k[0]} {h}: base {vb!r} -> live {vl!r}" + ("" if vw == vb else f"; THE UPDATE HAD {vw!r} (live value kept)")
                             + f" (built row {cand[0]['row']})")
                cell.value = lv.cell(xl["row"], jl).value
                n["carried"] += 1
        for rc in sorted(set(ob) | set(ol)):
            if ob.get(rc, "") != ol.get(rc, ""):
                lines.append(f"  BY HAND: cell outside the data rows, row {rc[0]} column {rc[1]}: base {ob.get(rc, '')!r} -> live {ol.get(rc, '')!r}")
                n["hand"] += 1
        nf = 0
        for k, xl in kl.items():
            xb = kb.get(k)
            if xb is None:
                continue
            for h, jl in xl["cols"].items():
                jb = xb["cols"].get(h)
                if jb and fill(lv.cell(xl["row"], jl)) != fill(b.cell(xb["row"], jb)):
                    nf += 1
        print(f"{tab}: data rows base {len(rb)} / live {len(rl)} / built {len(rw)}; live edits carried {n['carried']}, already the "
              f"same in the update {n['same']}, left for a decision by hand {n['hand']}; fills people changed (not carried) {nf}")
        print("\n".join(lines) if lines else "  no live edits")
        for k_ in n:
            total[k_] += n[k_]
        total["fills"] += nf
    print(f"total: carried {total['carried']}, already the same {total['same']}, by hand {total['hand']}, fills changed {total['fills']}")
    if a.dry_run:
        print("dry run: nothing written")
        return
    out = os.path.join(TMP, f"{utc_stamp()}_carried_full.xlsx")
    W.save(out)
    print(f"full workbook {out}")


if __name__ == "__main__":
    main()
