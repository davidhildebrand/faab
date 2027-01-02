"""Plan an update of the live sheet as a short list of in-place edits, instead of replacing whole tabs.

David 2026-12-31: "If few enough changes occur, maybe you could just change cell-by-cell rather than having to do the
massive sheet import/export approach?" ... "let's run the daily refresh under a standing go and build the planner".

An update (update_book.py) reads a backup of the live sheet (BASE) and writes a full workbook (BUILT). This script
compares the two, tab by tab, and writes the difference as Google Sheets batchUpdate requests: rows deleted, rows
moved, rows inserted, cells changed. Nothing is sent anywhere: it only reads the two files and writes a plan file.

How a tab is planned
  1. rows of BASE and BUILT are paired: unchanged rows in order, then unchanged rows that moved, then rows with the
     same 18-digit id (same block title first), then changed title / note lines that sit between paired neighbors;
  2. BASE rows without a partner are deleted, BUILT rows without one are inserted, and of the paired rows the
     fewest possible are moved (all rows outside the longest run that is already in order);
  3. every cell that then still differs is rewritten: value, fill, note, link, bold / italic / underline /
     strikethrough, text color, number format. A cell nobody changed is never touched, so whatever else it carries
     (row height, borders, text wrap) stays.
The requests of one tab are meant to go in ONE batchUpdate call (all or nothing), in the order written.

Kept small (David 2027-01-02: "Make the changes in place when possible ... Even if you execute them slowly over time
that is fine and better than entire tab removals"):
  - a block that is re-sorted gets a temporary last column of row ranks, one sortRange, and the column is deleted
    again, all in one batch, when that is shorter than single moves. Title, header, and note lines never move this way;
  - whole-number columns with many changes are pasted as text runs (pasteData, values only);
  - an id that left every list of a column is taken out of them with one findReplace (regular expression);
  - a partner list that waits (--skip-cols) never gets out of step with its nsyn list ("its synapses onto each of
    them, in that order"): if the waiting list would not pair up with the new nsyn, it is written now.

Self-check: the requests are run on a copy of BASE by a small model of the API (delete / move / insert rows,
updateCells with a field mask). The plan is only written when the result equals BUILT in every compared property.

Usage (venv python):
  sheet_plan.py plan BASE.xlsx BUILT.xlsx [--tabs A,B] [--sheet-ids IDS.json] [--out DIR] [--max-kb 250]
                     [--max-new 150] [--batch-kb 16] [--skip-cols NAME,NAME [--catch-up N]] [--skip-stamps]
      -> <tmp>/<stamp>_sheet_plan.json and <stamp>_sheet_plan_<tab>_p<k>of<n>.json (a changed tab's requests, in
         batches to send in order), a report per tab, and a verdict: 'in place' or 'too big' (more than --max-new
         inserted rows in the book or more than --max-kb of requests: use the whole-tab route for that update)
      --skip-cols: on rows the sheet already has, cells of these columns (the bulky partner id lists) are not
         rewritten. A root that was replaced one for one is swapped in place with one findReplace over those
         columns, which brings most lists up to date; --catch-up N then rewrites at most N of the cells that still
         differ, per tab and run (other ids first, then another order). The rest wait; new rows are written whole
      --skip-stamps: cells whose text differs only in its '(updated <time> UTC)' stamp stay
      IDS.json = {"tab name": numeric sheet id} or {"tab name": {"sheetId": n, "rowCount": r, "columnCount": c}}
      (the live grid, from the spreadsheet's properties: columns are appended first when BUILT is wider); without
      it the requests carry the tab NAME where the id goes
  sheet_plan.py verify AFTER.xlsx BUILT.xlsx [--tabs A,B] [--other BEFORE.xlsx] [--skip-cols NAME,NAME]
      -> after the edits: every planned tab of a new backup against BUILT (values, fills, notes, bold); with
         --other, every other tab against the backup taken before
"""
import argparse
import bisect
import datetime
import difflib
import json
import os
import re
import sys
from collections import defaultdict

import openpyxl

from faab.config import TMP
from faab.partners.sheet import utc_stamp

ID = re.compile(r"\d{18}")
EPOCH = datetime.datetime(1899, 12, 30)
NO_FILL = ("", "FFFFFFFF", "00000000", "00FFFFFF")
NO_COLOR = ("", "FF000000", "00000000")
PROPS = ("value", "fill", "note", "link", "bold", "italic", "underline", "strike", "color", "numfmt")
FIELD = {"value": ["userEnteredValue"],
         "fill": ["userEnteredFormat.backgroundColor", "userEnteredFormat.backgroundColorStyle"],
         "note": ["note"],
         "link": ["userEnteredFormat.textFormat.link"],
         "bold": ["userEnteredFormat.textFormat.bold"],
         "italic": ["userEnteredFormat.textFormat.italic"],
         "underline": ["userEnteredFormat.textFormat.underline"],
         "strike": ["userEnteredFormat.textFormat.strikethrough"],
         "color": ["userEnteredFormat.textFormat.foregroundColor", "userEnteredFormat.textFormat.foregroundColorStyle"],
         "numfmt": ["userEnteredFormat.numberFormat"]}
EMPTY = {"value": None, "fill": "", "note": "", "link": "", "bold": False, "italic": False, "underline": False,
         "strike": False, "color": "", "numfmt": ""}
UNKNOWN = "<unknown: inherited by an inserted row>"


# ---------------------------------------------------------------- reading a workbook into a plain grid

def _rgb(color, none):
    v = color.rgb if color is not None and isinstance(color.rgb, str) else ""
    return "" if v in none else v


def _value(v):
    if isinstance(v, datetime.datetime):
        return v
    if isinstance(v, datetime.date):
        return datetime.datetime(v.year, v.month, v.day)
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return int(v) if float(v).is_integer() else float(v)
    return str(v)


def cell_props(c):
    f = c.font
    link = c.hyperlink.target if c.hyperlink is not None and c.hyperlink.target else ""
    fmt = c.number_format or ""
    return {"value": _value(c.value),
            "fill": _rgb(c.fill.fgColor, NO_FILL) if c.fill is not None and c.fill.fill_type == "solid" else "",
            "note": c.comment.text if c.comment is not None else "",
            "link": link,
            "bold": bool(f.b), "italic": bool(f.i),
            # a link is always underlined and link-colored by the sheet itself: not compared, not written
            "underline": bool(f.u) and not link, "strike": bool(f.strike),
            "color": "" if link else _rgb(f.color, NO_COLOR),
            "numfmt": "" if fmt == "General" else fmt}


def is_empty(p):
    return p["value"] in (None, "") and not p["fill"] and not p["note"]


def read_grid(ws):
    """rows of cell property dicts, up to the last row that holds a value, a fill, or a note; width = max_column"""
    rows = [[cell_props(c) for c in row] for row in ws.iter_rows()]
    while rows and all(is_empty(p) for p in rows[-1]):
        rows.pop()
    return rows


def pad(rows, width):
    for r in rows:
        r.extend(dict(EMPTY) for _ in range(width - len(r)))
    return rows


def sig(row):
    return tuple(tuple(repr(p[k]) for k in PROPS) for p in row)


ID_COLS = ("root_id_orig", "root_id_curr", "root_id")


def row_keys(rows):
    """per row: the id that names the row (its root_id_orig, else root_id_curr / root_id, under the header line in
    force: a line with 'xyz' and an id column), None for titles, headers, and notes; and whether it is a header.
    A tab without such a header (TwigSub): the first cell that is an 18-digit id. Never just 'the first id in the
    row': partner columns left of root_id_orig hold ids that many rows share"""
    keys, heads, idc = [], [], None
    for r in rows:
        vals = [p["value"].strip() if isinstance(p["value"], str) else None for p in r]
        if "xyz" in vals and any(k in vals for k in ID_COLS):
            idc = next(vals.index(k) for k in ID_COLS if k in vals)
            keys.append(None)
            heads.append(True)
            continue
        heads.append(False)
        if idc is None:
            keys.append(next((v for v in vals if v and ID.fullmatch(v)), None))
        else:
            v = vals[idc] if idc < len(vals) else None
            keys.append(v if v and ID.fullmatch(v) else None)
    return keys, heads


def first_text(row):
    v = row[0]["value"] if row else None
    return v if isinstance(v, str) else ""


# ---------------------------------------------------------------- pairing rows

def pair_rows(A, B):
    """{index in A: index in B}, one to one"""
    sa, sb = [sig(r) for r in A], [sig(r) for r in B]
    m = {}
    for blk in difflib.SequenceMatcher(None, sa, sb, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            m[blk.a + k] = blk.b + k
    used = set(m.values())
    blank_a = [all(is_empty(p) for p in r) for r in A]
    blank_b = [all(is_empty(p) for p in r) for r in B]
    # unchanged rows that moved
    left = defaultdict(list)
    for j, s in enumerate(sb):
        if j not in used and not blank_b[j]:
            left[s].append(j)
    for i, s in enumerate(sa):
        if i not in m and not blank_a[i] and left.get(s):
            j = left[s].pop(0)
            m[i] = j
            used.add(j)

    # rows with the same id: under the same block title first, then anywhere
    (ka, ha), (kb, hb) = row_keys(A), row_keys(B)

    def titles(rows, keys, heads):
        out, t = [], ""
        for r, k, h in zip(rows, keys, heads):
            if k is None and not h and first_text(r) and not first_text(r).startswith("inclusion criteria:"):
                t = re.sub(r"\d+", "#", first_text(r))  # a title's counts change from day to day
            out.append(t)
        return out
    ta, tb = titles(A, ka, ha), titles(B, kb, hb)
    for with_title in (True, False):
        left = defaultdict(list)
        for j in range(len(B)):
            if j not in used and kb[j]:
                left[(kb[j], tb[j] if with_title else "")].append(j)
        for i in range(len(A)):
            k = (ka[i], ta[i] if with_title else "")
            if i not in m and ka[i] and left.get(k):
                j = left[k].pop(0)
                m[i] = j
                used.add(j)
    # changed lines without an id (titles, criteria lines) that sit next to a paired neighbor
    changed = True
    while changed:
        changed = False
        for i in range(len(A)):
            if i in m or ka[i] or blank_a[i]:
                continue
            for d in (-1, 1):
                j = m.get(i + d)
                if j is None:
                    continue
                j -= d
                if 0 <= j < len(B) and j not in used and not kb[j] and not blank_b[j]:
                    m[i] = j
                    used.add(j)
                    changed = True
                    break
    return m


def longest_increasing(seq):
    """positions (indexes into seq) of one longest strictly increasing subsequence"""
    tails, tails_pos, prev = [], [], [None] * len(seq)
    for p, x in enumerate(seq):
        k = bisect.bisect_left(tails, x)
        if k == len(tails):
            tails.append(x)
            tails_pos.append(p)
        else:
            tails[k] = x
            tails_pos[k] = p
        prev[p] = tails_pos[k - 1] if k else None
    out, p = [], tails_pos[-1] if tails_pos else None
    while p is not None:
        out.append(p)
        p = prev[p]
    return set(out)


# ---------------------------------------------------------------- requests

def rgb_color(argb):
    """0..1 floats that come back as the same 8-bit color whether the sheet rounds or truncates them (a plain
    x / 255 to four places came back one step darker in the 2026-12-31 test: E8 -> E7)"""
    def ch(i):
        x = int(argb[i:i + 2], 16)
        return 0.0 if x == 0 else 1.0 if x == 255 else round((x + 0.25) / 255, 5)
    return {"red": ch(2), "green": ch(4), "blue": ch(6)}


def number_format(fmt):
    if re.search(r"[ymd]", fmt.replace('"-"', "").lower()) and not re.search(r"[0#]", fmt):
        return {"type": "DATE", "pattern": fmt}
    if fmt == "@":
        return {"type": "TEXT"}
    return {"type": "NUMBER", "pattern": fmt}


def cell_data(p, props):
    """the CellData for these properties of a cell (a property left out of it is cleared by the field mask)"""
    d, fmt, tf = {}, {}, {}
    for k in props:
        v = p[k]
        if k == "value" and v is not None and v != "":
            if isinstance(v, bool):
                d["userEnteredValue"] = {"boolValue": v}
            elif isinstance(v, datetime.datetime):
                d["userEnteredValue"] = {"numberValue": round((v - EPOCH).total_seconds() / 86400, 6)}
            elif isinstance(v, (int, float)):
                d["userEnteredValue"] = {"numberValue": v}
            elif v.startswith("="):
                d["userEnteredValue"] = {"formulaValue": v}
            else:
                d["userEnteredValue"] = {"stringValue": v}
        elif k == "fill" and v:
            fmt["backgroundColorStyle"] = {"rgbColor": rgb_color(v)}
        elif k == "note" and v:
            d["note"] = v
        elif k == "link" and v:
            tf["link"] = {"uri": v}
        elif k in ("bold", "italic", "underline") and v:
            tf[k] = True
        elif k == "strike" and v:
            tf["strikethrough"] = True
        elif k == "color" and v:
            tf["foregroundColorStyle"] = {"rgbColor": rgb_color(v)}
        elif k == "numfmt" and v:
            fmt["numberFormat"] = number_format(v)
    if tf:
        fmt["textFormat"] = tf
    if fmt:
        d["userEnteredFormat"] = fmt
    return d


def mask(props):
    return ",".join(f for k in PROPS if k in props for f in FIELD[k])


def write_cells(sheet, r0, c0, grid, props):
    """one request that writes these properties of a block of cells (grid = rows of CellData): repeatCell when all
    the cells get the same thing (a row re-colored, a column of one date), else updateCells"""
    flat = [cd for row in grid for cd in row]
    if len(flat) >= 2 and flat[0] and all(cd == flat[0] for cd in flat):  # clearing stays with updateCells (tested)
        return {"repeatCell": {"range": {"sheetId": sheet, "startRowIndex": r0, "endRowIndex": r0 + len(grid),
                                         "startColumnIndex": c0, "endColumnIndex": c0 + len(grid[0])},
                               "cell": flat[0], "fields": mask(props)}}
    return {"updateCells": {"start": {"sheetId": sheet, "rowIndex": r0, "columnIndex": c0},
                            "rows": [{"values": row} for row in grid], "fields": mask(props)}}


def runs(indexes):
    """[(start, end)] of consecutive integers (end exclusive)"""
    out = []
    for i in sorted(indexes):
        if out and out[-1][1] == i:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return [tuple(x) for x in out]


def col_names(rows):
    """per row: {column index: header name} of the header line in force above it"""
    out, names = [], {}
    for r in rows:
        vals = [p["value"].strip() if isinstance(p["value"], str) else None for p in r]
        if "xyz" in vals and any(k in vals for k in ID_COLS):
            names = {c: v for c, v in enumerate(vals) if v}
        out.append(names)
    return out


STAMP = re.compile(r"\(updated \d{4}-\d\d-\d\d \d\d:\d\d UTC\)")


def only_stamp(a, b):
    """two cells that differ only in the '(updated <time> UTC)' part of their text (block title lines)"""
    return (isinstance(a["value"], str) and isinstance(b["value"], str) and a["value"] != b["value"]
            and STAMP.sub("", a["value"]) == STAMP.sub("", b["value"])
            and all(a[k] == b[k] for k in PROPS if k != "value"))


def ids_of(p):
    return ID.findall(p["value"]) if isinstance(p["value"], str) else []


def id_swaps(A, B, m, names, skip, width):
    """({old id: new id}, [column runs]) for the skipped list columns: roots that were replaced one for one in the
    lists (David 2026-12-31: "Slowly fix the 679 cells with older roots"; 13 changed roots explained 616 of them).
    One findReplace per changed root then brings every list that names it up to date, without sending the lists.
    A swap is only used when it is safe over the whole column range: the old id appears nowhere in BUILT's cells
    there, each old id has one new id, no new id is itself an old id, and a cell outside the skipped columns that
    holds the old id must come out exactly as BUILT has it"""
    cols = sorted({c for nm in names for c, h in nm.items() if h in skip})
    if not cols:
        return {}, []
    cand = defaultdict(set)
    for i, j in m.items():
        for c in cols:
            if names[j].get(c) in skip and A[i][c]["value"] != B[j][c]["value"]:
                ta, tb = ids_of(A[i][c]), ids_of(B[j][c])
                gone, new = set(ta) - set(tb), set(tb) - set(ta)
                if len(ta) == len(tb) and len(gone) == 1 and len(new) == 1:
                    cand[next(iter(gone))].add(next(iter(new)))
    swaps = {x: next(iter(ys)) for x, ys in cand.items() if len(ys) == 1}
    in_b = {t for r in B for c in cols for t in ids_of(r[c])}
    swaps = {x: y for x, y in swaps.items() if x not in in_b and y not in swaps}
    # 2027-01-02: two lists of one id each can differ because one partner left and another joined; such a pair is no
    # replaced root. A swap must be right in EVERY list that names the old id: BUILT has the new one there, and the
    # list does not hold it already (a first version would have renamed CT1 to an unrelated cell)
    for i, j in m.items():
        for c in cols:
            ta = set(ids_of(A[i][c]))
            for x in [x for x in ta if x in swaps]:
                if swaps[x] in ta or swaps[x] not in ids_of(B[j][c]):
                    del swaps[x]
    for i, j in m.items():  # cells of these columns under another header: must come out as BUILT has them
        for c in cols:
            if names[j].get(c) not in skip and isinstance(A[i][c]["value"], str):
                for x in [x for x in swaps if x in A[i][c]["value"]]:
                    if A[i][c]["value"].replace(x, swaps[x]) != B[j][c]["value"]:
                        del swaps[x]
    return swaps, runs(cols)


def swapped(value, swaps):
    for x, y in swaps.items():
        if x in value:
            value = value.replace(x, y)
    return value


PAIR = {"T4T5-1": "T4T5_root_id", "notT4T5-1": "T4T5_root_id", "T4T5-2": "T4T5-1_root_id",
        "PR+2": "hop1_root_id"}   # hop -> the list its nsyn cell counts, one number per listed id


def counts_of(p):
    return [x.strip() for x in str("" if p["value"] is None else p["value"]).split(",") if x.strip()]


def out_of_step(a, rowB, names, c):
    """would list cell `a` (left as it is in column c) stand next to an nsyn list that counts other ids?"""
    at = {h: k for k, h in names.items()}
    if "hop" not in at or "nsyn" not in at or PAIR.get(str(rowB[at["hop"]]["value"] or "").strip()) != names.get(c):
        return False
    ns, old, new = counts_of(rowB[at["nsyn"]]), ids_of(a), ids_of(rowB[c])
    return len(new) == len(ns) and (len(old) != len(ns) or dict(zip(old, ns)) != dict(zip(new, ns)))


def drop_rx(x):
    return f"{x}, |, {x}|^{x}$"


def dropped(value, gone):
    for x in gone:
        if value and x in value:
            value = re.sub(drop_rx(x), "", value)
    return value or None


def id_drops(A, B, m, names, skip, least=3):
    """{column: {id: end row}}: ids that left every list of a skipped column down to that BUILT row (exclusive) and
    that at least `least` paired rows still name there. One findReplace takes each of them out"""
    out = {}
    for c in sorted({c for nm in names for c, h in nm.items() if h in skip}):
        first, hits = {}, defaultdict(list)
        for j, r in enumerate(B):
            for x in ids_of(r[c]):
                first.setdefault(x, j)
        for i, j in m.items():
            for x in set(ids_of(A[i][c])) - set(ids_of(B[j][c])):
                hits[x].append(j)
        for x, js in hits.items():
            end = first.get(x, len(B))
            ok = [j for j in js if j < end]
            # above `end` the id may only stand in list cells of the skipped columns
            if len(ok) >= least and all(names[j].get(c) in skip for j in ok):
                out.setdefault(c, {})[x] = end
    return out


def sort_block(sheet, lo, order, col):
    """requests that put rows lo.. into `order` (order[k] = new place of the k-th row, from 0) through a temporary
    column `col` (one past the grid): append it, paste the ranks, sort, delete it. Sent in one batch"""
    hi = lo + len(order)
    return [{"appendDimension": {"sheetId": sheet, "dimension": "COLUMNS", "length": 1}},
            {"pasteData": {"coordinate": {"sheetId": sheet, "rowIndex": lo, "columnIndex": col},
                           "data": "\n".join(str(n + 1) for n in order), "type": "PASTE_VALUES", "delimiter": "\t"}},
            {"sortRange": {"range": {"sheetId": sheet, "startRowIndex": lo, "endRowIndex": hi, "startColumnIndex": 0,
                                     "endColumnIndex": col + 1},
                           "sortSpecs": [{"dimensionIndex": col, "sortOrder": "ASCENDING"}]}},
            {"deleteDimension": {"range": {"sheetId": sheet, "dimension": "COLUMNS", "startIndex": col,
                                           "endIndex": col + 1}}}]


def jbytes(x):
    return len(json.dumps(x, ensure_ascii=False, separators=(",", ":")))


def moves_for(cur, target, sheet, dim, st):
    """moveDimension requests that turn the row order `cur` into `target` (the same rows), fewest rows moved"""
    req, cur = [], list(cur)
    rank = {i: n for n, i in enumerate(cur)}
    keep = longest_increasing([rank[i] for i in target])
    k = 0
    while k < len(target):
        if k in keep:
            k += 1
            continue
        n = 1                                          # a run that is consecutive on the sheet and in BUILT
        while k + n < len(target) and (k + n) not in keep and rank[target[k + n]] == rank[target[k + n - 1]] + 1:
            n += 1
        block = target[k:k + n]
        s = cur.index(block[0])
        assert cur[s:s + n] == block, "a moved run is no longer in one piece"
        d = cur.index(target[k - 1]) + 1 if k else 0   # right after the row that precedes it in BUILT
        if d not in (s, s + n):
            req.append({"moveDimension": {"source": dim(s, s + n), "destinationIndex": d}})
            st["rows moved"] += n
            st["moves"] += 1
            del cur[s:s + n]
            d = d if d < s else d - n
            cur[d:d] = block
        k += n
    assert cur == target, "the moves do not give BUILT's order"
    return req


def order_rows(A, cur, target, sheet, dim, st, grid_cols):
    """requests that turn the row order `cur` into `target`. With the grid's width known, rows that change block are
    moved, and each block (the rows between two lines that are no data row) is then moved or sorted, whichever is
    shorter; else, or when those lines change order, single moves only"""
    plain_st = defaultdict(int)
    plain = moves_for(cur, target, sheet, dim, plain_st)
    keys, _ = row_keys(A)
    lines = [i for i in cur if keys[i] is None]
    best, best_st = plain, plain_st
    if grid_cols and len(plain) > 20 and lines == [i for i in target if keys[i] is None]:
        def split(rows):
            out, at = {None: []}, None
            for i in rows:
                if keys[i] is None:
                    at = i
                    out[at] = []
                else:
                    out[at].append(i)
            return out
        goal, have, req, s2, now = split(target), split(cur), [], defaultdict(int), list(cur)
        home = {i: b for b, rows in goal.items() for i in rows}
        for b, rows in have.items():
            for i in rows:
                if home[i] != b:                       # to the top of its new block; the block's own order comes next
                    s = now.index(i)
                    d = now.index(home[i]) + 1 if home[i] is not None else 0
                    req.append({"moveDimension": {"source": dim(s, s + 1), "destinationIndex": d}})
                    s2["rows moved"] += 1
                    s2["moves"] += 1
                    now.pop(s)
                    now.insert(d if d < s else d - 1, i)
        have = split(now)
        for b in goal:
            if have[b] == goal[b]:
                continue
            n0 = next(n for n in range(len(goal[b])) if have[b][n] != goal[b][n])
            n1 = next(n for n in range(len(goal[b]), 0, -1) if have[b][n - 1] != goal[b][n - 1])
            old, new = have[b][n0:n1], goal[b][n0:n1]
            lo = now.index(old[0])
            assert now[lo:lo + len(old)] == old
            place = {i: n for n, i in enumerate(new)}
            s_req = sort_block(sheet, lo, [place[i] for i in old], grid_cols)
            s3 = defaultdict(int)
            m_req = moves_for(old, new, sheet, lambda s, e, lo=lo: dim(s + lo, e + lo), s3)
            for r in m_req:
                r["moveDimension"]["destinationIndex"] += lo
            if jbytes(m_req) <= jbytes(s_req):
                req += m_req
                for k_, v in s3.items():
                    s2[k_] += v
            else:
                req += s_req
                s2["blocks re-sorted"] += 1
                s2["rows in re-sorted blocks"] += len(old)
            now[lo:lo + len(old)] = new
        assert now == target, "the block sorts do not give BUILT's order"
        if jbytes(req) < jbytes(plain):
            best, best_st = req, s2
    for k_, v in best_st.items():
        st[k_] += v
    return best


def paste_runs(todo, B, c, join=40, least=6):
    """runs [s, e) of BUILT rows of column c to paste as whole numbers: every cell in them is a whole number or blank
    in BUILT, a blank is never a change (pasting a blank may or may not clear), only values differ"""
    def good(j):
        v = B[j][c]["value"]
        if j in todo:
            return todo[j] == ("value",) and isinstance(v, int) and not isinstance(v, bool)
        return v is None or (isinstance(v, int) and not isinstance(v, bool))
    out = []
    for j in sorted(j for j in todo if good(j)):
        if out and j - out[-1][1] < join and all(good(k) for k in range(out[-1][1], j)):
            out[-1][1] = j + 1
            out[-1][2] += 1
        else:
            out.append([j, j + 1, 1])
    return [(s, e) for s, e, n in out if n >= least]


def plan_tab(A, B, sheet, skip=(), stamps=False, catch_up=0, grid_cols=0):
    """(requests, stats, pairing, target) that turn grid A into the target: B, except that
    - on paired rows the cells of the columns named in `skip` (bulky lists of partner ids) are not rewritten: roots
      replaced one for one are swapped in place by findReplace (id_swaps), and of the cells that then still differ
      from B at most `catch_up` are written whole (those with other ids first, then those only in another order);
    - with `stamps`, cells whose text differs only in its '(updated <time> UTC)' stamp stay"""
    width = max([len(r) for r in A + B] or [0])
    A, B = pad(A, width), pad(B, width)
    m = pair_rows(A, B)
    req, st = [], defaultdict(int)
    swaps, swap_cols, after, drops = {}, [], {}, {}  # after: {(row in A, column): the cell once the swaps ran}
    if skip or stamps:
        names = col_names(B)
        if skip:
            swaps, swap_cols = id_swaps(A, B, m, names, skip, width)
            in_swap = {c for s, e in swap_cols for c in range(s, e)}
            SA = [[{**p, "value": swapped(p["value"], swaps)} if c in in_swap and isinstance(p["value"], str) else p
                   for c, p in enumerate(r)] for r in A] if swaps else A
            drops = id_drops(SA, B, m, names, skip)
        cols = {c for s, e in swap_cols for c in range(s, e)}
        later = []
        for i, j in m.items():
            for c in range(width):
                a = A[i][c]
                if swaps and c in cols and isinstance(a["value"], str) and swapped(a["value"], swaps) != a["value"]:
                    after[(i, c)] = a = {**a, "value": swapped(a["value"], swaps)}
                gone = [x for x, end in drops.get(c, {}).items() if j < end]
                if gone and isinstance(a["value"], str) and dropped(a["value"], gone) != a["value"]:
                    after[(i, c)] = a = {**a, "value": dropped(a["value"], gone)}
                if a == B[j][c]:
                    if (i, c) in after:
                        st["list cells made current by replacing or dropping an id"] += 1
                    continue
                if names[j].get(c) in skip:
                    same_ids = set(ids_of(a)) == set(ids_of(B[j][c])) and len(ids_of(a)) == len(ids_of(B[j][c]))
                    later.append((not out_of_step(a, B[j], names[j], c), same_ids, j, c, i, a))
                elif stamps and only_stamp(a, B[j][c]):
                    B[j][c] = dict(a)
                    st["title lines with only a new time stamp, left"] += 1
        later.sort(key=lambda x: x[:4])
        urgent = sum(not x[0] for x in later)
        for n, (waits, same_ids, j, c, i, a) in enumerate(later):
            if not waits:
                st["list cells rewritten (to stay in step with nsyn)"] += 1
                continue
            if n < urgent + catch_up:
                st["list cells rewritten (catch-up)"] += 1
                continue
            B[j][c] = dict(a)
            st["list cells with current ids in another order, left" if same_ids
               else "list cells with older ids, left for later"] += 1

    def dim(s, e):
        return {"sheetId": sheet, "dimension": "ROWS", "startIndex": s, "endIndex": e}
    # 1. deletes, from the bottom up
    for s, e in reversed(runs(i for i in range(len(A)) if i not in m)):
        req.append({"deleteDimension": {"range": dim(s, e)}})
        st["rows deleted"] += e - s
    # 2. moves: the paired rows in BUILT order; those outside the longest run already in order move
    cur = sorted(m)                                   # the surviving BASE rows, in sheet order
    target = sorted(m, key=lambda i: m[i])            # the same rows in BUILT order
    req += order_rows(A, cur, target, sheet, dim, st, grid_cols)
    # 3. inserts, top down: each new row lands on its BUILT row number
    new = [j for j in range(len(B)) if j not in set(m.values())]
    for s, e in runs(new):
        req.append({"insertDimension": {"range": dim(s, e), "inheritFromBefore": s > 0}})
        st["rows inserted"] += e - s
    # 4. cells: a new row is written whole; elsewhere only the properties that differ, in column runs
    back = {j: i for i, j in m.items()}
    for s, e in runs(new):
        rows = []
        for j in range(s, e):
            rows.append({"values": [cell_data(B[j][c], PROPS) for c in range(width)]})
            st["cells written in new rows"] += sum(1 for c in range(width) if B[j][c] != EMPTY)
        req.append({"updateCells": {"start": {"sheetId": sheet, "rowIndex": s, "columnIndex": 0},
                                    "rows": rows, "fields": mask(PROPS)}})
    # 3b. one find-and-replace per root that was replaced one for one, over the list columns only
    for x, y in swaps.items():
        for s, e in swap_cols:
            req.append({"findReplace": {"find": x, "replacement": y, "matchCase": True, "matchEntireCell": False,
                                        "searchByRegex": False, "includeFormulas": False,
                                        "range": {"sheetId": sheet, "startColumnIndex": s, "endColumnIndex": e}}})
        st["roots replaced in the lists (find and replace)"] += 1
    for c, xs in drops.items():
        for x, end in xs.items():
            req.append({"findReplace": {"find": drop_rx(x), "replacement": "", "matchCase": True,
                                        "matchEntireCell": False, "searchByRegex": True, "includeFormulas": False,
                                        "range": {"sheetId": sheet, "startRowIndex": 0, "endRowIndex": end,
                                                  "startColumnIndex": c, "endColumnIndex": c + 1}}})
            st["ids dropped from the lists (find and replace)"] += 1
    todo = defaultdict(dict)                           # column -> {row in BUILT: tuple of differing properties}
    for j in range(len(B)):
        if j not in back:
            continue
        a = [after.get((back[j], c), p) for c, p in enumerate(A[back[j]])]
        for c in range(width):
            diff = tuple(k_ for k_ in PROPS if a[c][k_] != B[j][c][k_])
            if diff:
                todo[c][j] = diff
                st["cells changed"] += 1
                for k_ in diff:
                    st[f"  {k_}"] += 1
    for c in sorted(todo):                             # columns of whole numbers with many changes: pasted
        for s, e in paste_runs(todo[c], B, c):
            req.append({"pasteData": {"coordinate": {"sheetId": sheet, "rowIndex": s, "columnIndex": c},
                                      "data": "\n".join("" if B[j][c]["value"] is None else str(B[j][c]["value"])
                                                        for j in range(s, e)),
                                      "type": "PASTE_VALUES", "delimiter": "\t"}})
            st["numbers pasted in runs"] += sum(1 for j in range(s, e) if j in todo[c])
            for j in range(s, e):
                todo[c].pop(j, None)
    # side-by-side cells of one row with the same change (a whole row re-colored, a label and its SeaTable copy) go
    # in one request; the rest go in runs down each column
    by_row = defaultdict(dict)
    for c in todo:
        for j, props in todo[c].items():
            by_row[j][c] = props
    for j in sorted(by_row):
        cs = sorted(by_row[j])
        k = 0
        while k < len(cs):
            n = 1
            while k + n < len(cs) and cs[k + n] == cs[k] + n and by_row[j][cs[k + n]] == by_row[j][cs[k]]:
                n += 1
            if n >= 2:
                props = by_row[j][cs[k]]
                req.append(write_cells(sheet, j, cs[k], [[cell_data(B[j][c], props) for c in cs[k:k + n]]], props))
                for c in cs[k:k + n]:
                    del todo[c][j]
            k += n
    for c in sorted(todo):
        js = sorted(todo[c])
        k = 0
        while k < len(js):
            n = 1
            while k + n < len(js) and js[k + n] == js[k] + n and todo[c][js[k + n]] == todo[c][js[k]]:
                n += 1
            props = todo[c][js[k]]
            req.append(write_cells(sheet, js[k], c, [[cell_data(B[j][c], props)] for j in js[k:k + n]], props))
            k += n
    return req, dict(st), m, B


# ---------------------------------------------------------------- a small model of the API, for the self-check

def simulate(A, req, width, grid_cols=0):
    extra = None
    g = [[as_written(p) for p in r] for r in pad([list(r) for r in A], width)]
    for r in req:
        (op, body), = r.items()
        if op == "appendDimension":
            assert body["dimension"] == "COLUMNS" and body["length"] == 1 and extra is None, body
            extra = {}                                 # row -> what the temporary column holds
        elif op == "deleteDimension" and body["range"]["dimension"] == "COLUMNS":
            assert extra is not None and body["range"]["startIndex"] == grid_cols, body
            extra = None
        elif op == "pasteData":
            assert body["type"] == "PASTE_VALUES" and body["delimiter"] == "\t" and "\t" not in body["data"], body
            r0, c0 = body["coordinate"]["rowIndex"], body["coordinate"]["columnIndex"]
            for k, x in enumerate(body["data"].split("\n")):
                if extra is not None:
                    assert c0 == grid_cols
                    extra[r0 + k] = int(x)
                elif x == "":
                    assert g[r0 + k][c0]["value"] is None, "a blank is pasted over a value"
                else:
                    g[r0 + k][c0]["value"] = int(x)
        elif op == "sortRange":
            rg, (spec,) = body["range"], body["sortSpecs"]
            s, e = rg["startRowIndex"], rg["endRowIndex"]
            assert spec["dimensionIndex"] == grid_cols == rg["endColumnIndex"] - 1 and rg["startColumnIndex"] == 0
            assert sorted(extra) == list(range(s, e)) and sorted(extra.values()) == list(range(1, e - s + 1)), "bad ranks"
            g[s:e] = [g[j] for j in sorted(range(s, e), key=lambda j: extra[j])]
        elif op == "deleteDimension":
            del g[body["range"]["startIndex"]:body["range"]["endIndex"]]
        elif op == "moveDimension":
            s, e, d = body["source"]["startIndex"], body["source"]["endIndex"], body["destinationIndex"]
            assert 0 <= s < e <= len(g) and not s < d < e, f"bad move {body}"
            block = g[s:e]
            del g[s:e]
            d = d if d <= s else d - (e - s)           # the destination is given in the numbering BEFORE the move
            g[d:d] = block
        elif op == "insertDimension":
            s, e = body["range"]["startIndex"], body["range"]["endIndex"]
            assert 0 <= s <= len(g), f"bad insert {body}"
            g[s:s] = [[{k: UNKNOWN for k in PROPS} for _ in range(width)] for _ in range(e - s)]
        elif op == "findReplace":
            assert body["matchCase"] and not body["matchEntireCell"], body
            rg = body["range"]
            if body["searchByRegex"]:
                for row in g[rg["startRowIndex"]:rg["endRowIndex"]]:
                    for c in range(rg["startColumnIndex"], min(rg["endColumnIndex"], len(row))):
                        if isinstance(row[c]["value"], str):
                            row[c]["value"] = re.sub(body["find"], body["replacement"], row[c]["value"]) or None
                continue
            for row in g:
                for c in range(rg["startColumnIndex"], min(rg["endColumnIndex"], len(row))):
                    if isinstance(row[c]["value"], str) and body["find"] in row[c]["value"]:
                        row[c]["value"] = row[c]["value"].replace(body["find"], body["replacement"])
        elif op in ("updateCells", "repeatCell"):
            fields = set(body["fields"].split(","))
            props = [k for k in PROPS if set(FIELD[k]) <= fields]
            assert {f for k in props for f in FIELD[k]} == fields, f"field mask not understood: {body['fields']}"
            if op == "repeatCell":
                rg = body["range"]
                for j in range(rg["startRowIndex"], rg["endRowIndex"]):
                    for c in range(rg["startColumnIndex"], rg["endColumnIndex"]):
                        g[j][c].update(from_cell_data(body["cell"], props))
                continue
            r0, c0 = body["start"]["rowIndex"], body["start"]["columnIndex"]
            for dr, row in enumerate(body["rows"]):
                for dc, cd in enumerate(row["values"]):
                    g[r0 + dr][c0 + dc].update(from_cell_data(cd, props))
        else:
            raise AssertionError(f"unknown request {op}")
    return g


def from_cell_data(cd, props):
    fmt = cd.get("userEnteredFormat", {})
    tf = fmt.get("textFormat", {})
    out = {}
    for k in props:
        if k == "value":
            v = cd.get("userEnteredValue")
            out[k] = None if v is None else next(iter(v.values()))
        elif k == "fill":
            out[k] = fmt.get("backgroundColorStyle", {}).get("rgbColor")
        elif k == "note":
            out[k] = cd.get("note", "")
        elif k == "link":
            out[k] = tf.get("link", {}).get("uri", "")
        elif k in ("bold", "italic", "underline"):
            out[k] = bool(tf.get(k))
        elif k == "strike":
            out[k] = bool(tf.get("strikethrough"))
        elif k == "color":
            out[k] = tf.get("foregroundColorStyle", {}).get("rgbColor")
        elif k == "numfmt":
            out[k] = fmt.get("numberFormat")
    return out


def as_written(p):
    """a grid cell in the form the model holds after a write (so both sides compare alike)"""
    return from_cell_data(cell_data(p, PROPS), PROPS)


def same_after(A, B, req, grid_cols=0):
    width = max([len(r) for r in A + B] or [0])
    g = simulate(A, req, width, grid_cols)
    B = pad(B, width)
    if len(g) != len(B):
        return f"{len(g)} rows after the requests, BUILT has {len(B)}"
    for j, (x, y) in enumerate(zip(g, B)):
        for c in range(width):
            want = as_written(y[c])
            if x[c] != want:
                return f"row {j + 1} column {c + 1}: after the requests {x[c]}, BUILT {want}"
    return ""


# ---------------------------------------------------------------- commands

def cmd_plan(a):
    WA, WB = openpyxl.load_workbook(a.base), openpyxl.load_workbook(a.built)
    ids = json.load(open(a.sheet_ids)) if a.sheet_ids else {}
    tabs = [t for t in (a.tabs.split(",") if a.tabs else WB.sheetnames) if t in WA.sheetnames and t in WB.sheetnames]
    for t in WB.sheetnames:
        if t not in WA.sheetnames:
            print(f"{t}: only in BUILT (a new tab is not planned here)")
    for t in WA.sheetnames:
        if t not in WB.sheetnames:
            print(f"{t}: only in BASE (left alone)")
    stamp, out, total_kb, total_new, files = utc_stamp(), {}, 0.0, 0, {}
    skip = {x.strip() for x in a.skip_cols.split(",") if x.strip()}
    for t in tabs:
        A, B = read_grid(WA[t]), read_grid(WB[t])
        # blank rows above a tab's first line stay (David 2026-12-31: "Keep all blank first rows. I added those ...
        # If someone accidentally types when opening a sheet, it often goes on the first row")
        lead_a, lead_b = (next((n for n, r in enumerate(g) if not all(is_empty(p) for p in r)), 0) for g in (A, B))
        if lead_b < lead_a:
            B = [[dict(p) for p in r] for r in A[:lead_a - lead_b]] + B  # as they are on the sheet, format and all
            print(f"{t}: BUILT lost {lead_a - lead_b} blank first row(s); kept in the plan")
        info = ids.get(t, t)
        sheet = info["sheetId"] if isinstance(info, dict) else info
        # the temporary rank column sits right of the grid (known from the tab ids file; 0 = no sorts)
        cols = max([info["columnCount"]] + [len(r) for r in A + B]) if isinstance(info, dict) else 0
        req, st, _, target = plan_tab([list(r) for r in A], [list(r) for r in B], sheet, skip, a.skip_stamps,
                                      a.catch_up, cols)
        if not req:
            print(f"{t}: no change ({len(A)} rows)" + "".join(f"; {k} {v}" for k, v in st.items()))
            continue
        bad = same_after(A, target, req, cols)
        if bad:
            sys.exit(f"{t}: SELF-CHECK FAILED, no plan written: {bad}")
        if isinstance(info, dict):  # the live grid: wide and long enough for the plan?
            width = max(len(r) for r in A + B)
            if len(A) > info["rowCount"]:
                sys.exit(f"{t}: BASE has {len(A)} rows, the live tab only {info['rowCount']}: the tab ids file is stale")
            if width > info["columnCount"]:
                req.insert(0, {"appendDimension": {"sheetId": sheet, "dimension": "COLUMNS",
                                                   "length": width - info["columnCount"]}})
                st["columns appended"] = width - info["columnCount"]
        kb = len(json.dumps(req, ensure_ascii=False, separators=(",", ":"))) / 1000
        total_kb += kb
        total_new += st.get("rows inserted", 0)
        out[t] = {"sheetId": sheet, "rows_base": len(A), "rows_built": len(B), "stats": st, "kb": round(kb, 1),
                  "requests": req}
        print(f"{t}: rows {len(A)} -> {len(B)}; {len(req)} requests, {kb:.1f} kB; self-check passed")
        print("   " + "; ".join(f"{k.strip()} {v}" for k, v in st.items()))
    verdict = "in place" if total_new <= a.max_new and total_kb <= a.max_kb else "too big"
    print(f"total: {len(out)} tabs change, {total_new} rows inserted, {total_kb:.1f} kB of requests -> {verdict}"
          + ("" if verdict == "in place" else f" (limits: {a.max_new} new rows, {a.max_kb} kB): use the whole-tab route"))
    if not out:
        return
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{stamp}_sheet_plan.json")
    for t, d in out.items():
        # a tab's requests in order, cut into batches of at most --batch-kb: they must be sent in this order, each
        # batch whole (a batch is all or nothing; between batches the tab is in a valid in-between state)
        parts, size = [[]], 0
        units = []                                     # the four requests of a block sort stay in one batch
        for r in d["requests"]:
            if units and "appendDimension" in units[-1][0] and len(units[-1]) < 4 and "pasteData" in (units[-1] + [r])[1]:
                units[-1].append(r)
            else:
                units.append([r])
        for u in units:
            n = jbytes(u)
            if parts[-1] and size + n > a.batch_kb * 1000:
                parts.append([])
                size = 0
            parts[-1] += u
            size += n
        files[t] = []
        for k, part in enumerate(parts, 1):
            p_ = os.path.join(a.out, f"{stamp}_sheet_plan_{re.sub(r'[^A-Za-z0-9]+', '_', t)}_p{k}of{len(parts)}.json")
            with open(p_, "w", encoding="utf-8") as f:
                json.dump(part, f, ensure_ascii=False, separators=(",", ":"))
            files[t].append(p_)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"base": os.path.abspath(a.base), "built": os.path.abspath(a.built), "verdict": verdict,
                   "sheet_ids_known": bool(ids), "tabs": {t: {k: v for k, v in d.items() if k != "requests"}
                                                          | {"request_files": files[t]} for t, d in out.items()},
                   "skip_cols": sorted(skip)},
                  f, ensure_ascii=False, indent=1)
    print(f"plan {path}")
    for t, ps in files.items():
        print(f"  requests for {t}: " + " ".join(os.path.basename(p) for p in ps))


def loose(v):
    if v is None:
        return ""
    if isinstance(v, datetime.datetime):
        return f"{v:%Y-%m-%d}"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v).strip()


def cmd_verify(a):
    WA, WB = openpyxl.load_workbook(a.after), openpyxl.load_workbook(a.built)
    WO = openpyxl.load_workbook(a.other) if a.other else None
    planned = a.tabs.split(",") if a.tabs else WB.sheetnames
    skip = {x.strip() for x in a.skip_cols.split(",") if x.strip()}
    bad = 0
    for t in WA.sheetnames:
        ref, name = (WB, "BUILT") if t in planned and t in WB.sheetnames else (WO, "the backup before")
        if ref is None or t not in ref.sheetnames:
            continue
        X, Y = read_grid(WA[t]), read_grid(ref[t])
        width = max([len(r) for r in X + Y] or [0])
        X, Y = pad(X, width), pad(Y, width)
        diffs, names, left, order = [], col_names(Y) if ref is WB else None, 0, 0
        for j in range(max(len(X), len(Y))):
            for c in range(width):
                x = X[j][c] if j < len(X) else EMPTY
                y = Y[j][c] if j < len(Y) else EMPTY
                if names and j < len(Y) and names[j].get(c) in skip:
                    if loose(x["value"]) != loose(y["value"]):
                        if sorted(ids_of(x)) == sorted(ids_of(y)):
                            order += 1
                        else:
                            left += 1
                    continue
                d = [k for k in ("value", "fill", "note", "bold")
                     if (STAMP.sub("", loose(x[k])) != STAMP.sub("", loose(y[k])) if k == "value" else x[k] != y[k])]
                if d:
                    diffs.append((j + 1, c + 1, {k: (x[k], y[k]) for k in d}))
        bad += len(diffs)
        print(f"{t} vs {name}: rows {len(X)} / {len(Y)}; cells that differ {len(diffs)}"
              + (f"; skipped list columns: {left} cells still name older ids, {order} have the current ids in "
                 "another order" if left or order else "")
              + "".join(f"\n    row {j} column {c}: live {list(v.values())[0][0]!r}, expected {list(v.values())[0][1]!r} ({', '.join(v)})"
                        for j, c, v in diffs[:12]))
    print("verified: the live sheet holds the planned result" if not bad else f"NOT the same: {bad} cells differ")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("base")
    p.add_argument("built")
    p.add_argument("--tabs", default="")
    p.add_argument("--sheet-ids")
    p.add_argument("--out", default=TMP)
    p.add_argument("--max-kb", type=float, default=250.0)
    p.add_argument("--batch-kb", type=float, default=16.0, help="largest request batch written to one file")
    p.add_argument("--max-new", type=int, default=150)
    p.add_argument("--skip-cols", default="", help="comma-separated header names: on rows the sheet already has, "
                   "cells of these columns stay as they are (bulky derived columns wait for the next full update)")
    p.add_argument("--catch-up", type=int, default=0, metavar="N",
                   help="with --skip-cols: per tab, rewrite at most N of the skipped cells that still differ after "
                        "the root swaps (those with other ids first), so the backlog shrinks a little every day")
    p.add_argument("--skip-stamps", action="store_true", help="leave cells whose text differs only in its "
                   "'(updated <time> UTC)' stamp (block title lines whose counts did not change)")
    p.set_defaults(fn=cmd_plan)
    v = sub.add_parser("verify")
    v.add_argument("after")
    v.add_argument("built")
    v.add_argument("--tabs", default="")
    v.add_argument("--other")
    v.add_argument("--skip-cols", default="", help="the plan's --skip-cols: those cells are counted, not compared")
    v.set_defaults(fn=cmd_verify)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
