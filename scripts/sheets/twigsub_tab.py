"""The TwigSub tab of the OL targets sheet (David's twig capture run list: 'TwigCapture root_id', root_id_curr, status,
notes; David 2026-12-25: "Fill in root_id_curr and status for all TwigSub entries", "TwigSub root_id_curr update
should continue to run later"). Run on every sheet update (scripts/sheets/update_book.py), read-only on CAVE.

For every 'TwigCapture root_id' (the root a cell had when it was sent to twig capture):
  root_id_curr  the cell's root now. Kept per id in figures/twigsub_roots.json. New ids, cheapest source first: still
                current (one is_latest_roots call for all), a SeaTable row whose stored root_id is the id, a tracking
                row of the sheet with that id, else CAVE get_latest_roots (one call per id, GAP s apart, saved after
                every call). Known ids: one is_latest_roots call for their roots; only the edited ones are followed
                forward. An id that is now several pieces gets the piece with the most L2 chunks, and a note.
  status        SeaTable's status of that root (newest snapshot), else the best status of its rows on the tracking tabs;
                a status typed here stays when neither source has one.
  notes         'now N pieces; the largest is listed (a of b chunks)', only on a blank cell or over an older such note.
Writes tmp/<stamp>_twigsub_full.xlsx when a cell changed; prints 'full workbook PATH' and 'changed tabs: TwigSub'.
Usage: twigsub_tab.py BOOK.xlsx [--seatable SNAPSHOT.tsv] [--seed OLD_CACHE.json]"""
import argparse
import copy
import glob
import json
import os
import re
import time

import numpy as np
import openpyxl
import pandas as pd

from faab.config import TMP, fig
from faab.partners.sheet import cell_text as s, scan_book, utc_stamp

TAB = "TwigSub"
CACHE = fig("twigsub_roots.json")
GAP = 15.0
ID = re.compile(r"\d{18}")
PIECES = re.compile(r"^(now \d+ pieces; the largest is listed|split since: the main piece is listed)")  # this script's own notes, old and new wording
RANK = {"checked": 0, "twigs_reviewed": 1, "proofread": 1, "complete": 2, "adequate": 2, "review": 3, "to_review": 3, "in progress": 4,
        "needs_extending": 5, "incomplete": 5, "missing soma": 6, "stopped": 7, "new": 8, "candidate": 8}


def latest(c, ids):
    ids = list(ids)
    if not ids:
        return {}
    time.sleep(5)
    return dict(zip(ids, np.asarray(c.chunkedgraph.is_latest_roots([int(i) for i in ids])).astype(bool)))


def forward(c, root):
    """today's pieces of a root (one call; a server error: wait 5 minutes, one retry, then stop - the CAVE rule)"""
    time.sleep(GAP)
    try:
        return [str(int(x)) for x in np.atleast_1d(c.chunkedgraph.get_latest_roots(int(root)))]
    except ValueError:
        return []
    except Exception as e:
        print(f"   {root}: {str(e)[:100]}; waiting 5 min, one retry", flush=True)
        time.sleep(300)
        return [str(int(x)) for x in np.atleast_1d(c.chunkedgraph.get_latest_roots(int(root)))]


def chosen(e):
    """the entry's root now: its one piece, or the piece with the most L2 chunks"""
    if not e["now"]:
        return ""
    return e["now"][int(np.argmax(e["sizes"]))] if len(e["now"]) > 1 else e["now"][0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("book")
    ap.add_argument("--seatable")
    ap.add_argument("--seed", help="an older cache file to start from when figures/twigsub_roots.json does not exist")
    a = ap.parse_args()
    wb = openpyxl.load_workbook(a.book)
    if TAB not in wb.sheetnames:
        print(f"no {TAB} tab\nchanged tabs:")
        return
    ws = wb[TAB]
    h = next((r for r in range(1, 21) if s(ws.cell(r, 2).value) == "root_id_curr"), None)
    if h is None:
        print(f"{TAB}: no header row with root_id_curr\nchanged tabs:")
        return
    cols = {s(ws.cell(h, k).value): k for k in range(1, ws.max_column + 1) if s(ws.cell(h, k).value)}
    rows = [(r, s(ws.cell(r, 1).value)) for r in range(h + 1, ws.max_row + 1) if ID.fullmatch(s(ws.cell(r, 1).value))]
    ids = list(dict.fromkeys(i for _, i in rows))
    src = CACHE if os.path.exists(CACHE) else a.seed
    cache = json.load(open(src)) if src and os.path.exists(src) else {}
    f = a.seatable or sorted(glob.glob(fig("*_seatable_aedes_main.tsv")))[-1]
    ST = pd.read_csv(f, sep="\t", dtype=str).fillna("")
    st = ST[ST.root_now.str.fullmatch(r"\d{18}")].drop_duplicates("root_now").set_index("root_now")
    by_id = ST[ST.root_now.str.fullmatch(r"\d{18}")].drop_duplicates("root_id").set_index("root_id").root_now
    sheet_curr, sheet_status = {}, {}
    for x in scan_book(wb):
        v = x["values"]
        cu = s(v.get("root_id_curr"))
        if ID.fullmatch(cu):
            for k in ("root_id_orig", "root_id_curr"):
                if ID.fullmatch(s(v.get(k))):
                    sheet_curr.setdefault(s(v.get(k)), set()).add(cu)
            if s(v.get("status")):
                sheet_status.setdefault(cu, []).append(s(v.get("status")))
    from faab.clients.cave import client as cave_client
    c = cave_client()

    # ---- known ids: are their roots still current? follow the edited ones forward
    known = [i for i in ids if i in cache and cache[i]["now"]]
    ok = latest(c, sorted({chosen(cache[i]) for i in known}))
    stale = [i for i in known if not ok[chosen(cache[i])]]
    print(f"{TAB}: {len(rows)} entries, {len(ids)} ids; known {len(known)}, of them edited since the last run {len(stale)}; new {len(ids) - len(known)}", flush=True)
    for i in stale:
        cache[i] = dict(now=forward(c, chosen(cache[i])), how="CAVE lineage")
        json.dump(cache, open(CACHE, "w"))
    # ---- new ids
    new = [i for i in ids if i not in cache or not cache[i]["now"]]
    ok = latest(c, new)
    guess = {}
    for i in new:
        if ok[i]:
            cache[i] = dict(now=[i], how="still current")
        elif i in by_id.index:
            guess[i] = by_id[i]
        elif i in sheet_curr and len(sheet_curr[i]) == 1:
            guess[i] = next(iter(sheet_curr[i]))
    okg = latest(c, sorted(set(guess.values())))
    for i, now in guess.items():
        if okg[now]:
            cache[i] = dict(now=[now], how="SeaTable / sheet row with this id")
    todo = [i for i in new if i not in cache or not cache[i]["now"]]
    if todo:
        print(f"   to ask CAVE one by one: {len(todo)} (about {len(todo) * GAP / 60:.0f} min)", flush=True)
    for i in todo:
        cache[i] = dict(now=forward(c, i), how="CAVE lineage")
        if not cache[i]["now"]:
            cache[i]["how"] = "not a root id of this dataset"
        json.dump(cache, open(CACHE, "w"))
    for i in ids:
        e = cache[i]
        if len(e["now"]) > 1 and len(e.get("sizes", [])) != len(e["now"]):
            e["sizes"] = []
            for n in e["now"]:
                time.sleep(GAP)
                e["sizes"].append(len(c.chunkedgraph.get_leaves(int(n), stop_layer=2)))
    json.dump(cache, open(CACHE, "w"))

    # ---- the tab
    plain = ws.cell(rows[0][0], 1) if rows else None
    ch = {"root_id_curr": 0, "status": 0, "notes": 0}
    for r, i in rows:
        e = cache[i]
        now = chosen(e)
        # sizes are L2 chunk counts of today's roots (a size measure), not shares of the old root
        rest = sorted(e["sizes"], reverse=True)[1:] if len(e["now"]) > 1 else []
        note = (f"split since: the main piece is listed ({max(e['sizes'])} chunks); {len(rest)} smaller piece"
                f"{'' if len(rest) == 1 else 's'} split off ({', '.join(map(str, rest))} chunks)" if rest else "" if now else e["how"])
        status = ""
        if now and now in st.index and st.at[now, "status"]:
            status = st.at[now, "status"]
        elif now and now in sheet_status:
            status = min(sheet_status[now], key=lambda y: RANK.get(y.lower(), 9))
        for name, v in (("root_id_curr", now), ("status", status), ("notes", note)):
            if name not in cols:
                continue
            cell = ws.cell(r, cols[name])
            old = s(cell.value)
            if old == v:
                continue
            if name == "status" and not v:            # no source has a status: what is typed stays
                continue
            if name == "notes" and old and not PIECES.match(old):   # a person's note stays
                continue
            if name == "root_id_curr" and not v:
                continue
            cell.value = v or None
            if name == "root_id_curr":
                cell.number_format = "@"
                cell.font, cell.alignment = copy.copy(plain.font), copy.copy(plain.alignment)
            ch[name] += 1
    status_now = pd.Series([s(ws.cell(r, cols["status"]).value) or "(blank)" for r, _ in rows]).value_counts().to_dict() if "status" in cols else {}
    print(f"   cells written {ch}; status now {status_now}; ids now several pieces {sum(len(cache[i]['now']) > 1 for i in ids)}; "
          f"without a root {sum(not cache[i]['now'] for i in ids)}")
    if sum(ch.values()):
        out = os.path.join(TMP, f"{utc_stamp()}_twigsub_full.xlsx")
        wb.save(out)
        print(f"full workbook {out}\nchanged tabs: {TAB}")
    else:
        print("changed tabs:")


if __name__ == "__main__":
    main()
