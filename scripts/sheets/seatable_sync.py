"""Bring the tracking tabs in line with SeaTable (aedes_main), fix roots and dates, apply hand edits, and (optionally)
add the left-eye PRs to the PRs tab; writes one .xlsx per changed tab (import via File > Import > Insert new sheet).

Rules (David, 2026-10-30):
  - a row is 'in SeaTable' when the live root at its xyz (or, failing that, its root_id_curr) is the live root of a
    SeaTable row (figures/*_seatable_match.tsv from seatable_match.py);
  - status: SeaTable's, written as SeaTable writes it (David 2026-11-18: "coerce the sheet to match the
    SeaTable, particularly for status"; until then our 'checked' and 'proofread' were kept), EXCEPT (default since
    2026-12-18, --hold-status; David: "Individual proofreaders should be updating both") a worked sheet status that
    differs from SeaTable's: that cell's rows keep their status as typed and faab-ol-bot asks which is right; blank /
    NEW / NEW-DUP / candidate rows still take SeaTable's. --no-hold-status restores 'always SeaTable's'. 'checked' is retired as a
    status ("Checked is redundant with there being a checker and check date"): rows whose cell is not in SeaTable
    (or has no SeaTable status) go from 'checked' to 'adequate', and the checker / chk_date columns keep the check.
    --reconcile gives every row of a cell its SeaTable status (the best-status ranking only for cells without one);
  - proofreader: the sheet's names, plus every SeaTable proofreader not already credited, as SeaTable writes them
    (initials matching a credited sheet name, e.g. KT for Kristo T., count as credited); since 2026-12-05 every
    proofreader / checker name is written as the person's initials (faab.partners.people, the Users tab);
  - --clear-fill RGB ...: a one-off removal of a fill color from the tracking tabs (not SynCutouts, whose top-4 light
    green David asked for), e.g. the old light-green row highlights (David 2026-12-05: "Get rid of green highlighting
    if it doesn't serve a clear purpose anymore");
  - SeaTable column: '<mark>: <SeaTable label>' (label = superclass / class / subclass / subsubclass / type), mark
    'added' (or 'added (AK)') where the sheet said our team added it, else 'present' (also for NEW / NEW-DUP rows);
  - annotation: SeaTable's label, as the SeaTable column shows it, where SeaTable agrees with the sheet - a blank
    annotation, a short form ('Mi', 'LO ME, CT1') or an older, coarser copy of the label (David 2026-11-21: "we want to
    show SeaTable annotations when they exist"). Never overwritten: a real conflict ('L5' vs '.. / Mi'; "conflicts
    should be checked and resolved by users", 2026-11-20) and an annotation naming a type SeaTable lacks ('Tm' vs
    'ol_intrinsic / visual'; kept, 2026-11-20). Those are listed (faab.partners.annotation kinds) for the annotators
    (messages, the bot's 'annotation' checks). The SeaTable column always carries SeaTable's current label. The PRs
    tab's class column (R1-R6 / R7 / R8) stays ours;
  - nothing from SeaTable goes into notes (David, 2026-10-30: notes were too verbose and repeated the sheet).
    Replaced values are in the change log;
Always: root_id_curr -> the root at the xyz when root_id_curr is no longer current; rows whose root_id_curr is current
but elsewhere (MISMATCH) are highlighted and get the short note 'xyz off the cell (on <root at xyz>)', nothing moved
(notes are for the proofreaders: generated notes stay short, David 2026-10-30); notes our scripts wrote earlier are
shortened by faab.partners.short_notes (proofreaders' text kept verbatim; 'duplicate target of <id>' dropped, never a
row number - rows move, David 2026-11-12); statuses lowercase ('stoppped' -> 'stopped'), and every spelling of
needs-extending ('need_extending', 'needs extending') written as SeaTable writes it (seatable_needs_extending: the
most common such status in the newest SeaTable snapshot; David 2026-12-09);
stale notes (faab.partners.stale_notes, 2026-11-07/08; notes are only ever cleared, never added or copied): an
earlier 'xyz off the cell' flag and the proofreader's 'resolved' reply go when the point is on the cell again
(highlight cleared), replies / reports of work done ('xyz coordinates and link updated') once the point is checked on
the cell, 'X ..., not merged' once X's rows are on the same cell, 'missing soma' notes when the cell carries one
nucleus now (nucleus table mapped to today's roots; --no-stale-notes skips it);
'added' typed into checker or link moves to SeaTable; dates typed day-month-year (2020-10-26 for 20-10-2026, text 27-10-26)
are corrected; text dates become dates and other text in date columns moves to notes. Hand edits (--edits JSON:
tab, row or root, column, value, optional append; column 'fill' with value clear / highlight; column may be a number
for a cell under no header) are applied next. --reconcile then brings the
rows of one live cell in line (faab.partners.reconcile, David 2026-10-31: same-block rows of a correctly merged cell
collapse into one, every row of a cell takes the best status and carries the same notes; --sizes = a
cell_consistency.py TSV, whose L2 chunk counts say which fragment-noted cells are whole now). --left-rows adds the
'>>> additional L side putative PRs' section (prs_left_rows.py) at the end of the PRs tab, styled like the R side.
CAVE read-only: one is_latest_roots call (+ with --reconcile, a synapse recount for collapsed rows from the local
snapshot, faab.synsnap, with its CAVE catch-up to now). Writes
figures/<stamp>_FAABopticlobetargets-<tab>.xlsx per changed tab, the full workbook in tmp/, and
figures/<stamp>_seatable_sync_changes.tsv (every changed cell with the reason; row numbers before collapsing).
Usage: seatable_sync.py BOOK.xlsx [--edits E.json] [--reconcile --sizes C.tsv] [--left-rows L.tsv --left-link URL]
       [--clear-fill FFD9EAD3 ...]"""
import argparse
import copy
import datetime
import glob
import json
import os
import re
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import column_index_from_string

from faab import synsnap
from faab.clients.cave import client as cave_client, throttle
from faab.config import FIGURES, TMP
from faab.partners import annotation as AN
from faab.partners import people as PEOPLE
from faab.partners import stale_notes as SN
from faab.partners.reconcile import status_agrees, status_words
from faab.partners.sheet import cell_text as s, scan_book, utc_stamp
from faab.partners.short_notes import shorten
from faab.pr import prs_tab as T
from faab.config import fig

HL = "FFFFF9C4"
STATUSES = ("checked", "twigs_reviewed", "proofread", "adequate", "review", "in progress", "stopped", "candidate")
# 'twigs_reviewed' (David 2026-12-24): backbone proofread and run through twig capture at least once, the optic lobe
# team's most complete status; 'twigs reviewed', 'twig_reviewed', 'Twigs-Reviewed' ... are spelled that way
TWIGS = re.compile(r"twigs?[ _-]*reviewed")
TWIGS_WORD = "twigs_reviewed"
SPELL = {"stoppped": "stopped"}
# 'need_extending', 'needs extending', 'Needs-Extending' ... are one status, spelled as SeaTable spells it (David
# 2026-12-09: "fix the need_extending / needs_extending ... and lock them to whatever is used in SeaTable")
NEEDS_EXT = re.compile(r"needs?[ _-]*extend(?:ing|ed)?")
NEEDS_EXT_DEFAULT = "needs_extending"
# 'review', 'needs review', 'to review', 'please_review' ... -> SeaTable's 'to_review' (David 2026-12-22: "rename any
# status 'review' or 'needs review' with 'to_review' to match the options in SeaTable")
REVIEW = re.compile(r"(?:needs?|please|to)?[ _-]*review")
REVIEW_WORD = "to_review"   # SeaTable's word, used by the other groups (6,375 rows, 25 proofreaders, 2026-12-19)
# a combined status with a review part ('adequate; to_review') -> just 'to_review' (David 2026-12-22)
PARTS = re.compile(r"\s*[;,/]\s*")


def seatable_needs_extending(path=None):
    """SeaTable's own spelling of the needs-extending status: the most common status of that kind in the newest
    SeaTable snapshot (figures/sheets/*_seatable_aedes_main.tsv, or `path`); NEEDS_EXT_DEFAULT when there is none"""
    path = path or next(iter(sorted(glob.glob(fig("*_seatable_aedes_main.tsv")), reverse=True)), None)
    if not path:
        return NEEDS_EXT_DEFAULT
    st = pd.read_csv(path, sep="\t", dtype=str, usecols=["status"]).status.dropna().str.strip()
    hit = st[st.str.lower().map(lambda t: bool(NEEDS_EXT.fullmatch(t)))]
    return hit.value_counts().index[0] if len(hit) else NEEDS_EXT_DEFAULT


def status_spelling(st, needs_word=NEEDS_EXT_DEFAULT):
    """a typed status in the sheet's spelling: lowercase for the known words, 'stoppped' -> 'stopped', every
    needs-extending variant -> SeaTable's word, every review variant -> 'to_review', also when it is one part of a
    combined status ('adequate; to_review' -> 'to_review'); anything else is returned unchanged"""
    low = SPELL.get(st.strip().lower(), st.strip().lower())
    if NEEDS_EXT.fullmatch(low):
        return needs_word
    if TWIGS.fullmatch(low):
        return TWIGS_WORD
    if any(REVIEW.fullmatch(p) for p in PARTS.split(low) if p):
        return REVIEW_WORD
    return low if low in STATUSES else st
TABS = ("PRg1toT4T5", "PRs", "PRg1hop1", "PRg1hop2", "PRg2hop1", "Mi1s", "Mi1s_L", "LMCs",  # LMCs: 2026-11-07, proofreaders work there; Mi1s_L = Mi1s renamed 2026-11-25 (left optic lobe), tab retired 2026-12-24 (list in data/mi1s_left_lobe.tsv; the name stays for old backups)
        "T4T5s",  # 2026-11-12, scripts/sheets/t4t5_tab.py
        "T2T3s",  # 2026-12-25, scripts/sheets/t2t3_tab.py (David 2026-12-24: "add the T2T3 tab", "Let's make it T2T3s")
        "TwigSub",  # 2026-12-25 David's twig capture run list; filled by scripts/sheets/twigsub_tab.py before the sync, only trimmed / exported here
        "SynBox", "SynCutouts",  # 2026-12-01 scripts/sheets/cutouts_tab.py; only trimmed / dates fixed here. David renamed SynCutouts to SynBox (seen in the 2026-12-25 backup); the old name stays for old backups
        PEOPLE.USERS_TAB)  # 2026-12-05: who each set of initials is (faab.partners.people), rewritten from the roster
CUTOUTS_TABS = ("SynBox", "SynCutouts")
CUTOUTS_TAB = CUTOUTS_TABS[0]
NO_HEADER_TABS = CUTOUTS_TABS + ("TwigSub",)  # tabs without a tracking header row (no xyz): trimmed and exported only
EDGE_WS = re.compile(r"^[\s ]+|[\s ]+$")


def tidy_text(wb, B):
    """every update (David 2026-12-01: "trim whitespace. Also, make sure the date formats are all the same across the
    date columns"): leading / trailing whitespace (incl. non-breaking spaces) goes from every text cell of the tracking
    tabs; inner spaces stay (block titles use double spaces as separators). The cutouts tab has no tracking header, so
    its 'date' column is handled here: text dates -> dates, every date shown yy-mm-dd (the tracking tabs' date columns
    get that in the date step below). Returns (cells trimmed, cutouts dates fixed)."""
    n_trim = n_dates = 0
    for tab in [t for t in TABS if t in wb.sheetnames]:
        ws = wb[tab]
        for row in ws.iter_rows():
            for c in row:
                if isinstance(c.value, str) and EDGE_WS.search(c.value):
                    # written directly: B.put compares cell_text, which strips, so it would see no change
                    col = (c.column_letter if tab in NO_HEADER_TABS
                           else s(ws.cell(B.header_row(tab, c.row), c.column).value) or c.column_letter)
                    B.log.append(dict(tab=tab, row=c.row, column=col, old=c.value, new=EDGE_WS.sub("", c.value),
                                      why="trimmed whitespace"))
                    c.value = EDGE_WS.sub("", c.value) or None
                    B.touched.add(tab)
                    n_trim += 1
    for cut in [t for t in CUTOUTS_TABS if t in wb.sheetnames]:
        ws = wb[cut]
        hdr = next((r for r in range(1, min(ws.max_row, 10) + 1)
                    if "priority" in [s(ws.cell(r, c).value) for c in range(1, ws.max_column + 1)]), None)
        dcols = [c for c in range(1, ws.max_column + 1) if hdr and "date" in s(ws.cell(hdr, c).value).lower()]
        for r in range(hdr + 1 if hdr else 1, ws.max_row + 1):
            for c in dcols:
                x = ws.cell(r, c)
                d = x.value if isinstance(x.value, datetime.datetime) else T.as_date(s(x.value)) if x.value else None
                if d is not None and (x.value != d or x.number_format != T.DATE_FMT):
                    x.value, x.number_format = d, T.DATE_FMT
                    B.log.append(dict(tab=cut, row=r, column=s(ws.cell(hdr, c).value), old="", new=f"{d:%y-%m-%d}",
                                      why="date shown as yy-mm-dd"))
                    B.touched.add(cut)
                    n_dates += 1
    return n_trim, n_dates


def initials(name):
    w = re.findall(r"[A-Za-z]+", name)
    return (w[0][0] + w[-1][0]).upper() if len(w) >= 2 else name.strip().upper()


def seatable_mark(cur):
    """'added' marks keep who added the cell ('added-AK' / 'added (AK)' -> 'added (AK)'; a SeaTable status in
    parentheses, as in 'added (proofread)', is dropped); anything else ('', 'in SeaTable', 'tba') -> 'present'"""
    c = cur.split(":")[0].strip()
    if c.lower().startswith("added"):
        who = re.fullmatch(r"added\s*(?:-|\()\s*([A-Za-z]{2,4})\)?", c, re.I)
        return f"added ({who.group(1).upper()})" if who else "added"
    return "present"


class Book:
    def __init__(self, wb):
        self.wb, self.log, self.touched = wb, [], set()
        self.resolve = None  # name -> initials, set by people_initials (faab.partners.people)
        self._hdr = {}  # tab -> (max_row when mapped, {row: header row at or above it})

    def put(self, tab, r, c, new, why):
        cell = self.wb[tab].cell(r, c)
        old = cell.value
        if isinstance(new, datetime.datetime) or isinstance(old, datetime.datetime):
            same = old == new
        else:
            same = s(old) == s(new)
        if same:
            return
        cell.value = new if new != "" else None
        h = cell.hyperlink  # 2026-12-05: a cell emptied / rewritten loses the link the sheet export attached to it;
        if h is not None and (not s(new) or (h.target or "") not in s(new)):  # left on, openpyxl writes its bare
            cell.hyperlink = None  # address back as the text ('https://spelunker.cave-explorer.org/')
        if isinstance(new, datetime.datetime):
            cell.number_format = T.DATE_FMT
        self.log.append(dict(tab=tab, row=r, column=s(self.wb[tab].cell(self.header_row(tab, r), c).value) or c,
                             old=s(old), new=s(new), why=why))
        self.touched.add(tab)

    @staticmethod
    def _is_header(names):
        return "xyz" in names and ("root_id_curr" in names or "root_id_orig" in names)

    def header_row(self, tab, r):
        """the header row at or above row r (a row naming xyz and a root id column), else r. One pass per tab builds a
        map (2026-11-15: scanning upward cell by cell for every row took over an hour once the 3,500-row T4T5s tab sat
        under one header); the map is rebuilt when the tab's row count changed, the mapped header is no header any
        more (rows moved), or forget() was called"""
        ws = self.wb[tab]
        got = self._hdr.get(tab)
        if got is not None and got[0] == ws.max_row and r in got[1]:
            h = got[1][r]  # 0 = no header above r
            if h == 0 or self._is_header([s(ws.cell(h, c).value) for c in range(1, ws.max_column + 1)]):
                return h or r
        m, h = {}, 0
        for i, row in enumerate(ws.iter_rows(values_only=True), 1):
            if self._is_header([s(v) for v in row]):
                h = i
            m[i] = h
        self._hdr[tab] = (ws.max_row, m)
        return m.get(r, 0) or r

    def forget(self, tab=None):
        """drop the header map(s) after rows were deleted, inserted or moved"""
        if tab is None:
            self._hdr.clear()
        else:
            self._hdr.pop(tab, None)

    def fill(self, tab, r, cols, how, why):
        """highlight the named columns, or clear the highlight from every cell of the row (older highlights span it)"""
        ws = self.wb[tab]
        n = 0
        for c in (cols if how == "highlight" else range(1, ws.max_column + 1)):
            cell = ws.cell(r, c)
            rgb = cell.fill.fgColor.rgb if cell.fill is not None and cell.fill.fill_type == "solid" else None
            if how == "highlight" and rgb != HL:
                cell.fill, n = PatternFill("solid", fgColor=HL), n + 1
            elif how == "clear" and rgb == HL:
                cell.fill, n = PatternFill(fill_type=None), n + 1
        if n:
            self.log.append(dict(tab=tab, row=r, column="fill", old="", new=how, why=why))
            self.touched.add(tab)


def fix_date(v):
    """(new value, why) for a date-column cell, or (None, None) when it is fine"""
    now = datetime.datetime.now()
    if isinstance(v, datetime.datetime):
        if v.year < 2026 and v.day == 26:  # 'dd-mm-26' read as yy-mm-dd
            return datetime.datetime(2026, v.month, v.year - 2000), "date typed day-month-year"
        return None, None
    t = s(v)
    if not t:
        return None, None
    d = T.as_date(t)
    if d is None:
        return "", f"text in a date column: {t}"
    if d > now + datetime.timedelta(days=2):  # e.g. 27-10-26 -> 2027-10-26: typed day-month-year
        return datetime.datetime(2000 + d.day, d.month, d.year - 2000), "text date typed day-month-year"
    return d, "text date -> date"


def people_initials(wb, B, rows, roster=None):
    """people as initials (David 2026-12-05: "switch the OL targets sheet to using specific initials"): every name in a
    proofreader / checker cell becomes the person's initials through the roster (faab.partners.people; names it does
    not know stay as written, and the bot asks about them); the Users tab follows the roster. Runs right after the rows
    are read, so the later steps (SeaTable proofreaders added, rows of one cell merged) compare initials. Updates the
    rows' values too. Returns (cells converted, names not in the roster) or None without a roster."""
    roster = roster if roster is not None else PEOPLE.load()
    if roster is None:
        print(f"no roster ({PEOPLE.path()}): names not converted to initials, Users tab not written")
        return None
    resolve, n_people, unknown = PEOPLE.resolver(roster), 0, set()
    B.resolve = resolve
    for line in PEOPLE.collisions(roster):  # never converted (David 2026-12-05: careful about collisions)
        print(f"roster ambiguity, not converted: {line}")
    for x in rows:
        for col in ("proofreader", "checker"):
            if col in x["cols"]:
                old = s(x["values"].get(col))
                new, unk = PEOPLE.to_initials(old, resolve)
                unknown |= set(unk)
                if old and new != old:
                    B.put(x["tab"], x["row"], x["cols"][col], new, "people as initials (Users tab)")
                    x["values"][col], n_people = new, n_people + 1
    if PEOPLE.write_users_tab(wb, roster):
        B.touched.add(PEOPLE.USERS_TAB)
        B.log.append(dict(tab=PEOPLE.USERS_TAB, row="", column="", old="", new=f"{len(roster)} people",
                          why="Users tab written from the roster"))
    print(f"people as initials: {n_people} cells; names not in the roster: {sorted(unknown) or 'none'}; "
          f"{PEOPLE.USERS_TAB} tab {'written' if PEOPLE.USERS_TAB in B.touched else 'unchanged'}")
    return n_people, sorted(unknown)


def drop_rows(wb, B, specs):
    """one-off row removals (David 2026-12-22: "remove both non-T4/T5 rows from T4T5s in the next update"): each
    'TAB:ROOT' removes every row of TAB whose root_id_orig or root_id_curr is ROOT; references to them are dropped from
    tracked_in (faab.partners.reconcile.delete_rows). One log line per row"""
    import collections
    from faab.partners.reconcile import delete_rows
    want = collections.defaultdict(set)
    for spec in specs:
        tab, root = spec.split(":")
        want[tab].add(root.strip())
    drop, rec_of = {}, collections.defaultdict(lambda: None)
    for tab, roots in want.items():
        ws, hdr, found = wb[tab], None, set()
        for r in range(1, ws.max_row + 1):
            vals = [s(ws.cell(r, cc).value) for cc in range(1, ws.max_column + 1)]
            if "root_id_curr" in vals:
                hdr = {n: j for j, n in enumerate(vals) if n}
                continue
            ids = {vals[hdr[k]] for k in ("root_id_orig", "root_id_curr") if hdr and k in hdr}
            if roots & ids:
                found |= roots & ids
                drop.setdefault(tab, set()).add(r)
                B.log.append(dict(tab=tab, row=r, column="row", old=vals[hdr["root_id_curr"]], new="",
                                  why="row removed (--drop, one-off)"))
                B.touched.add(tab)
        if roots - found:
            print(f"  --drop: no {tab} row for {sorted(roots - found)}")
    if drop:
        delete_rows(wb, B, drop, rec_of)
    print(f"rows removed (--drop): {({t: len(v) for t, v in drop.items()})}")
    return drop


def clear_fill(wb, B, colors):
    """a one-off removal of fill colors from the tracking tabs (David 2026-12-05: "Get rid of green highlighting if it
    doesn't serve a clear purpose anymore"); SynCutouts keeps its top-4 light green (David asked for it 2026-12-01).
    One log line per row. An entry 'RGB:TAB:COLS' limits the removal to those column letters of one tab (David
    2026-12-22: the light blue in columns B and X of PRg1toT4T5 has no purpose, column A's path mark stays:
    FFCCE8F8:PRg1toT4T5:B,X)"""
    def rgb(c):
        return c.upper() if len(c) == 8 else "FF" + c.upper().lstrip("#")
    rules = []                                     # (color, tab or None, set of column numbers or None)
    for spec in colors:
        col, *rest = spec.split(":")
        tab_only = rest[0] if rest else None
        cols = ({column_index_from_string(x.strip()) for x in rest[1].split(",")}
                if len(rest) > 1 else None)
        rules.append((rgb(col), tab_only, cols))
    want = {r[0] for r in rules}
    n_rows = 0
    for tab in TABS:
        if tab in CUTOUTS_TABS or tab not in wb.sheetnames:
            continue
        ws = wb[tab]
        for row in ws.iter_rows():
            hit = [c for c in row if c.fill is not None and c.fill.fill_type == "solid"
                   and isinstance(c.fill.fgColor.rgb, str)
                   and any(c.fill.fgColor.rgb.upper() == k and (t is None or t == tab) and (cs is None or c.column in cs)
                           for k, t, cs in rules)]
            if hit:
                old = sorted({c.fill.fgColor.rgb for c in hit})
                for c in hit:
                    c.fill = PatternFill(fill_type=None)
                B.log.append(dict(tab=tab, row=row[0].row, column="fill", old=", ".join(old), new="none",
                                  why=f"fill removed ({len(hit)} cells; --clear-fill)"))
                B.touched.add(tab)
                n_rows += 1
    print(f"fill removed ({', '.join(sorted(want))}): {n_rows} rows")
    return n_rows


def ghost_links(wb, B):
    """every update (2026-12-05): a cell whose text is only the bare address of its own hyperlink (the export keeps
    'https://spelunker.cave-explorer.org/' as target and the '#!...' part as location) is a link left behind on a cell
    someone or an earlier update emptied; Google Sheets shows that bare address. Emptied, link removed. Returns n."""
    n = 0
    for tab in [t for t in TABS if t in wb.sheetnames]:
        for row in wb[tab].iter_rows():
            for c in row:
                h = c.hyperlink
                if h is not None and h.location and s(c.value) and s(c.value) == s(h.target):
                    B.put(tab, c.row, c.column, "", "a link left on an emptied cell removed")
                    n += 1
    return n


def merge_people(sheet_val, st_val):
    """sheet names + SeaTable proofreaders not already credited, as SeaTable writes them (initials are not expanded to
    names: that would be a guess); 'KT' counts as crediting 'Kristo T.'"""
    have = [x.strip() for x in sheet_val.split(";") if x.strip()]
    known = {initials(x) for x in have} | {x.upper() for x in have}
    add = []
    for tok in (x.strip() for x in re.split(r"[,;]", st_val)):
        if tok and tok.upper() not in known and tok not in add:
            add.append(tok)
    return "; ".join(have + add)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("book")
    ap.add_argument("--match", default=None)
    ap.add_argument("--edits")
    ap.add_argument("--left-rows")
    ap.add_argument("--left-link", default="")
    ap.add_argument("--r7-candidates", metavar="ROWS.tsv",
                    help="add the '>>> additional R7 candidates' subtable at the end of the PRs tab (one-off; rows in "
                         "the TSV's order: root_id_orig, class, root_id_curr, xyz, status, notes, dist, match)")
    ap.add_argument("--r7-link", default="")
    ap.add_argument("--reconcile", action="store_true")
    ap.add_argument("--sizes")
    ap.add_argument("--no-stale-notes", action="store_true", help="skip faab.partners.stale_notes (no nucleus lookup)")
    ap.add_argument("--export", nargs="*", default=[], help="tabs exported even when this run did not change them")
    ap.add_argument("--drop", nargs="+", default=[], metavar="TAB:ROOT",
                    help="one-off: remove the rows of TAB whose root_id_orig or root_id_curr is ROOT (after the collapse)")
    ap.add_argument("--clear-fill", nargs="+", default=[], metavar="RGB",
                    help="remove these fill colors (e.g. FFD9EAD3) from the tracking tabs, not SynCutouts (one-off); "
                         "RGB:TAB:COLS limits it to those columns of one tab (e.g. FFCCE8F8:PRg1toT4T5:B,X)")
    ap.add_argument("--baseline", help="David's backup the update started from: a tab identical to it there is not "
                                       "exported (David 2026-11-29: \"Don't export if unchanged\")")
    ap.add_argument("--hold-status", action=argparse.BooleanOptionalAction, default=True,
                    help="leave the status of every row of a cell whose worked status differs from SeaTable's (the "
                         "bot's 'Conflicting status' asks the people; spelling is still corrected). ON BY DEFAULT "
                         "since 2026-12-18 (David: \"Individual proofreaders should be updating both\"); "
                         "--no-hold-status copies SeaTable's status")
    a = ap.parse_args()
    stamp = utc_stamp()
    match_path = a.match or sorted(glob.glob(fig("*_seatable_match.tsv")))[-1]
    m = pd.read_csv(match_path, sep="\t", dtype=str).fillna("")
    M = {(t, int(r)): x for t, r, x in zip(m.tab, m.row, m.to_dict("records"))}
    wb = openpyxl.load_workbook(a.book)
    B = Book(wb)
    n_trim, n_cut_dates = tidy_text(wb, B)
    print(f"whitespace trimmed in {n_trim} cells; {CUTOUTS_TAB} dates set to yy-mm-dd: {n_cut_dates}; "
          f"links left on emptied cells removed: {ghost_links(wb, B)}")
    rows = [x for x in scan_book(wb) if x["tab"] in TABS]
    people_initials(wb, B, rows)
    if a.clear_fill:
        clear_fill(wb, B, a.clear_fill)
    ann_diffs = []  # annotations that differ from SeaTable's label: listed, never overwritten (David 2026-11-20)
    needs_word = seatable_needs_extending()  # SeaTable's spelling of needs_extending (David 2026-12-09)

    # stale vs MISMATCH: one CAVE call
    curr_of = lambda x: s(x["values"].get("root_id_curr"))
    diff = sorted({curr_of(x) for x in rows if re.fullmatch(r"\d{15,}", curr_of(x))
                   and curr_of(x) != M.get((x["tab"], x["row"]), {}).get("root_at_xyz")})
    c = cave_client()
    throttle(0)
    latest = dict(zip(diff, np.asarray(c.chunkedgraph.is_latest_roots([int(i) for i in diff])).astype(bool))) if diff else {}
    # stale notes (2026-11-07): nuclei per live root, for 'missing soma' notes on cells that have one now
    copy_path = None if a.no_stale_notes else SN.default_table_copy(TMP)
    nuc = SN.nuclei_by_root(c, copy_path, throttle) if copy_path else None
    soma_status = []  # rows whose (SeaTable) status says 'missing soma' although the cell has a nucleus

    sea_col = {}  # PRs: blocks after the first have no 'SeaTable' header (the column holds the marks) -> name it
    for x in rows:
        if "SeaTable" in x["cols"]:
            sea_col.setdefault(x["tab"], x["cols"]["SeaTable"])
    for tab, sc in sea_col.items():
        ws = wb[tab]
        for hr in sorted({B.header_row(tab, x["row"]) for x in rows if x["tab"] == tab}):
            if not s(ws.cell(hr, sc).value):
                ws.cell(hr, sc).value = "SeaTable"
                ws.cell(hr, sc)._style = copy.copy(ws.cell(hr, sc - 1)._style)
                B.log.append(dict(tab=tab, row=hr, column="SeaTable", old="", new="SeaTable", why="header was blank"))
                B.touched.add(tab)
    by_orig = {}  # root_id_orig -> [(tab, row, nsyn)]: the record rows that 'duplicate target of' notes point to
    for x in rows:
        nsyn = re.match(r"\d+", s(x["values"].get("nsyn")))
        by_orig.setdefault(s(x["values"].get("root_id_orig")), []).append((x["tab"], x["row"], int(nsyn.group()) if nsyn else 0))

    orig_cells = {}  # root_id_orig -> live cells at its rows' points (stale 'not merged' flags)
    for x in rows:
        at_x = M.get((x["tab"], x["row"]), {}).get("root_at_xyz", "")
        if at_x and at_x != "0":
            orig_cells.setdefault(s(x["values"].get("root_id_orig")), set()).add(at_x)

    # --hold-status (David 2026-12-13: "don't change any of the cases where the bot is waiting for users to make edits
    # unless they are simply autocorrections"): a cell SeaTable has, with a worked status on a sheet row that differs
    # from SeaTable's, is what faab-ol-bot reports as 'Conflicting status' (status_vs_seatable, same comparison: sets
    # of words, a SeaTable row without a status counts, blank / NEW / NEW-DUP / candidate rows do not). The people
    # were asked which is right, so the status cells of that cell's rows stay as typed (spelling apart).
    # 'checked' is the exception (David 2026-12-13: "it should be okay to replace 'checked' with 'proofread' /
    # 'adequate'", the checker and chk_date columns keep the check): where SeaTable says adequate or proofread the two
    # agree (status_agrees) and SeaTable's word is written; where SeaTable says something else the cell is held, and
    # the word 'checked' itself still becomes 'adequate' on the row, so the question left for the people reads
    # 'adequate' in the sheet against SeaTable's status
    def cell_now(x):
        at = M.get((x["tab"], x["row"]), {}).get("root_at_xyz", "")
        return curr_of(x) if latest.get(curr_of(x)) else (at or curr_of(x))

    st_words = status_words
    held = {}  # cell -> (sheet status, SeaTable status) of the first differing row
    for x in rows if a.hold_status else ():
        mm = M.get((x["tab"], x["row"]), {})
        typed = status_spelling(s(x["values"].get("status")), needs_word)
        at_x = mm.get("root_at_xyz", "")
        off = bool(latest.get(curr_of(x))) and at_x not in ("", "0", curr_of(x))  # the SeaTable row is another cell's
        if (mm.get("via") and not (off and mm["via"] == "xyz") and typed.lower() not in ("", "new", "new-dup", "candidate")
                and not status_agrees(st_words(typed), st_words(mm.get("st_status", "")))):
            held.setdefault(cell_now(x), (typed, "; ".join(sorted(st_words(mm.get("st_status", "")))) or "no status"))
    if a.hold_status:
        print(f"status held (sheet differs from SeaTable, left for the people): {len(held)} cells")
        for cell, (sheet_st, sea_st) in sorted(held.items()):
            print(f"   {cell}: sheet '{sheet_st}', SeaTable '{sea_st}'")

    def row_of(orig, tab, row):
        """the record row of root_id_orig: same tab first, then any tab; largest nsyn; never the row itself"""
        cand = [c for c in by_orig.get(orig, []) if (c[0], c[1]) != (tab, row)]
        same = [c for c in cand if c[0] == tab]
        if not (same or cand):
            return None
        t, rr, _ = max(same or cand, key=lambda c: c[2])
        return f"r{rr}" if t == tab else f"{t} r{rr}"

    for x in rows:
        tab, r, cols, v = x["tab"], x["row"], x["cols"], {k: s(val) for k, val in x["values"].items()}
        mm = M.get((tab, r), {})
        hold = cell_now(x) in held  # here: x is reused for a cell further down (date formats)
        col = lambda name: cols.get(name) or (sea_col.get(tab) if name == "SeaTable" else None)
        notes_add = []
        if v.get("notes") and "notes" in cols:
            short, _ = shorten(v["notes"], lambda orig: row_of(orig, tab, r))
            if short != v["notes"]:
                B.put(tab, r, cols["notes"], short, "generated notes shortened")
        # --- spelling / misplaced values
        st = v.get("status", "")
        if "status" in cols:
            low = status_spelling(st, needs_word)
            if st != low:
                B.put(tab, r, cols["status"], low, "status lowercase / spelling")
                st = low
        if col("SeaTable"):
            sv = s(wb[tab].cell(r, col("SeaTable")).value)
            if sv == "ADDED" or (sv.startswith("=IFERROR") and '"added"' in sv):
                B.put(tab, r, col("SeaTable"), "added", "SeaTable mark spelling / formula leftover")
        for typed in ("checker", "link"):  # link: 2026-12-05 (two PRg1toT4T5 rows, the link pushed one column right)
            if s(v.get(typed, "")).lower() == "added" and col("SeaTable"):
                if not s(wb[tab].cell(r, col("SeaTable")).value):
                    B.put(tab, r, col("SeaTable"), "added", f"'added' was typed into {typed}")
                B.put(tab, r, cols[typed], "", f"'added' was typed into {typed}")
        for name, cc in cols.items():
            if name.endswith("date"):
                new, why = fix_date(wb[tab].cell(r, cc).value)
                if why:
                    if new == "" and why.startswith("text in"):
                        notes_add.append(s(wb[tab].cell(r, cc).value))  # the proofreader's text, moved as is
                    B.put(tab, r, cc, new, why)
                else:  # a real date shown another way (m/d/yy ...): the same yy-mm-dd everywhere (David 2026-11-25)
                    x = wb[tab].cell(r, cc)
                    if isinstance(x.value, datetime.datetime) and x.number_format != T.DATE_FMT:
                        B.log.append(dict(tab=tab, row=r, column=name, old=x.number_format, new=T.DATE_FMT,
                                          why="date shown as yy-mm-dd"))
                        x.number_format = T.DATE_FMT
                        B.touched.add(tab)
        # --- roots
        curr, at = v.get("root_id_curr", ""), mm.get("root_at_xyz", "")
        raw = wb[tab].cell(r, cols["root_id_curr"]).value if "root_id_curr" in cols else None
        off_cell = False
        if (isinstance(raw, float) and re.fullmatch(r"\d{15,}", at or "")
                and f"{raw:.14e}" == f"{float(at):.14e}" and curr != at):
            # an id pasted into a number cell: Google Sheets keeps 15 significant digits (2026-11-19: 648518347491044000
            # came back as 648518347491043968, another real cell, and was flagged as off its cell); the root at the
            # xyz has the same 15 digits, so it is the id that was pasted - written back as text
            B.put(tab, r, cols["root_id_curr"], at, "root id rounded by Google Sheets (number cell): root at xyz")
            curr = at
        elif curr and not re.fullmatch(r"\d{15,}", curr) and re.fullmatch(r"\d{15,}", at or ""):
            # stray text typed over the id (2026-11-12: 'd'): the root at the row's xyz
            B.put(tab, r, cols["root_id_curr"], at, "root_id_curr was not an id: root at xyz")
        elif re.fullmatch(r"\d{15,}", curr) and at and at != "0" and at != curr:
            if not latest.get(curr, True):
                B.put(tab, r, cols["root_id_curr"], at, "root update (root at xyz)")
            else:
                off_cell = True
                B.fill(tab, r, cols.values(), "highlight", "MISMATCH")
                if f"xyz off the cell (on {at})" not in v.get("notes", ""):  # flagged by an earlier sync already
                    notes_add.append(f"xyz off the cell (on {at})")
        # --- SeaTable (not on a row whose point is off its cell when SeaTable was matched through that point: that
        # SeaTable row is the OTHER cell's - 2026-11-19, 'proofread' became the other cell's 'needs_extending')
        if mm.get("via") and not (off_cell and mm["via"] == "xyz"):
            sts = [t for t in dict.fromkeys(x.strip() for x in mm["st_status"].split(";")) if t]
            if "status" in cols and sts and st != "; ".join(sts) and not hold:
                B.put(tab, r, cols["status"], "; ".join(sts), "SeaTable status")
                st = "; ".join(sts)
            if "proofreader" in cols and mm["st_proofreader"]:
                merged = merge_people(v.get("proofreader", ""), mm["st_proofreader"])
                if B.resolve is not None:  # SeaTable's names as initials too
                    merged = PEOPLE.to_initials(merged, B.resolve)[0]
                B.put(tab, r, cols["proofreader"], merged, "SeaTable proofreaders added")
            label = "; ".join(t for t in dict.fromkeys(x.strip() for x in mm["st_label"].split(";")) if t)
            if "annotation" in cols:  # SeaTable's label shown where it agrees; differences listed (David 2026-11-20/21)
                cur_ann = s(wb[tab].cell(r, cols["annotation"]).value)
                k = AN.kind(cur_ann, label)
                if k in AN.SHOW_SEATABLE:
                    B.put(tab, r, cols["annotation"], label, f"SeaTable annotation ({AN.SHOW_SEATABLE[k]})")
                elif k not in ("same", "no label", "no type"):  # a note ('not found', '?') is not compared
                    ann_diffs.append(dict(tab=tab, row=r, root_id_curr=s(wb[tab].cell(r, cols["root_id_curr"]).value) or curr,
                                          xyz=v.get("xyz", ""), annotation=cur_ann,
                                          seatable_label=label, kind=k, proofreader=v.get("proofreader", ""),
                                          st_annotator=mm.get("st_annotator", ""),
                                          st_proofreader=mm.get("st_proofreader", ""), st_serial=mm.get("st_serial", "")))
            if col("SeaTable"):
                mark = seatable_mark(s(wb[tab].cell(r, col("SeaTable")).value))
                B.put(tab, r, col("SeaTable"), mark + (f": {label}" if label else ""), "SeaTable mark + label")
        if "status" in cols and st == "checked":  # 'checked' is retired (2026-11-18), on a held cell too (2026-12-13)
            B.put(tab, r, cols["status"], "adequate", "checked -> adequate (checker and chk_date keep the check)")
            st = "adequate"
        # --- stale notes (faab.partners.stale_notes): fixed off-cell points, somata found since
        if nuc is not None and "notes" in cols:
            ok_at = at if at and at != "0" else ""
            on_cell = bool(ok_at) and (ok_at == curr or not latest.get(curr, True))
            cell = ok_at or curr
            cur_notes = s(wb[tab].cell(r, cols["notes"]).value)
            # soma rule only where the point is on the row's cell (a MISMATCH point would count the wrong segment)
            n_nuc = nuc.get(cell, 0) if cell and (on_cell or not ok_at) else None
            new_notes, why = SN.clean(cur_notes, on_cell, n_nuc, ok_at, lambda i: orig_cells.get(i, set()))
            if new_notes != cur_notes:
                B.put(tab, r, cols["notes"], new_notes, "stale note: " + ", ".join(why))
                # the yellow goes with the flag, also when the proofreader replaced the flag by a reply
                # ('xyz is corrected -DR', 2026-11-08) and the point is now checked on the cell
                if "point is on the cell again" in why or (on_cell and any(w.startswith("reply") for w in why)):
                    B.fill(tab, r, cols.values(), "clear", "stale note: point is on the cell again")
            st_now = s(wb[tab].cell(r, cols["status"]).value) if "status" in cols else ""
            if "soma" in st_now.lower() and n_nuc == 1:
                soma_status.append((tab, v.get("root_id_orig", ""), cell, st_now))
        if notes_add and "notes" in cols:
            old = s(wb[tab].cell(r, cols["notes"]).value)
            B.put(tab, r, cols["notes"], "; ".join([old] * bool(old) + notes_add), "notes added")

    # --- hand edits (last); keyed by row, or by "root" (every row of the tab on that cell: root_id_curr or the root at
    # its xyz), which survives rows added or deleted in the sheet; "append": true adds the value to the notes
    for e in json.load(open(a.edits)) if a.edits else []:
        hit = [x for x in rows if x["tab"] == e["tab"] and (
            x["row"] == e["row"] if "row" in e else
            str(e["root"]) in (curr_of(x), M.get((x["tab"], x["row"]), {}).get("root_at_xyz")))]
        if not hit:
            print(f"  hand edit matched no row: {e}")
        for x in hit:
            if e["column"] == "fill":
                B.fill(e["tab"], x["row"], x["cols"].values(), e["value"], "hand edit")
                continue
            val = e["value"]
            cc = int(e["column"]) if isinstance(e["column"], int) else x["cols"][e["column"]]  # a number: no header
            if isinstance(e["column"], str) and "date" in e["column"].lower() and T.as_date(val):
                val = T.as_date(val)  # a date column gets a real date, shown yy-mm-dd
            if e.get("append"):
                old = s(wb[e["tab"]].cell(x["row"], cc).value)
                if val in old:
                    continue
                val = "; ".join([old] * bool(old) + [val])
            B.put(e["tab"], x["row"], cc, val, "hand edit")

    # --- rows of one live cell (after the hand edits; collapsing renumbers rows, so it comes last among row edits)
    if a.reconcile:
        from faab.partners.reconcile import reconcile
        sizes = {}
        if a.sizes:
            z = pd.read_csv(a.sizes, sep="\t", dtype=str).fillna("")
            sizes = {r: int(n) for r, n in zip(z.cell, z.l2_chunks) if n.isdigit()}

        def cell_of(x):
            at = M.get((x["tab"], x["row"]), {}).get("root_at_xyz", "")
            cu = s(wb[x["tab"]].cell(x["row"], x["cols"]["root_id_curr"]).value) if "root_id_curr" in x["cols"] else ""
            return cu if latest.get(cu) else at

        def yellow(x):
            return any(wb[x["tab"]].cell(x["row"], cc).fill is not None and wb[x["tab"]].cell(x["row"], cc).fill.fill_type == "solid"
                       and wb[x["tab"]].cell(x["row"], cc).fill.fgColor.rgb == HL for cc in x["cols"].values())

        cur, last = {}, [time.time()]

        def wait():
            last[0] = throttle(last[0])

        def latest_of(ids):
            """current roots of upstream ids as written (an old root that split -> all its current pieces)"""
            need = sorted({u for u in ids if u not in cur})
            if need:
                wait()
                ok = np.asarray(c.chunkedgraph.is_latest_roots([int(u) for u in need])).astype(bool)
                for u, good in zip(need, ok):
                    if not good:
                        wait()
                    cur[u] = [int(u)] if good else [int(v) for v in np.atleast_1d(c.chunkedgraph.get_latest_roots(int(u)))]
            return {u: cur[u] for u in ids}

        def recount(pairs):
            """local synapse snapshot (faab.synsnap) caught up to now, self-contacts removed"""
            latest_of({u for u, _ in pairs})
            wait()
            try:
                e = synsnap.Snapshot(log=lambda *_: None).edges(
                    pre=sorted({v for u, _ in pairs for v in cur[u]}), post=sorted({int(cc) for _, cc in pairs}),
                    when="now", client=c)
            except Exception as ex:
                print(f"  recount failed ({str(ex)[:80]}); collapsed rows get their nsyn summed")
                return {}
            finally:
                last[0] = time.time()
            n = {(int(p), int(q)): int(k) for p, q, k in zip(e.pre, e.post, e.n)}
            return {(u, cc): sum(n.get((v, int(cc)), 0) for v in cur[u]) for u, cc in pairs}

        def recount_out(cell, ids):
            """synapses from a collapsed cell onto each downstream id as written (all current pieces of a stale id),
            local synapse snapshot caught up to now (T4T5-1 / T4T5-2 rows, 2026-11-11)"""
            latest_of(ids)
            wait()
            try:
                e = synsnap.Snapshot(log=lambda *_: None).edges(
                    pre=[int(cell)], post=sorted({v for u in ids for v in cur[u]}), when="now", client=c)
            except Exception as ex:
                print(f"  recount failed ({str(ex)[:80]}); collapsed rows get their per-partner nsyn summed")
                return {}
            finally:
                last[0] = time.time()
            n = {int(q): int(k) for q, k in zip(e.post, e.n)}
            return {u: sum(n.get(v, 0) for v in cur[u]) for u in ids}

        def seatable_status(x):
            """the row's SeaTable status ('' when its cell is not in SeaTable or has none): it wins for the cell"""
            mm = M.get((x["tab"], x["row"]), {})
            if not mm.get("via"):
                return ""
            # only when the match was made on the cell the row names now: a hand edit after the match (2026-11-29:
            # root_id_curr 648518347584134065 typed on the wrong row, set back to 648518347755736098) leaves the old
            # match's status behind, which would spread to every row of the cell
            matched = mm.get("root_at_xyz", "") if mm.get("via") == "xyz" else mm.get("root_id_curr", "")
            if cell_of(x) != matched:
                return ""
            sts = [t for t in dict.fromkeys(v.strip() for v in mm.get("st_status", "").split(";")) if t]
            return "; ".join(sts)

        reconcile(wb, B, rows, cell_of, sizes, yellow, recount=recount, latest_of=latest_of, recount_out=recount_out,
                  seatable_status=seatable_status, keep_status=(lambda cell: cell in held) if held else None)

    # --- one-off row removals (after the collapse, so no later step uses the old row numbers)
    if a.drop:
        drop_rows(wb, B, a.drop)

    # --- left-eye PRs section
    if a.left_rows:
        add_left(wb, B, pd.read_csv(a.left_rows, sep="\t", dtype=str).fillna(""), a.left_link)
    if a.r7_candidates:
        add_r7_candidates(wb, B, pd.read_csv(a.r7_candidates, sep="\t", dtype=str).fillna(""), a.r7_link)
    ws = wb["PRs"]
    tid = T.tidy(ws)
    print(f"PRs tidy: {tid}; {T.lint_line(ws)}")

    # --- outputs
    full = os.path.join(TMP, f"{stamp}_synced_full.xlsx")
    wb.save(full)
    log = pd.DataFrame(B.log)
    log.to_csv(fig(f"{stamp}_seatable_sync_changes.tsv"), sep="\t", index=False)
    ad = pd.DataFrame(ann_diffs, columns=["tab", "row", "root_id_curr", "xyz", "annotation", "seatable_label", "kind",
                                          "proofreader", "st_annotator", "st_proofreader", "st_serial"])
    ad.to_csv(fig(f"{stamp}_annotation_discrepancies.tsv"), sep="\t", index=False)
    print(f"annotations that differ from SeaTable (left as they are): {ad.kind.value_counts().to_dict()}; "
          f"listed in figures/{stamp}_annotation_discrepancies.tsv (row numbers before collapsing)")
    base = openpyxl.load_workbook(a.baseline) if a.baseline else None
    for tab in [t for t in TABS if t in B.touched or t in a.export]:
        if base is not None and tab in base.sheetnames and same_tab(wb[tab], base[tab]):
            print(f"{tab}: same as {os.path.basename(a.baseline)} (values, highlights, date formats); not exported")
            continue
        w2 = openpyxl.load_workbook(full)
        for other in list(w2.worksheets):
            if other.title != tab:
                w2.remove(other)
        out = fig(f"{stamp}_FAABopticlobetargets-{tab}.xlsx")
        w2.save(out)
        print(f"wrote {out}")
    if soma_status:
        print(f"\nstatus says 'missing soma' but the cell has a nucleus now ({len(soma_status)} rows; tab, "
              f"root_id_orig, cell, status):")
        for x in soma_status:
            print("  " + "\t".join(x))
    print(f"\nchanges: {len(log)} cells; per tab and reason:")
    print(log.groupby(["tab", "why"]).size().to_string())
    print(f"full workbook {full}; log figures/{stamp}_seatable_sync_changes.tsv")


STAMP_TXT = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})?(?: UTC)?")
DECIMAL = re.compile(r"\d+\.\d+")


def same_text(x, y, tol=0.2, rel=0.03):
    """cell texts that differ only by a timestamp ('(updated 2026-11-29 20:52 UTC)' in block titles) or by decimals within
    tol or rel x the value (distances in columns, rebuilt from fresh synapses on every update) count as the same"""
    if x == y:
        return True
    x, y = STAMP_TXT.sub("<t>", x), STAMP_TXT.sub("<t>", y)
    if DECIMAL.sub("<d>", x) != DECIMAL.sub("<d>", y):
        return False
    return all(abs(float(p) - float(q)) <= max(tol, rel * max(abs(float(p)), abs(float(q))))
               for p, q in zip(DECIMAL.findall(x), DECIMAL.findall(y)))


def same_tab(a, b):
    """two worksheets hold the same content: every cell's text (same_text), solid highlight colour, and (for dates)
    number format"""
    if (a.max_row, a.max_column) != (b.max_row, b.max_column):
        return False
    for ra, rb in zip(a.iter_rows(), b.iter_rows()):
        for x, y in zip(ra, rb):
            if isinstance(x.value, str) and isinstance(y.value, str) and x.value != y.value \
                    and x.value.strip() == y.value.strip():
                return False  # whitespace was trimmed (cell_text strips, so same_text cannot see it)
            if not same_text(s(x.value), s(y.value)):
                return False
            fx = x.fill.fgColor.rgb if x.fill is not None and x.fill.fill_type == "solid" else None
            fy = y.fill.fgColor.rgb if y.fill is not None and y.fill.fill_type == "solid" else None
            if fx != fy:
                return False
            if isinstance(x.value, datetime.datetime) and x.number_format != y.number_format:
                return False
    return True


def add_left(wb, B, L, link):
    """append the L side section below the last row of the PRs tab, styled like the R side's"""
    ws = wb["PRs"]
    a_col = [s(ws.cell(r, 1).value) for r in range(1, ws.max_row + 1)]
    r_title = next(i + 1 for i, t in enumerate(a_col) if t.startswith(">>> additional R side"))
    r_group = next(i + 1 for i, t in enumerate(a_col) if i + 1 > r_title and re.fullmatch(r"group \d+", t))
    r_head = r_group + 1
    hdr = {s(ws.cell(r_head, c).value): c for c in range(1, ws.max_column + 1) if s(ws.cell(r_head, c).value)}
    r_data = next(r for r in range(r_head + 1, ws.max_row + 1) if s(ws.cell(r, hdr["status"]).value) == "candidate")
    width = ws.max_column
    last = max(r for r in range(1, ws.max_row + 1) if any(s(ws.cell(r, c).value) for c in range(1, width + 1)))

    def copy_row(src, dst):
        for c in range(1, width + 1):
            ws.cell(dst, c)._style = copy.copy(ws.cell(src, c)._style)
        ws.row_dimensions[dst].height = ws.row_dimensions[src].height

    r = last + 2
    copy_row(r_title, r)
    ws.cell(r, 1, ">>> additional L side putative PRs")
    if link:
        ws.cell(r, 4, "nglink")
        ws.cell(r, 5, link).hyperlink = link
    r += 2
    for g, sub in L.groupby(L.group.astype(int), sort=True):
        copy_row(r_group, r)
        ws.cell(r, 1, f"group {g}")
        r += 1
        copy_row(r_head, r)
        for name, c in hdr.items():
            ws.cell(r, c, name)
        r += 1
        for x in sub.to_dict("records"):  # not itertuples: 'class' is a keyword
            copy_row(r_data, r)
            for name in ("root_id_orig", "class", "root_id_curr", "xyz", "status", "proofreader", "notes", "SeaTable"):
                if name in hdr:
                    ws.cell(r, hdr[name], x[name] or None)
            r += 1
        r += 1
    B.log.append(dict(tab="PRs", row=last + 2, column="", old="", new=f"{len(L)} rows in {L.group.nunique()} groups",
                      why="L side section added"))
    B.touched.add("PRs")


R7_EXTRA = ("distance_um", "R7_match")  # the subtable's two own columns, right of 'link' ('distance_columns' until
#                                         2026-12-29; scripts/sheets/distance_um.py converted the sheet's subtable)


def add_r7_candidates(wb, B, C, link):
    """append the '>>> additional R7 candidates' subtable below the last row of the PRs tab (David 2026-12-24: "a
    separate 'Additional R7 candidates' subtable to the PRs sheet under the other groups, sorted by proximity to the
    home column"): one title line, one header (the groups' columns up to 'link', then R7_EXTRA), one row per cell in
    the order of C (nearest first). The rows are in no group (faab.pr.prs_tab.CANDIDATES); a cell that joins a group
    leaves the subtable at the next tidy. Cells already on the tab are skipped. Styled like the R side's rows."""
    ws = wb["PRs"]
    a_col = [s(ws.cell(r, 1).value) for r in range(1, ws.max_row + 1)]
    if any(t.startswith(T.CANDIDATES) for t in a_col):
        print("PRs: the R7 candidates subtable is already there; nothing added")
        return
    r_title = next(i + 1 for i, t in enumerate(a_col) if t.startswith(">>> additional R side"))
    r_group = next(i + 1 for i, t in enumerate(a_col) if i + 1 > r_title and re.fullmatch(r"group \d+", t))
    r_head = r_group + 1
    hdr = {s(ws.cell(r_head, c).value): c for c in range(1, ws.max_column + 1) if s(ws.cell(r_head, c).value)}
    r_data = next(r for r in range(r_head + 1, ws.max_row + 1) if s(ws.cell(r, hdr["status"]).value) == "candidate")
    width = ws.max_column
    last = max(r for r in range(1, ws.max_row + 1) if any(s(ws.cell(r, c).value) for c in range(1, width + 1)))
    names = [n for n, c in sorted(hdr.items(), key=lambda kv: kv[1]) if c <= hdr["link"]]
    cols = {n: hdr[n] for n in names}
    cols.update({n: hdr["link"] + 1 + k for k, n in enumerate(R7_EXTRA)})
    have = {s(ws.cell(r, c).value) for r in range(1, last + 1) for c in (hdr["root_id_orig"], hdr["root_id_curr"])}
    C = C[~C.root_id_orig.isin(have) & ~C.root_id_curr.isin(have)]

    def copy_row(src, dst):
        for c in range(1, width + 1):
            ws.cell(dst, c)._style = copy.copy(ws.cell(src, c)._style)
        ws.row_dimensions[dst].height = ws.row_dimensions[src].height

    r = last + 2
    copy_row(r_title, r)
    ws.cell(r, 1, f"{T.CANDIDATES}, R side: {len(C)} cells with R7-like synapses that are in no group yet, nearest to PR "
                  "group 1 first (found by synapse position, not yet checked by eye)")
    if link:
        ws.cell(r, 4, "nglink")
        ws.cell(r, 5, link).hyperlink = link
    r += 1
    copy_row(r_head, r)
    for name, c in cols.items():
        ws.cell(r, c, name)
    r += 1
    for x in C.to_dict("records"):
        copy_row(r_data, r)
        if not x.get("notes") and x.get("tracked_in"):  # the cell is on another tab under another label
            x["notes"] = f"also on the {x['tracked_in']} tab"
        for name in ("root_id_orig", "class", "root_id_curr", "xyz", "status", "notes"):
            if name in cols:
                ws.cell(r, cols[name], x.get(name) or None)
        d = x.get("dist_um", "")  # um, listed to the nearest 25 (the rows table needs a dist_um column since 2026-12-29)
        ws.cell(r, cols["distance_um"], int(round(float(d) / 25.0) * 25) if str(d) not in ("", "nan") else None)
        ws.cell(r, cols["R7_match"], x.get("match") or None)
        r += 1
    B.log.append(dict(tab="PRs", row=last + 2, column="", old="", new=f"{len(C)} rows", why="R7 candidates subtable added"))
    B.touched.add("PRs")
    print(f"PRs: R7 candidates subtable added below row {last}: {len(C)} rows")


if __name__ == "__main__":
    main()
