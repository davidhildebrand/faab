"""One update of the tracking workbook from David's latest backup - the steps that run on EVERY update (David,
2026-10-31: row consolidation and reconciliation every time):
  0. faab.synsnap.refresh()       new synapse checkpoints (David 2026-11-10: always before querying / updating sheets)
  1. seatable_fetch.py          fresh SeaTable snapshot with live roots
  2. seatable_match.py BOOK       every row's live root at its xyz vs SeaTable
  3. cell_consistency.py BOOK     fragment-noted cells sized (L2 chunks) and cells on several rows that disagree
  4. seatable_sync.py BOOK --match <2> --reconcile --sizes <3> [--edits E.json]
                                  SeaTable rules, roots, dates, MISMATCH flags, hand edits, then faab.partners.reconcile
                                  (same-block twins collapsed, self rows removed, one tracking per cell)
Optional step after the fetch: --add-inputs (scripts/partners/target_inputs_block.py adds the 'more inputs' subtable
to PRg1toT4T5 when the backup lacks it) or --add-in2 (scripts/partners/hop_in2_block.py: hop-in-1 / hop-in-2 blocks
first, 2026-11-10); the later steps then run on its full workbook and the sync exports PRg1toT4T5. Then, on every
update unless --no-t4t5-sort, scripts/partners/t4t5_sort.py (2026-11-12): T4T5-1 / T4T5-2 rows ordered by distance from
the PR group 1 column, putative-LMC notes on T4T5-2 rows, the distance column far right. Point lookups share
the supervoxel cache (faab.clients.cave.supervoxels_at_xyz), so only the first step reads new points. After the
T4/T5 sort, --add-t4t5s IDS.txt runs scripts/sheets/t4t5s_add.py (2026-12-19): those PRg1toT4T5 cells labeled T4 / T5
join the T4T5s tab ('annotated'), each placed where the home-column sort would put it (T4T5s is exported). After the
T4/T5 sort, --home-sort TAB ... (e.g. T4T5s) and --renumber-prs run scripts/sheets/home_column_sort.py (2026-11-25) with
the lines the sort just saved: those tabs ordered by distance from the PR group 1 column, and the right-side PR groups
nobody has worked on renumbered by their distance from PR group 1 (a one-off, David 2026-11-25). Before the
T4/T5 sort, unless --no-membership, scripts/sheets/membership_check.py --apply (2026-11-21): every block's rule is
applied again to today's connectivity (rows recounted; rows below the criteria moved down and noted, or removed when
nobody worked on them; newly qualifying cells added); the tabs it changes are exported. Each step's output
goes to tmp/<stamp>_update_<step>.log; the summaries and the exports
(figures/sheets/<stamp>_FAABopticlobetargets-<tab>.xlsx) are printed.
Usage: update_book.py BACKUP.xlsx [--edits E.json] [--add-inputs | --add-in2] [--no-t4t5-sort] [--add-t4t5s IDS.txt]
       [--t4t5-block-top] [--home-sort T4T5s ... [--targets-first | --targets-up]] [--renumber-prs [--renumber-also 55 58 71]] [--clear-fill FFD9EAD3 ...]
Since 2026-12-29 (David: "rebuild the PR+3 targets from the census"; "Going forward, let's use full sets"): the
membership step runs with --census-targets (every T4T5s cell with a PR group 1 path is a target; the T4T5 block sorted
by distance) and --t4t5-2-max-um 20 (new T4T5-2 rows only within 20 um of the PR group 1 axis), and runs a
second time when T4T5-1 gained rows (T4T5-2's seeds are the T4T5-1 rows); the T4/T5 sort writes each block's
'inclusion criteria: ...' row and the T4T5s tab's (A2); scripts/sheets/t4t5_priority.py is the last step (pale pink
status cells of the top NEW T4T5-2 rows; its PRg1toT4T5 export replaces the sync's). --new-fill AARRGGBB marks the rows
an update adds to PRg1toT4T5 (column A and the status cell; one-off).
--clear-fill (2026-12-05, one-off): the sync removes these fill colors from the tracking tabs (not SynCutouts).
--hold-status is the default since 2026-12-18: a worked status that differs from SeaTable's stays as typed (proofreaders
update both, the bot asks which is right); --no-hold-status copies SeaTable's status as before."""
import argparse
import os
import re
import subprocess
import sys

from faab import synsnap
from faab.config import TMP
from faab.partners.sheet import utc_stamp

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
NOISE = re.compile(r"Segmentation IDs|it/s\]|s/it\]|^\s*$")


def run(name, args, stamp):
    log = os.path.join(TMP, f"{stamp}_update_{name}.log")
    p = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    out = p.stdout + p.stderr
    open(log, "w", encoding="utf-8").write(out)
    lines = [ln for ln in re.split(r"[\r\n]", out) if not NOISE.search(ln)]
    print(f"\n== {name} (log {log})")
    print("\n".join(lines[-40:]))
    if p.returncode:
        sys.exit(f"{name} failed (exit {p.returncode}); see {log}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("book")
    ap.add_argument("--edits")
    ap.add_argument("--add-inputs", action="store_true")
    ap.add_argument("--add-in2", action="store_true")
    ap.add_argument("--no-t4t5-sort", action="store_true", help="skip scripts/partners/t4t5_sort.py")
    ap.add_argument("--t4t5-block-top", action="store_true",
                    help="t4t5_sort.py moves the target T4/T5 block (PR+3) to the top of PRg1toT4T5 and titles it T4T5")
    ap.add_argument("--add-t4t5s", metavar="IDS.txt",
                    help="scripts/sheets/t4t5s_add.py: these PRg1toT4T5 cells labeled T4 / T5 join the T4T5s tab")
    ap.add_argument("--no-membership", action="store_true", help="skip scripts/sheets/membership_check.py --apply")
    ap.add_argument("--export", nargs="+", default=[], help="tabs the sync exports even when it changes nothing there")
    ap.add_argument("--home-sort", nargs="+", default=[], metavar="TAB",
                    help="tabs scripts/sheets/home_column_sort.py orders by distance from the PR group 1 column")
    ap.add_argument("--targets-first", action="store_true",
                    help="with --home-sort: the PR group 1 target cells (PRg1toT4T5 PR+3) first in each block")
    ap.add_argument("--targets-up", action="store_true",
                    help="with --home-sort, instead of the sort: only move the PR group 1 target rows to the top of each block")
    ap.add_argument("--renumber-prs", action="store_true",
                    help="renumber the right-side PR groups nobody has worked on by distance from PR group 1 (one-off)")
    ap.add_argument("--clear-fill", nargs="+", default=[], metavar="RGB",
                    help="seatable_sync.py removes these fill colors from the tracking tabs, not SynCutouts (one-off)")
    ap.add_argument("--drop", nargs="+", default=[], metavar="TAB:ROOT",
                    help="seatable_sync.py removes the rows of TAB on that root (root_id_orig or root_id_curr; one-off)")
    ap.add_argument("--r7-candidates", metavar="ROWS.tsv",
                    help="seatable_sync.py adds the '>>> additional R7 candidates' subtable at the end of the PRs tab (one-off)")
    ap.add_argument("--r7-link", default="", help="with --r7-candidates: the link on the subtable's title line")
    ap.add_argument("--renumber-also", nargs="+", default=[], metavar="N",
                    help="with --renumber-prs: these worked-on groups too, unless a SeaTable note names their number")
    ap.add_argument("--census-targets", action=argparse.BooleanOptionalAction, default=True,
                    help="membership_check.py: every T4T5s cell with a PR group 1 path joins the T4T5 (PR+3) block "
                         "(David 2026-12-29: \"rebuild the PR+3 targets from the census\"; ON AT EVERY UPDATE, his "
                         "choice the same day; --no-census-targets leaves the block alone)")
    ap.add_argument("--hold-target-inputs", action="store_true",
                    help="with --census-targets: the other blocks' rules do not count the targets added in this run")
    ap.add_argument("--new-fill", default="", metavar="AARRGGBB",
                    help="fill column A and the status cell of the rows this update adds to PRg1toT4T5 (membership and "
                         "the T4/T5 sort; one-off highlight)")
    ap.add_argument("--t4t5-2-max-um", type=float, default=20.0,
                    help="membership_check.py: cells farther than this many um from the PR group 1 axis are not ADDED "
                         "to T4T5-2 (rows the block has stay); the block's inclusion criteria row names the limit. "
                         "David chose 5 columns on 2026-12-29 (of 4 / 5 / 6 / none), then 20 um (of 25 / 20 / 15) "
                         "when the sheet's distances went to um that night")
    ap.add_argument("--no-priority", action="store_true",
                    help="skip scripts/sheets/t4t5_priority.py (the pale pink status cells of the top NEW T4T5-2 rows)")
    ap.add_argument("--hold-status", action=argparse.BooleanOptionalAction, default=True,
                    help="seatable_sync.py leaves a worked status that differs from SeaTable's as typed (the bot asks "
                         "the people which is right; David 2026-12-13). ON BY DEFAULT since 2026-12-18 (David: "
                         "\"Individual proofreaders should be updating both\"); --no-hold-status copies SeaTable's")
    a = ap.parse_args()
    stamp = utc_stamp()
    book = os.path.abspath(a.book)
    export = ["--export", *a.export] if a.export else []
    # new synapse checkpoints first (David 2026-11-10); the steps' own queries then find them current
    print(f"== synapse snapshot: newest checkpoint {synsnap.refresh(max_age_h=synsnap.AUTO_REFRESH_H)}", flush=True)
    run("seatable_fetch", [os.path.join(HERE, "seatable_fetch.py")], stamp)  # first: the block steps read it too
    for flag, script in ((a.add_inputs, "target_inputs_block.py"), (a.add_in2, "hop_in2_block.py")):
        if flag:
            out = run(script.split("_block")[0], [os.path.join(SCRIPTS, "partners", script), "--book", book], stamp)
            book = re.search(r"full workbook (\S+\.xlsx)", out).group(1)
            export = ["--export", *dict.fromkeys(a.export + ["PRg1toT4T5"])]
    if not a.no_membership:  # every update (David 2026-11-21): block membership follows connectivity
        m_args = ((["--census-targets"] if a.census_targets else [])
                  + (["--hold-target-inputs"] if a.hold_target_inputs else [])
                  + (["--new-fill", a.new_fill] if a.new_fill else [])
                  + (["--t4t5-2-max-um", str(a.t4t5_2_max_um)] if a.t4t5_2_max_um is not None else []))
        out = run("membership", [os.path.join(HERE, "membership_check.py"), book, "--apply"] + m_args, stamp)
        book = re.search(r"full workbook (\S+\.xlsx)", out).group(1)
        tabs_m = re.search(r"changed tabs: ?(.*)", out).group(1).split()
        grew = re.search(r"^\s+T4T5-1\s+rows\s+\d+\s+removed\s+\d+\s+moved\s+\d+\s+added\s+([1-9]\d*)", out, re.M)
        if grew and not a.hold_target_inputs:
            # T4T5-2's seeds are the T4T5-1 ROWS, so the cells that feed the T4T5-1 rows just added join one pass
            # later (David 2026-12-29: "We will want to update T4T5-2"): a second pass whenever T4T5-1 grew
            out = run("membership_pass2", [os.path.join(HERE, "membership_check.py"), book, "--apply"] + m_args, stamp)
            book = re.search(r"full workbook (\S+\.xlsx)", out).group(1)
            tabs_m = list(dict.fromkeys(tabs_m + re.search(r"changed tabs: ?(.*)", out).group(1).split()))
        export = ["--export", *dict.fromkeys(a.export + (export[1:] if export else []) + tabs_m)] if tabs_m or export else export
    if not a.no_t4t5_sort:  # every update (David 2026-11-12): spatial order + putative-LMC notes of the T4T5 blocks
        out = run("t4t5_sort", [os.path.join(SCRIPTS, "partners", "t4t5_sort.py"), "--book", book]
                  + (["--targets-block-top"] if a.t4t5_block_top else [])
                  + (["--new-fill", a.new_fill] if a.new_fill else [])
                  + (["--t4t5-2-max-um", str(a.t4t5_2_max_um)] if a.t4t5_2_max_um is not None else []), stamp)
        book = re.search(r"full workbook (\S+\.xlsx)", out).group(1)
        # the sort marks PR groups too; keep the tabs earlier steps (membership) changed
        # T4T5s too since 2026-12-29: the sort keeps its inclusion criteria line (the sync skips a tab that is unchanged)
        export = ["--export", *dict.fromkeys((export[1:] if export else a.export) + ["PRg1toT4T5", "PRs", "T4T5s"])]
        lines = re.search(r"home-column lines saved: (\S+\.json)", out)
    if a.add_t4t5s:  # 2026-12-19: PRg1toT4T5 cells labeled T4 / T5 added to the T4T5s tab, placed by distance
        args = [os.path.join(HERE, "t4t5s_add.py"), book, a.add_t4t5s]
        if not a.no_t4t5_sort and lines:
            args += ["--lines", lines.group(1)]
        out = run("t4t5s_add", args, stamp)
        hit = re.search(r"full workbook (\S+\.xlsx)", out)
        if hit:
            book = hit.group(1)
            export = ["--export", *dict.fromkeys((export[1:] if export else a.export) + ["T4T5s"])]
    if a.home_sort or a.renumber_prs:  # 2026-11-25: tabs by distance from the PR group 1 column; PR group renumbering
        args = [os.path.join(HERE, "home_column_sort.py"), book]
        if a.home_sort:
            args += ["--tabs", *a.home_sort] + (["--targets-first"] if a.targets_first else []) + (["--targets-up"] if a.targets_up else [])
        if a.renumber_prs:
            args.append("--renumber-prs")
            if a.renumber_also:
                args += ["--renumber-also", *a.renumber_also]
        if not a.no_t4t5_sort and lines:
            args += ["--lines", lines.group(1)]
        out = run("home_column_sort", args, stamp)
        book = re.search(r"full workbook (\S+\.xlsx)", out).group(1)
        tabs_h = re.search(r"changed tabs: ?(.*)", out).group(1).split()
        export = ["--export", *dict.fromkeys((export[1:] if export else a.export) + tabs_h)] if tabs_h or export else export
    # every update (David 2026-12-25: "TwigSub root_id_curr update should continue to run later"): the twig capture
    # run list's root_id_curr / status; a few CAVE calls unless new ids were added
    out = run("twigsub", [os.path.join(HERE, "twigsub_tab.py"), book], stamp)
    hit = re.search(r"full workbook (\S+\.xlsx)", out)
    if hit:
        book = hit.group(1)
        export = ["--export", *dict.fromkeys((export[1:] if export else a.export) + ["TwigSub"])]
    out = run("seatable_match", [os.path.join(HERE, "seatable_match.py"), book], stamp)
    match = re.search(r"written (\S+_seatable_match\.tsv)", out).group(1)
    out = run("cell_consistency", [os.path.join(HERE, "cell_consistency.py"), book], stamp)
    sizes = re.search(r"written (\S+_cell_consistency\.tsv)", out).group(1)
    args = [os.path.join(HERE, "seatable_sync.py"), book, "--match", match, "--reconcile", "--sizes", sizes, *export,
            "--baseline", a.book]  # tabs identical to the backup are not exported (David 2026-11-29)
    if a.edits:
        args += ["--edits", a.edits]
    if a.clear_fill:
        args += ["--clear-fill", *a.clear_fill]
    if a.drop:
        args += ["--drop", *a.drop]
    if a.r7_candidates:
        args += ["--r7-candidates", os.path.abspath(a.r7_candidates), "--r7-link", a.r7_link]  # the sync marks PRs as changed
    args.append("--hold-status" if a.hold_status else "--no-hold-status")
    out = run("seatable_sync", args, stamp)
    if not a.no_priority:
        # every update (David 2026-12-22; wired in 2026-12-29: "The pink NEW targets should definitely be updated based
        # on the new entries"): the top NEW T4T5-2 rows by nsyn_out get the pale pink status cell, on the sync's
        # workbook; its PRg1toT4T5 export replaces the sync's
        full = re.search(r"full workbook (\S+\.xlsx)", out).group(1)
        run("t4t5_priority", [os.path.join(HERE, "t4t5_priority.py"), full], stamp)


if __name__ == "__main__":
    main()
