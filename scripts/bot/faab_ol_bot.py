"""faab-ol-bot: a daily check of the FAAB optic-lobe tracking sheet, reported to Slack (David 2026-11-15: "build
faab-ol-bot that initially just points out common errors such as xyz not matching root_id_curr, mismatches in status
across sheets, two users assigned the same cell on different sheets"). Read-only everywhere: the sheet (an xlsx backup,
or the live Google Sheet exported with a read-only service account), SeaTable (one query, opened read-only), CAVE (the
default view key; 3-4 calls >= 2 s apart, point lookups cached in tmp/sv_at_xyz.json), and Slack only receives
messages, and only with --post.

Checks (every tab except backup copies named '<tab>_bYYMMDDd'):
  xyz_off_cell  root_id_curr is a current root but the xyz is on another cell, or on no cell (stale ids are not
                reported: every sheet update replaces them with the root at the xyz)
  status        one cell on several rows with different statuses, one of them a word the update's ranking does not
                know (a typo, say). Differences between known statuses are not reported: the update copies the best
                status onto every row (faab.partners.reconcile.RANK, checked > proofread > ... > review > ... >
                stopped; David 2026-11-15: "checked > proofread. checked > review."). Blank, NEW, NEW-DUP and
                candidate are ignored
  proofreader_collision  two rows of one cell each naming someone the other row does not (names compared by
                initials: 'Nandita D' = 'ND'); a row listing everyone on another row plus a new name is not reported.
                Usually a fragment row someone extended until it merged into a cell another person had proofread;
                every sheet update writes all the names on each row of the cell (called proofreaders until
                2026-12-13)
  bad_id        a number in root_id_orig / root_id_curr that is not an 18-digit id (a digit missing, 6.48518E+17);
                text rows (block titles, group lines, notes) are skipped
  rounded_id    root_id_orig / root_id_curr stored as a NUMBER: Google Sheets keeps 15 significant digits, so the id
                read back is not the one pasted (the sheet update repairs root_id_curr when the xyz confirms it)
  bad_xyz       a row with an 18-digit root id whose xyz is not three numbers
  annotation    the row's annotation and the SeaTable label in its own SeaTable column ('present: <label>', written
                by the sheet update) name different types ('L5' vs 'ol_intrinsic / visual / Mi'): the annotator is asked
                which is right (David 2026-11-20: conflicts are resolved by people, never overwritten)
  types_not_in_seatable  the annotation names a type SeaTable lacks ('Tm' where SeaTable says 'ol_intrinsic / visual',
                'L2?' under SeaTable's 'LMC'): add it to SeaTable? An older or shorter copy of SeaTable's label is not
                reported (faab.partners.annotation; called annotation_finer until 2026-12-04)
  not_in_seatable  a cell with a done status on the sheet (adequate, complete, proofread, checked; also inside a
                list such as 'needs_extending; adequate') that no SeaTable row is on: no aedes_main row's supervoxel
                resolves to the cell now (David 2026-11-24). A SeaTable row with an old root id, or one whose
                supervoxel is on a split-off piece, does not count, since it shows another cell. A sheet SeaTable
                column that says 'present' / 'added' is quoted (the mark is stale). Needs read access to SeaTable
                (FAAB_SEATABLE_TOKEN, below); without it the check is skipped and the summary says so
  unknown_people  a proofreader / checker name the roster (faab.partners.people = the sheet's Users tab;
                FAAB_OL_BOT_PEOPLE) does not know, one issue per name (David 2026-12-05: people as initials,
                "used/enforced"); every sheet update converts the names it knows, so these are typos or new people.
                Without a roster the check is skipped and the summary says so
  status_vs_seatable  a cell that SeaTable has, whose status on a sheet row differs from SeaTable's (David
                2026-12-05: "cases where status is different from sheet to SeaTable"), one issue per cell. Statuses
                are compared as sets of words ('adequate; needs_extending'), case and order ignored; a SeaTable row
                with no status counts as a difference. Rows the update fills by itself (blank, NEW, NEW-DUP,
                candidate) are not reported, and neither is the sheet's 'checked' where SeaTable says adequate or
                proofread (David 2026-12-13: the checker and chk_date columns keep the check). Since 2026-12-18 the sheet update
                leaves such a status as typed (--hold-status default; David: "Individual proofreaders should be updating
                both"), so the proofreader fixes whichever of the two is wrong. Same SeaTable read as not_in_seatable
  incomplete_label  a SeaTable row on a cell of the sheet whose label leaves a field blank that the other rows of
                its type fill in (David 2026-12-09: "flag SeaTable rows with incomplete labels if matching other
                types with more complete labels"; type 'T5' alone where the other T5 rows say 'ol_intrinsic / visual
                / T5'). The row's type = its finest filled field (type, else subsubclass, subclass, class); a
                coarser blank field is reported when at least 3 other rows of that type, and more than half of them,
                carry one same value there (incomplete_labels). Named: the sheet's proofreaders and the SeaTable
                row's annotators. SeaTable rows of cells not on the sheet are not reported. Same SeaTable read
  annotator_missing  a SeaTable row on a cell of the sheet that names a proofreader but no annotator (David
                2026-12-29: "proofreader exists but annotator does not. When someone adds to SeaTable for the first
                time, they should put their initials as annotator. If they were also the proofreader, they should
                put their initials there, too"). The rule is at least ONE annotator (David 2026-12-30): a row
                with any annotator passes, whoever its proofreaders are, and the proofreaders are never compared
                with the annotators. One issue per SeaTable row; named: the row's proofreaders in
                SeaTable. SeaTable rows of cells not on the sheet are not reported (on 2026-12-29: 101 of the 326
                such rows were on the sheet). Same SeaTable read
  twig_status   an optic-lobe SeaTable row (superclass ol_intrinsic, ol_sensory, visual_projection or
                visual_centrifugal; on the sheet or not) whose status is a done word other than twigs_reviewed, on a
                cell that was the SUBJECT of a twig capture run (David 2026-12-29: "add a bot check for the twig
                capture status"). The record is the CAVE table twig_capture_decisions (one row per decision, from
                2026-10-06; a run's decisions sit mostly on its own cell, the 1-2 strays on neighbors do not count);
                who ran it = the CAVE user of the run's accepted merges (their operation ids are in the table,
                get_operation_details names the user), matched to the roster's "cave" ids. Reported only when that
                person is on the OL team (people outside it are never asked; a run with no accepted merge names
                nobody and is not reported). Cells still needing work (needs_extending, missing soma) are not
                reported: twigs_reviewed means backbone proofread AND twig capture. Costs one table query, one
                get_roots call and, for operations not seen before (cache/twig_ops.json), one get_operation_details
                call per 2,000; skipped with a note when CAVE fails or there is no roster. Same SeaTable read
  stale_in_progress  a cell with a row 'in progress' for STALE_DAYS (10; FAAB_OL_BOT_STALE_DAYS) or more whose root
                has not changed (no merge or split) for as long (David 2026-12-18; on 12-14, 57 of 86 cells in
                progress had never been edited). Claimed since = the row's pr_date, else the first day the daily
                check saw the row 'in progress' (in_progress.json, kept from 2026-12-18 on); last edit = the root's
                creation time (one get_root_timestamps call). A proofreader still on it re-dates pr_date
A row's cell = its root_id_curr while that is current, else the root at its xyz. Cells are named by full root ids and
tabs, never row numbers (rows move).
Where it keeps things (2026-12-04): the secrets in ~/.config/faab-ol-bot/env (private); everything else in one folder
next to the code, ~/faab-ol-bot/state on the Ubuntu machine (FAAB_OL_BOT_HOME overrides): settings.json, state.json,
last_run.txt, serve.log + logs/, reports/, activity/, cache/, in_progress.json (stale_in_progress), and snapshots/
(dated backups: the live sheet, <stamp>_FAAB_OpticLobeTargets_BotSnapshot.xlsx, ~1.3 MB, David 2026-12-18; and since
2026-12-28 SeaTable's whole aedes_main table under the same stamp, <stamp>_SeaTable_aedes_main_BotSnapshot.tsv.gz,
~1.8 MB, with SeaTable's row ids. Taken by every daily check and, with --serve, every hour on the hour
(since 2026-12-29; before that at the check's minute, :30. David 2026-12-28: "every hour unless the 'current' backup is byte identical to the previous backup, in which case it
is deleted"): a new backup that holds the same as the last one kept is deleted (keep_if_changed: the same bytes for
SeaTable; for the sheet the same cells, formatting, links, and notes, because Google's export of an unchanged sheet
is never the same bytes twice). Kept ones are never deleted. --no-snapshot turns all of it off; --backup-now takes
the two by the same rule and stops; --seatable-backup-now takes one SeaTable copy, kept whatever it holds, and stops;
a backup that fails at the daily check is named in the report, an hourly one that fails is in serve.log).
Before 2026-12-04 it was tmp/faab_ol_bot (move it: see the guide).
Every report lists every open issue, every day, until it is resolved (David 2026-12-05: "it should report any existing
issues until they are resolved"); a day with none posts an all-clear. The DMs to people are gentler (David 2026-12-12:
"once an error has been DM'd to a user, give them 2-3 days to fix it before repeating the issue in a DM"): a person
gets a new issue at the next check, and an issue they already got only again after 'dm_repeat' days (the start: 3;
state.json keeps who got what when, for open issues only); a day with nothing new or due sends them no DM. state.json keeps the last report's issues, so the
new ones are marked *new* (and listed first) and the summary counts those resolved since; an issue that was fixed and
comes back is new again. --no-state neither reads nor writes the state (for test runs); --all is accepted, no effect.
Output: reports/<stamp>_message.md (the Slack text) and <stamp>_issues.tsv. With --post: the summary goes to
the channel and the details into its thread (both as the bot). Without --post nothing leaves this computer.
Config (read from the environment, or from ~/.config/faab-ol-bot/env lines KEY=value; values are never printed):
  SLACK_BOT_TOKEN                 xoxb-... (Slack app 'faab-ol-bot', scope chat:write)        needed for --post
  FAAB_OL_BOT_CHANNEL             channel id, C...                                           needed for --post
  FAAB_SHEET_ID                   the id in the sheet's URL (/spreadsheets/d/<id>/edit)      needed for --live
                                  (or the whole URL); a sheet shared as 'anyone with the link can view' needs no more
  GOOGLE_APPLICATION_CREDENTIALS  optional: service-account JSON key, for a sheet NOT shared by link (shared with the
                                  service account as Viewer instead)
  FAAB_OL_BOT_PEOPLE              optional JSON {"initials or name": "Slack user id U..."} for @mentions
  FAAB_SEATABLE_TOKEN             read-only API token of the base holding aedes_main         needed for the SeaTable checks
                                  (without it, seaserpent's own SEATABLE_TOKEN is tried, still opened read-only)
  FAAB_SEATABLE_SERVER            optional, default https://flytable.mrc-lmb.cam.ac.uk/
  SLACK_APP_TOKEN                 xapp-... app-level token (scope connections:write)          needed for --listen
  FAAB_OL_BOT_OWNER               the owner's Slack member id U...: the one person who may change the bot's switches,
                                  and who gets its output when they are off (FAAB_OL_BOT_ONLY, the earlier name, counts)
  FAAB_OL_BOT_ADMINS              optional member ids (comma-separated): with the 'users' switch on, only they are
                                  answered (not set: anyone in the workspace)
  FAAB_OL_BOT_WIKI                optional: the address of the 'Common errors' wiki page that each section of a
                                  message links to (default WIKI_ERRORS, on this repo's wiki); 'off' = no links
Printed output is counts only (no names, no root ids).
The owner's switches (state/settings.json, set by DM; David 2026-12-04: "an owner-configurable flag for
whether sending output to other users and/or the channel should be on or off", replacing the solo mode of the same
day): 'channel' = the daily report goes to FAAB_OL_BOT_CHANNEL (off: to the owner's DM); 'users' = the bot answers
other people and @mentions them in reports (off: it writes to the owner only). Both start off. 'report' (David
2026-12-06: "an option to have daily report results flagged in channel or in DMs") = 'channel' (as above) or 'dms': the
full report goes to the owner, and each OL team member (teamOL true or "partly") gets the issues on rows with their
name by DM; every DM the bot sends a person is copied to the owner ("CC'd/copied"): daily DMs in the thread of the
owner's report, answers to commands in the owner's DM. With 'users' off the DMs are not sent and the owner gets them as
previews. 'both' (David 2026-12-09: "channel report plus DMs") = the report as 'channel' with nobody @mentioned, and
the DMs as 'dms', their copies in a thread in the owner's DM (with 'channel' off it is the same as 'dms').
'owner_on_dms' (David 2026-12-08: "I want the owner to be included on those DMs initially, so let's make an
option") = 'copy' (the start: as just described), 'group' (each daily DM goes to a group DM of the person, the owner
and the bot, the person @mentioned; needs the bot scope mpim:write, else the 1:1 DM and a copy saying why) or 'off'
(1:1 DMs, no copies). slack() checks the switches
before anything leaves the machine and refuses (unsent) any message to a destination that is off, and anything posted
anywhere but the owner's DM, the bot's channel, a person, or such a group DM. Also 'checks_off': checks left out of
every report (named as off in the summary, not remembered as posted).
Listener (--listen with --serve; David 2026-12-04): Socket Mode, so no open port, receives direct messages to the bot,
@mentions and /faab-ol. Commands: check (every open issue now, new = not in the last daily post; at most once per 10
minutes; the daily post's memory is not changed), cell ROOT_ID (the sheet's rows of one cell, also rows whose xyz is
on it now: one CAVE call, >= 10 s apart), status, checks, settings, help; the owner only: off NAME / on NAME (a check),
channel on|off, users on|off, report channel|dms|both, owner_on_dms copy|group|off, dm_repeat N, pause until DATE | A to B | off
(quiet periods, see pauses(): the daily check runs but posts nothing; also scripts/bot/pauses.tsv). Answers always go by direct message,
never into a channel, and an answer to anyone but the owner is copied to the owner (not with 'owner_on_dms' off); a greeting gets a hello and the list; whoever the bot does not
answer now (may_use) gets no answer at all. Needs the slack_sdk package (pip install -e 'faab[bot]').
Persistent mode (--serve, David 2026-11-15: run inside screen / tmux on the Ubuntu machine, like banc-bot): the process
stays up and runs the check every day at --at (UTC, default 06:30 = the quietest hour of the CAVE edit log), each run
in a fresh subprocess (so code updated with --pull, git pull --ff-only before each run, is used without a restart). A
failed run is retried after 15, 30 and 60 minutes; last_run.txt keeps the date of the last run, so a
restart does not repeat that day's post; started after the day's time, it waits for the next day unless --run-now.
Everything it does goes to the screen and to serve.log, which holds one UTC day: earlier days are in
logs/<stamp>_serve.log (kept, never deleted; ~10 KB a day).
Time-spent page (David 2026-11-21: "Generate on Ubuntu server and have it host the page"; daily, everyone; nothing
posted): --activity regenerates the proofreaders' editing-time page after each daily check (run_activity: CAVE edit
log, read-only, cached so a day costs a few calls; scripts/admin/user_activity_plot.py --all), --activity-now builds
it once. --site DIR publishes it as DIR/index.html for nginx (David 2026-12-04: a faab_usercontrib folder in his
site's web folder, password-protected; DIR must exist, made after the password is in place); --host instead serves it
at http://127.0.0.1:8765/ (--bind / --port) for an SSH tunnel. Per-person hours are sensitive: never unprotected.
Setup walkthrough: faab/docs/faab-ol-bot.md.
Usage: faab_ol_bot.py (--book BACKUP.xlsx | --live) [--post] [--all] [--no-state] [--max-lines 40]
       faab_ol_bot.py --serve [--post] [--pull] [--at 06:30] [--run-now] [--activity [--site DIR | --host]]
                      [--listen] [--book BACKUP.xlsx]
       faab_ol_bot.py --cell ROOT_ID (--book BACKUP.xlsx | --live)
       faab_ol_bot.py --activity-now [--site DIR]
       faab_ol_bot.py --backup-now | --seatable-backup-now"""
import argparse
import collections
import datetime
import json
import os
import re
import shutil
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import openpyxl
import pandas as pd

from faab.clients.cave import client as cave_client, roots_at_xyz, throttle
from faab.config import TMP
from faab.partners import annotation as AN
from faab.partners import people as PEOPLE
from faab.partners.reconcile import RANK, SEATABLE_STATUSES, rank, status_agrees
from faab.partners.sheet import cell_text as s, utc_stamp

# where the bot keeps things (David 2026-12-04: settings in tmp "seems like bad practice"; "I actually like the
# non-private/key settings staying somewhere self-contained but not within a tmp"): the secrets in CONFIG (private,
# ~/.config/faab-ol-bot/env); everything else in ONE folder next to the code, OUT = <folder holding the repo>/state
# (on the Ubuntu machine ~/faab-ol-bot/state; FAAB_OL_BOT_HOME overrides): settings.json, state.json, last_run.txt,
# serve.log + logs/, reports/, activity/ (the time-spent page's edit-log cache), cache/ (sheet downloads, cell
# answers). Until 2026-12-04 all of it was in tmp/faab_ol_bot.
REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the faab repository
CONFIG = os.path.expanduser("~/.config/faab-ol-bot/env")
CONFIG_DIR = os.path.dirname(CONFIG)
OUT = os.environ.get("FAAB_OL_BOT_HOME") or os.path.join(os.path.dirname(REPO_DIR), "state")
CACHE = os.path.join(OUT, "cache")
OLD_OUT = os.path.join(TMP, "faab_ol_bot")


def state_path():
    return os.path.join(OUT, "state.json")


def report_path(stamp, kind):
    """reports/<stamp>_message.md (the Slack text) or _issues.tsv (every open issue) of one check"""
    os.makedirs(os.path.join(OUT, "reports"), exist_ok=True)
    return os.path.join(OUT, "reports", f"{stamp}_{kind}")


def cache_path(name):
    os.makedirs(CACHE, exist_ok=True)
    return os.path.join(CACHE, name)
BACKUP_TAB = re.compile(r"_b\d{6}d$")
ID = re.compile(r"\d{18}")
XYZ = re.compile(r"-?\d+(?:\.\d+)?")
IGNORED_STATUS = {"", "new", "new-dup", "candidate"}
DONE = set(RANK[:RANK.index("adequate") + 1])  # checked, proofread, complete, adequate: should be in SeaTable
SEATABLE_SERVER = "https://flytable.mrc-lmb.cam.ac.uk/"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
# stale_in_progress: claim and last edit this many days old (David 2026-12-18: 10, "not 21")
STALE_DAYS = int(os.environ.get("FAAB_OL_BOT_STALE_DAYS", "10"))
TITLES = {  # plain labels for the proofreaders (no internal jargon)
    "xyz_off_cell": "xyz is not on the row's cell",
    "status": "one cell, different statuses on different rows, one of them not a known status",
    "proofreader_collision": "one cell, different people on different rows",
    "bad_id": "root id that is not an 18-digit id",
    "rounded_id": "root id stored as a number (Google Sheets keeps only 15 digits)",
    "bad_xyz": "row with a root id but no usable xyz",
    "annotation": "annotation differs from SeaTable's: which one is right?",
    "types_not_in_seatable": "annotation names a type that SeaTable does not have yet: add it to SeaTable?",
    "not_in_seatable": "adequate or proofread on the sheet, but no SeaTable row is on the cell: add it to SeaTable?",
    "pr_groups": "one photoreceptor listed in more than one PR group (a photoreceptor belongs to one group only)",
    "unknown_people": "name that is not on the Users tab (write the person's initials)",  # new ones last: `checks`
    "status_vs_seatable": "status on the sheet differs from SeaTable's: which one is right? (update both; the sheet "
                          "update leaves them as they are)",  # numbers stay
    "incomplete_label": "SeaTable label leaves fields blank that the other rows of the same type fill in: complete "
                        "it in SeaTable? (the next sheet update then shows the full label)",
    "stale_in_progress": f"'in progress' for {STALE_DAYS} days or more, and the cell has not been edited for "
                         f"{STALE_DAYS} days or more: still working on it?",
    "annotator_missing": "SeaTable row names a proofreader but no annotator at all: one annotator is enough, so add "
                         "the initials of whoever added the row to the annotator column (the proofreaders do not "
                         "each have to be annotators)",
    "twig_status": "twig capture was run on the cell, but its SeaTable status is not twigs_reviewed: set it to "
                   "twigs_reviewed if the run was finished",
}
# each check's heading in messages (David 2026-12-06: "make the headers to each subsection more clear ... not all
# lowercase ... clearly different subsections", then sentence case like his examples); TITLES stays as the one-line
# explanation under it
HEADINGS = {  # sentence case, "what is wrong (how)" (David 2026-12-06, e.g. "Incorrect `point_xyz` (not a point)")
    "xyz_off_cell": "Incorrect `point_xyz` (location on different root_id)",
    "status": "Incorrect `status` (not a known status word)",
    "proofreader_collision": "Conflicting `proofreader` (different people on one cell)",
    "bad_id": "Incorrect `root_id` (not 18 digits)",
    "rounded_id": "Incorrect `root_id` (stored as a number)",
    "bad_xyz": "Incorrect `point_xyz` (not a point)",
    "annotation": "Conflicting `annotation` (differs from SeaTable)",
    "types_not_in_seatable": "New `annotation` type (not in SeaTable yet)",
    "not_in_seatable": "Proofread but not in SeaTable",
    "pr_groups": "Photoreceptor assigned to >1 group",
    "unknown_people": "Unknown name (not on the Users tab)",
    "status_vs_seatable": "Conflicting `status` (differs from SeaTable)",
    "incomplete_label": "Incomplete SeaTable label (blank where the type's other rows are filled)",
    "stale_in_progress": "Stale `status` (in progress, no recent edits)",
    "annotator_missing": "Missing SeaTable `annotator` (proofreader listed, no annotator)",
    "twig_status": "Outdated `status` (twig capture run, not twigs_reviewed)",
}
assert set(HEADINGS) == set(TITLES)
KEEP_CASE = {"xyz"}  # first words of a TITLES sentence that stay lowercase in a message (section_head)
# the wiki page with one section per heading above (an example line, what it means, how to fix it): its source is
# docs/wiki/Common-errors.md, published by scripts/tools/wiki_publish.py. David 2026-12-12: "specific subsections for
# issues the bot finds so it can send users example solutions when DMing about errors". A section's heading there is
# the HEADINGS text, so its anchor is GitHub's slug of that text (help_url). FAAB_OL_BOT_WIKI overrides the page's
# address; 'off' leaves the links out. The pages live on this repo's own wiki, not the shared htem/faab wiki (David
# 2026-12-12); the file there is 'Optic-Lobe-Team-guides-4:-Common-errors.md' (title "Optic Lobe Team guides 4:
# Common errors", David 2026-12-13; the number orders the wiki's page list and comes from ORDER in wiki_publish.py,
# so a change of that order changes this address); the wiki ignores capitals in a page address, and '%3A' is the ':'
WIKI_ERRORS = "https://github.com/davidhildebrand/faab/wiki/optic-lobe-team-guides-4%3A-common-errors"
# earlier names of checks: still understood in commands and in settings.json, and remembered issues keep their place
RENAMED = {"annotation_finer": "types_not_in_seatable",  # 2026-12-04 (David: "'finer' seems like a weird name")
           "proofreaders": "proofreader_collision"}  # 2026-12-13 (David: not "a great setting name")


def rekey(key):
    """an issue key remembered under a check's earlier name ('proofreaders|<cell>|...') as it is written now, so a
    rename neither marks the issue new nor sends its DM again"""
    k, sep, rest = key.partition("|")
    return RENAMED.get(k, k) + sep + rest


LOADED = set()  # the keys load_config took from CONFIG (not from the environment)


def load_config():
    """KEY=value lines (an 'export ' prefix and quotes allowed) from CONFIG into the environment; existing variables
    win. Nothing is printed."""
    if not os.path.exists(CONFIG):
        return
    for line in open(CONFIG, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.removeprefix("export ").split("=", 1)
        if k.strip() not in os.environ:
            os.environ[k.strip()] = v.strip().strip("'\"")
            LOADED.add(k.strip())


def child_env():
    """the environment for a check run as a subprocess, without the values taken from CONFIG, so the child reads the
    file afresh (2026-12-04: a changed channel or owner reached the daily check only after a
    restart, because the inherited values won)"""
    return {k: v for k, v in os.environ.items() if k not in LOADED}


def need(*keys):
    missing = [k for k in keys if not os.environ.get(k)]
    if missing:
        sys.exit(f"missing config: {', '.join(missing)} (environment or {CONFIG}; see faab/docs/faab-ol-bot.md)")


def sheet_id():
    """FAAB_SHEET_ID: the id in the sheet's URL, or the whole URL"""
    v = os.environ["FAAB_SHEET_ID"].strip()
    m = re.search(r"/d/([\w-]+)", v)
    return m.group(1) if m else v


def export_live(path):
    """the live Google Sheet as xlsx. Without GOOGLE_APPLICATION_CREDENTIALS (David 2026-12-04: the sheet is shared as
    'anyone with the link can view'): its public xlsx export, no login; it stops with a clear message when the sheet is
    not shared that way. With it: the service account (scope drive.readonly: it cannot edit)."""
    need("FAAB_SHEET_ID")
    fid = sheet_id()
    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        import requests
        r = requests.get(f"https://docs.google.com/spreadsheets/d/{fid}/export", params={"format": "xlsx"},
                         timeout=180)
        if r.status_code != 200 or not r.content.startswith(b"PK"):  # an xlsx is a zip; a login page is HTML
            sys.exit(f"could not read the sheet through its link (HTTP {r.status_code}, "
                     f"{r.headers.get('Content-Type', '?').split(';')[0]}): is it shared as 'Anyone with the link: "
                     "Viewer'? If not, set up the service account (faab/docs/faab-ol-bot.md, Part 3)")
        open(path, "wb").write(r.content)
        return path
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2 import service_account
    cr = service_account.Credentials.from_service_account_file(
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"], scopes=["https://www.googleapis.com/auth/drive.readonly"])
    sess = AuthorizedSession(cr)
    r = sess.get(f"https://www.googleapis.com/drive/v3/files/{fid}/export", params={"mimeType": XLSX}, timeout=180)
    if r.status_code == 403 and "fileNotExportable" in r.text:  # an uploaded .xlsx, not a Google Sheet: download it
        r = sess.get(f"https://www.googleapis.com/drive/v3/files/{fid}", params={"alt": "media"}, timeout=180)
    if r.status_code != 200:
        sys.exit(f"could not read the sheet (HTTP {r.status_code}): {r.text[:300]}")
    open(path, "wb").write(r.content)
    return path


def numlike(v):
    """a value that looks like a number (a root id gone wrong: too few digits, 6.48518E+17, separators), as opposed
    to text such as a block title, a group line ('group 12'), or a note"""
    return bool(re.fullmatch(r"[\d\s.,eE+-]+", v)) and sum(ch.isdigit() for ch in v) >= 6


def scan(wb):
    """every row with a root id (or a number that should be one) in root_id_orig or root_id_curr, read under the
    nearest header row above it (a row naming xyz and a root id column); text rows (block titles, group lines, notes)
    and backup copies skipped"""
    rows = []
    for ws in wb.worksheets:
        if BACKUP_TAB.search(ws.title):
            continue
        cols, grp = None, None
        for r in range(1, ws.max_row + 1):
            vals = [ws.cell(r, c).value for c in range(1, ws.max_column + 1)]
            names = [s(v) for v in vals]
            m = re.fullmatch(r"group (\d+)", names[0]) if ws.title == "PRs" and names else None
            if m:  # PRs tab: the group the following rows belong to
                grp = int(m.group(1))
                continue
            if ws.title == "PRs" and names and names[0].startswith(">>>"):
                grp = None  # a section line ends the group above it: rows of the R7 candidates subtable are in no group
                continue
            if "xyz" in names and ("root_id_curr" in names or "root_id_orig" in names):
                cols = {n: i for i, n in enumerate(names) if n}
                continue
            if cols is None:
                continue
            v = {n: names[i] if i < len(names) else "" for n, i in cols.items()}
            if any(ID.fullmatch(v.get(k, "")) or numlike(v.get(k, "")) for k in ("root_id_orig", "root_id_curr")):
                # id cells stored as numbers: Google Sheets keeps 15 significant digits, so the id read back is not
                # the one pasted (2026-11-19: 648518347491044000 -> 648518347491043968, another real cell)
                num = [k for k in ("root_id_orig", "root_id_curr") if k in cols and cols[k] < len(vals)
                       and isinstance(vals[cols[k]], (int, float)) and abs(vals[cols[k]]) > 1e15]
                rows.append(dict(tab=ws.title, v=v, num=num, group=grp if ws.title == "PRs" else None))
    return rows


def initials(name):
    w = re.findall(r"[A-Za-zÀ-ÿ]+", name)
    return (w[0][0] + w[-1][0]).upper() if len(w) >= 2 else name.strip().upper()


def people(v):
    return frozenset(initials(x) for x in re.split(r"[;,/&]| and ", v) if x.strip())


def done(status):
    """a done status (DONE), alone or inside a list ('needs_extending; adequate')"""
    return bool({w.strip().lower() for w in re.split(r"[;,]", status)} & DONE)


LABEL_FIELDS = ("superclass", "class", "subclass", "subsubclass", "type")  # coarse -> fine, as the sheet's SeaTable column joins them
LABEL_MIN, LABEL_SHARE = 3, 0.5  # incomplete_label: at least 3 other rows of the type, and more than half of them, agree


class Cells(dict):
    """seatable_cells' answer, {live root: [the statuses of its SeaTable rows]}, with .rows = one dict per SeaTable
    row (root, serial, annotator, proofreader, the LABEL_FIELDS) for the incomplete_label and annotator_missing
    checks; None when those columns could not be read"""
    rows = None


def seatable_table():
    """SeaTable's aedes_main table, opened read-only (FAAB_SEATABLE_TOKEN, else seaserpent's own token)"""
    import seaserpent as ss
    tok = os.environ.get("FAAB_SEATABLE_TOKEN")
    return ss.Table("aedes_main", server=os.environ.get("FAAB_SEATABLE_SERVER", SEATABLE_SERVER), read_only=True,
                    progress=False, **({"base_token": tok} if tok else {}))


def seatable_snapshot(path):
    """A dated copy of the whole SeaTable aedes_main table (David 2026-12-28: "Set up daily SeaTable backups on the
    bot machine"): one line per row, every column as SeaTable gives it, then SeaTable's own row fields (_id = the row
    id, which finds a row in two copies and in SeaTable's activity log whatever its labels become; _ctime / _mtime /
    _creator / _last_modifier where given). Tab-separated, gzipped, written whole or not at all. The gzip header holds
    no time and no file name, so an unchanged table gives a byte-identical file (keep_if_changed relies on it). One
    read-only query, no CAVE call. Returns (rows, note); on no access (0, why) and nothing is written"""
    import gzip
    try:
        tab = seatable_table()
        recs = tab.query("SELECT * FROM aedes_main", no_limit=True)
        if not recs:
            return 0, "SeaTable copy: the table came back empty, nothing written"
        first = [str(c) for c in tab.columns]
        keys = list(dict.fromkeys(k for r in recs for k in r))
        cols = [k for k in first if k in keys] + sorted(k for k in keys if k not in first)
        # dtype=object: a number column with one empty cell would become float64 ('20870.0', rounded 18-digit ids)
        df = pd.DataFrame.from_records(recs, columns=cols).astype(object)
        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as fh, gzip.GzipFile(filename="", fileobj=fh, mode="wb", mtime=0) as gz:
            gz.write(df.to_csv(sep="\t", index=False).encode("utf-8"))
        os.replace(tmp_path, path)
    except Exception as e:  # no token, no network, a changed table, a full disk: the check itself goes on
        return 0, f"SeaTable copy failed ({type(e).__name__}): no copy of SeaTable was kept this time"
    return len(df), (f"SeaTable copy: {len(df)} rows, {len(cols)} columns, {os.path.getsize(path) / 1e6:.1f} MB, "
                     f"{os.path.basename(path)}")


SNAP_SHEET, SNAP_SEATABLE = "_FAAB_OpticLobeTargets_BotSnapshot.xlsx", "_SeaTable_aedes_main_BotSnapshot.tsv.gz"


def book_signature(path):
    """what a workbook holds, for 'did the sheet change?': per tab (in order) a hash of every cell's value, bold /
    italic / strike / underline, font and fill color, number format, link, and note, plus the merged ranges. Needed
    because Google's xlsx export of an UNCHANGED sheet differs from one download to the next (the order of its shared
    strings and styles, and the zip's times: measured 2026-12-28, two exports 20 s apart), so the files' bytes say
    nothing; this signature was equal for those two"""
    import hashlib

    def color(c):
        if c is None:
            return ""
        return str(c.rgb) if c.type == "rgb" else f"{c.type}:{c.theme if c.type == 'theme' else c.indexed}:{c.tint}"

    sig = []
    for ws in openpyxl.load_workbook(path).worksheets:
        h = hashlib.sha256()
        for row in ws.iter_rows():
            for c in row:
                if c.value is None and not c.has_style:
                    continue
                f, fill = c.font, c.fill
                link = (c.hyperlink.target or c.hyperlink.location or "") if c.hyperlink else ""
                h.update("\x1f".join([
                    c.coordinate, repr(c.value), str(f.b), str(f.i), str(f.strike), str(f.u), color(f.color),
                    str(fill.fill_type), color(fill.fgColor) if fill.fill_type else "", str(c.number_format), link,
                    c.comment.text if c.comment else ""]).encode("utf-8") + b"\x1e")
        h.update(repr(sorted(str(m) for m in ws.merged_cells.ranges)).encode("utf-8"))
        sig.append((ws.title, h.hexdigest()))
    return sig


def same_backup(a, b):
    """do two backup files hold the same thing? The same bytes; for two workbooks also the same book_signature (see
    there why bytes do not do for the sheet). A file that cannot be read counts as different (so it is kept)"""
    import filecmp
    try:
        if filecmp.cmp(a, b, shallow=False):
            return True
        return a.endswith(".xlsx") and b.endswith(".xlsx") and book_signature(a) == book_signature(b)
    except Exception:
        return False


def keep_if_changed(path):
    """David 2026-12-28: backups "every hour unless the 'current' backup is byte identical to the previous backup, in
    which case it is deleted". Compares a backup just written with the newest earlier one of its kind in the same
    folder (same_backup) and deletes the NEW file when they hold the same; the earlier one then stands for both
    times. Returns that earlier file's name, or '' when the new file was kept"""
    folder, name = os.path.split(path)
    kind = next((k for k in (SNAP_SHEET, SNAP_SEATABLE) if name.endswith(k)), None)
    earlier = sorted(f for f in os.listdir(folder) if kind and f.endswith(kind) and f < name)
    if earlier and same_backup(os.path.join(folder, earlier[-1]), path):
        os.remove(path)
        return earlier[-1]
    return ""


def backup(stamp, book=None):
    """the two backups under one stamp in snapshots/: the live sheet (book = a workbook just exported, else it is
    exported now) and SeaTable's aedes_main table, each kept only if it differs from the last one kept
    (keep_if_changed). Read-only on both; no CAVE call. Returns (lines to print, lines on what failed)"""
    folder = os.path.join(OUT, "snapshots")
    os.makedirs(folder, exist_ok=True)
    lines, failed = [], []
    sheet = os.path.join(folder, stamp + SNAP_SHEET)
    try:
        if book:
            shutil.copy2(book, sheet)
        else:
            export_live(sheet)
        same = keep_if_changed(sheet)
        lines.append(f"sheet backup: unchanged since {same[:19]}, not kept" if same else
                     f"sheet backup: {os.path.getsize(sheet) / 1e6:.1f} MB, {os.path.basename(sheet)}")
    except (Exception, SystemExit) as e:  # export_live stops with a message
        failed.append(f"sheet backup failed ({type(e).__name__}): no copy of the sheet was kept this time")
        if isinstance(e, SystemExit) and e.code:
            lines.append(f"sheet backup failed: {e.code}")
    path = os.path.join(folder, stamp + SNAP_SEATABLE)
    n, note = seatable_snapshot(path)
    if n:
        same = keep_if_changed(path)
        lines.append(f"SeaTable copy: unchanged since {same[:19]}, not kept" if same else note)
    else:
        failed.append(note)
    return lines + failed, failed


def seatable_cells(c, t):
    """({live root of a SeaTable aedes_main row: [the statuses of its rows]}, note): one read-only SeaTable query
    (supervoxel ids, statuses, the label columns for incomplete_label, and annotator / proofreader for
    annotator_missing) and one get_roots call; a row without a supervoxel keeps its stored root_id. On no access:
    (None, why), and the SeaTable checks (not_in_seatable, status_vs_seatable, incomplete_label, annotator_missing)
    are skipped. If only the label and people columns cannot be read, the answer's .rows is None and incomplete_label
    and annotator_missing alone are skipped"""
    q = "SELECT supervoxel_id, root_id, status{} FROM aedes_main"
    try:
        tab = seatable_table()
        try:
            recs = tab.query(q.format(", serial_id, annotator, proofreader, " + ", ".join(f"`{f}`" for f in LABEL_FIELDS)),
                             no_limit=True)
            labeled = True
        except Exception:  # a renamed label column: the status checks still run
            recs, labeled = tab.query(q.format(""), no_limit=True), False
    except Exception as e:  # no token, no network, a changed table: skip this check only
        return None, f"SeaTable could not be read ({type(e).__name__}), so the SeaTable check was skipped"
    # exact integers: one empty cell would make a pandas column float64 and round the 17-18 digit ids
    sv = [int(v) if re.fullmatch(r"\d+", v := str(r.get("supervoxel_id") or "").strip()) and int(v) > 0 else 0
          for r in recs]
    t = throttle(t)
    live = iter(np.asarray(c.chunkedgraph.get_roots(np.array([v for v in sv if v], dtype=np.int64))))
    roots, rows = collections.defaultdict(list), []
    for r, v in zip(recs, sv):
        root = str(int(next(live))) if v else str(r.get("root_id") or "").strip()
        if root not in ("", "0"):
            roots[root].append(str(r.get("status") or "").strip())
            if labeled:
                rows.append(dict({f: str(r.get(f) or "").strip() for f in LABEL_FIELDS}, root=root,
                                 serial=str(r.get("serial_id") or "").strip(),
                                 proofreader=[p.strip() for p in re.split(r"[;,/&]| and ", str(r.get("proofreader") or ""))
                                              if p.strip()],
                                 annotator=re.findall(r"[A-Za-zÀ-ÿ_]+", str(r.get("annotator") or ""))))
    out = Cells(roots)
    out.rows = rows if labeled else None
    return out, f"{len(recs)} SeaTable rows read"


OL_SUPERCLASS = ("ol_intrinsic", "ol_sensory", "visual_projection", "visual_centrifugal")
TWIG_TABLE = "twig_capture_decisions"


def twig_runs(c, t, cells):
    """({cell: {'decisions': its own decisions, 'last': 'YYYY-MM-DD', 'users': Counter of CAVE user ids}}, t) for the
    cells in `cells` (today's roots, as text) that were the SUBJECT of a twig capture run. The CAVE table holds one
    row per human decision on a proposed twig; tag2 carries src=<the run> and, for an executed merge, op=<the edit
    log's operation id>. A run's subject = the cell holding most of its decisions (its 1-2 strays on neighbors do
    not count). Who ran it = the users of those operations; a run with no accepted merge has none. Read-only: one
    table query, one get_roots call, and one get_operation_details call per 2,000 operations not in the cache"""
    t = throttle(t, 5.0)
    D = c.materialize.query_table(TWIG_TABLE, limit=500000)
    if not len(D):
        return {}, t
    t = throttle(t, 5.0)
    D["cell"] = [str(int(r)) for r in np.asarray(c.chunkedgraph.get_roots(D.pt_supervoxel_id.astype(np.int64).to_numpy()))]
    tag2 = D.tag2.astype(str)
    D["src"] = tag2.str.extract(r"src=([^;]+)")[0].fillna("")
    D["op"] = tag2.str.extract(r"(?:^|;)op=(\d+)")[0]
    subject = D.groupby("src").cell.agg(lambda v: v.value_counts().index[0])
    own = D[(D.cell == D.src.map(subject)) & D.cell.isin(set(cells))]
    p = cache_path("twig_ops.json")
    try:
        known = json.load(open(p))
    except (OSError, ValueError):
        known = {}
    need = sorted({int(x) for x in own.op.dropna()} - {int(k) for k in known})
    for i in range(0, len(need), 2000):
        t = throttle(t, 5.0)
        for k, v in c.chunkedgraph.get_operation_details(need[i:i + 2000]).items():
            known[str(k)] = str(v.get("user") or "")
    if need:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(known, open(p, "w"))
    out = {}
    for cell, g in own.groupby("cell"):
        users = collections.Counter(known[o] for o in g.op.dropna() if known.get(o))
        out[cell] = dict(decisions=len(g), last=str(pd.to_datetime(g.created, utc=True).max())[:10], users=users)
    return out, t


def incomplete_labels(st_rows, min_peers=LABEL_MIN, share=LABEL_SHARE):
    """SeaTable rows labeled less completely than the other rows of their type (David 2026-12-09: "flag SeaTable rows
    with incomplete labels if matching other types with more complete labels"; two target T5 cells had type 'T5' and
    nothing else, the other T5 rows 'ol_intrinsic / visual / T5'). A row's kind = its finest filled label field
    (type, else subsubclass, subclass, class) and that value; its peers = the other rows of that kind. A coarser
    field the row leaves blank counts as missing when at least `min_peers` peers, and more than `share` of all the
    peers, carry one same value there. Returns [{row, field, value, missing: [(field, peers' value, n, peers)]}]"""
    groups = collections.defaultdict(list)
    for r in st_rows:
        f = next((f for f in reversed(LABEL_FIELDS[1:]) if r.get(f)), None)
        if f:
            groups[(f, r[f])].append(r)
    out = {}
    for (f, v), g in groups.items():
        peers = len(g) - 1
        for coarse in LABEL_FIELDS[:LABEL_FIELDS.index(f)]:
            cnt = collections.Counter(r[coarse] for r in g if r.get(coarse))
            if not cnt:
                continue
            top, n = cnt.most_common(1)[0]
            if n < min_peers or n <= share * peers:
                continue
            for r in g:
                if not r.get(coarse):
                    out.setdefault(id(r), dict(row=r, field=f, value=v, missing=[]))["missing"].append((coarse, top, n, peers))
    return list(out.values())


def settings_path():
    return os.path.join(OUT, "settings.json")


OWNER_ON_DMS = ("copy", "group", "off")
REPORT = ("channel", "dms", "both")
DM_REPEAT = 3  # days before an issue already sent to a person by DM is sent to them again (the 'dm_repeat' switch)
DM_REPEAT_MAX = 30


def settings():
    """the owner's switches, set with the listener's commands and kept in state/settings.json (read afresh at
    every use, so a change holds at once, also for the check subprocesses). David 2026-12-04: "an owner-configurable
    flag for whether sending output to other users and/or the channel should be on or off" and "turn on and off
    certain checks at my command (but not other users)".
      channel     the daily report goes to FAAB_OL_BOT_CHANNEL; off = to the owner's DM instead
      users       the bot writes to people other than the owner: answers their commands, @mentions them in reports
      report      'channel' (the daily report as above), 'dms' (David 2026-12-06: the full report to the owner, each
                  OL team member their own issues by DM, copies to the owner; previews only while 'users' is off) or
                  'both' (David 2026-12-09: "channel report plus DMs": the report as 'channel', nobody @mentioned in
                  it, and the DMs as 'dms')
      owner_on_dms  how the owner is included on the bot's DMs to other people (David 2026-12-08: "I want the owner to
                  be included on those DMs initially, so let's make an option"): 'copy' (the start: the person gets a
                  1:1 DM, the owner a copy), 'group' (the daily DM goes to a group DM of the person, the owner and the
                  bot, with the person @mentioned) or 'off' (1:1 DMs, no copies)
      dm_repeat   days before an issue a person already got by DM is sent to them again (David 2026-12-12: "once an
                  error has been DM'd to a user, give them 2-3 days to fix it before repeating the issue in a DM");
                  the start is DM_REPEAT, 1 = every day (as before). New issues always go out at the next check, and
                  the owner's / channel report still lists everything every day
      checks_off  {check: {'since', 'by'}}: checks left out of every report
      since       {'channel' / 'users' / 'report' / 'owner_on_dms' / 'dm_repeat': when last switched}
    Both output switches are off until the owner turns them on."""
    p = settings_path()
    d = json.load(open(p)) if os.path.exists(p) else {}
    off = {RENAMED.get(k, k): v for k, v in (d.get("checks_off") or {}).items()}  # a renamed check stays off
    rep = d.get("dm_repeat")
    return {"channel": bool(d.get("channel")), "users": bool(d.get("users")),
            "report": d.get("report") if d.get("report") in REPORT else "channel",
            "owner_on_dms": d.get("owner_on_dms") if d.get("owner_on_dms") in OWNER_ON_DMS else "copy",
            "dm_repeat": rep if isinstance(rep, int) and not isinstance(rep, bool) and 1 <= rep <= DM_REPEAT_MAX
            else DM_REPEAT,
            "checks_off": {k: v for k, v in off.items() if k in TITLES}, "since": d.get("since") or {},
            "pauses": [p for p in (d.get("pauses") or []) if isinstance(p, dict) and p.get("from") and p.get("to")]}


PAUSE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pauses.tsv")
PAUSE_USAGE = ("Say `pause until 2026-12-27` (from now through that day), `pause 2026-12-25 to 2026-12-27`, or "
               "`pause off`. Dates are UTC; a time can follow a date (`2026-12-27 12:00`); a date alone covers the "
               "whole day.")


def pause_time(text, end=False):
    """'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM' (UTC) -> datetime, None when unreadable. A date alone is the start of that
    day, or as an end the start of the next one (the whole day is covered)"""
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T](\d{1,2}):(\d{2}))?", (text or "").strip())
    if not m:
        return None
    try:
        t = datetime.datetime(int(m[1]), int(m[2]), int(m[3]), int(m[4] or 0), int(m[5] or 0), tzinfo=datetime.timezone.utc)
    except ValueError:
        return None
    return t + datetime.timedelta(days=1) if end and m[4] is None else t


def pauses():
    """quiet periods, [(from, to, reason, source)] in UTC (David 2026-12-25: "Can we make the bot pause during certain
    periods? ... so people enjoy the holiday break"). During one the daily check still runs (sheet snapshot, the
    in-progress history) but posts nothing: no report, no DMs, and nothing is marked as reported, so everything open
    is reported at the first check after it. Checks on request and the other commands answer as usual.
    Sources: scripts/bot/pauses.tsv in the repository (lines 'from<TAB>to<TAB>reason'; arrives with --pull and holds
    for the next check without a restart, because each check is a fresh process) and the owner's `pause` command
    (state/settings.json). Unreadable lines are ignored."""
    out = []
    if os.path.exists(PAUSE_FILE):
        for ln in open(PAUSE_FILE, encoding="utf-8"):
            p = [x.strip() for x in ln.rstrip("\n").split("\t")]
            if ln.startswith("#") or len(p) < 2:
                continue
            a_, b_ = pause_time(p[0]), pause_time(p[1], end=True)
            if a_ and b_ and b_ > a_:
                out.append((a_, b_, p[2] if len(p) > 2 else "", "pauses.tsv"))
    for p in settings().get("pauses", []):
        a_, b_ = pause_time(p.get("from", "")), pause_time(p.get("to", ""))
        if a_ and b_ and b_ > a_:
            out.append((a_, b_, p.get("reason", ""), "the owner's `pause`"))
    return sorted(out)


def paused(now):
    """the quiet period that holds now (the one ending last), or None"""
    hits = [p for p in pauses() if p[0] <= now < p[1]]
    return max(hits, key=lambda p: p[1]) if hits else None


def pauses_text(now):
    ps = [p for p in pauses() if p[1] > now]
    if not ps:
        return "none"
    return "; ".join(f"{a_:%Y-%m-%d %H:%M} to {b_:%Y-%m-%d %H:%M} UTC" + (f" ({why})" if why else "") + f" [{src}]"
                     + (" *now*" if a_ <= now else "") for a_, b_, why, src in ps)


def switch_pause(user, arg, now):
    """'pause ...' from the listener: (answer text, changed); only owner() may. 'until DATE', 'DATE to DATE', 'off'
    (clears the owner's periods; a line in pauses.tsv is changed in the repository)"""
    if not owner() or user != owner():
        return "Only the bot's owner can pause the bot.", False
    st = settings()
    arg = (arg or "").strip()
    fmt = "%Y-%m-%d %H:%M"
    if arg in ("off", "none", "resume", "end", "stop"):
        had = bool(st["pauses"])
        st["pauses"] = []
        save_settings(st)
        left = pauses_text(now)
        return ("The owner's quiet periods are cleared." if had else "There was no quiet period of yours to clear.") + (
            "" if left == "none" else f" Still listed in `pauses.tsv` (changed in the repository): {left}.") + "\n" + settings_text(), had
    m = re.fullmatch(r"(?:until|through|thru|to)\s+(.+)", arg)
    m2 = re.fullmatch(r"(?:from\s+)?(.+?)\s+(?:to|until|through|thru|-)\s+(.+)", arg)
    if m:
        a_, b_ = now, pause_time(m[1], end=True)
    elif m2:
        a_, b_ = pause_time(m2[1]), pause_time(m2[2], end=True)
    else:
        return PAUSE_USAGE + f"\nQuiet periods now: {pauses_text(now)}.", False
    if not a_ or not b_ or b_ <= a_ or b_ <= now:
        return "I could not read those dates, or the period is over already. " + PAUSE_USAGE, False
    st["pauses"] = [p for p in st["pauses"] if (pause_time(p.get("to", "")) or now) > now] + [
        {"from": f"{a_:{fmt}}", "to": f"{b_:{fmt}}", "by": user, "since": f"{now:{fmt}} UTC"}]
    save_settings(st)
    return (f"Quiet from {a_:{fmt}} to {b_:{fmt}} UTC: the daily check runs but posts nothing, to nobody. Everything "
            f"open is reported at the first check after that.\n" + settings_text()), True


def save_settings(d):
    os.makedirs(os.path.dirname(settings_path()), exist_ok=True)
    tmp = settings_path() + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, settings_path())


def checks_off():
    return settings()["checks_off"]


def find_check(arg):
    """a check from what someone typed: its number in the 'checks' list, its name (types_not_in_seatable, also with
    hyphens: types-not-in-seatable; or an old name), or a word that only one name or title contains ('types');
    (check or None, why not)"""
    t = (arg or "").strip().lower().strip("`'\"")
    keys = list(TITLES)
    if not t:
        return None, "Which check? Send `checks` for the list."
    if t.isdigit():
        return (keys[int(t) - 1], "") if 1 <= int(t) <= len(keys) else (None, f"There is no check {t}; send `checks`.")
    u = RENAMED.get(t.replace("-", "_"), t.replace("-", "_"))
    if u in TITLES:
        return u, ""
    hits = [k for k in keys if u in k or t in TITLES[k].lower()]
    if len(hits) == 1:
        return hits[0], ""
    return None, (f"`{t}` fits several checks ({', '.join(hits)}); use the name or number from `checks`." if hits
                  else f"No check is called `{t}`; send `checks` for the list.")


IN_PROGRESS = "in_progress.json"  # in OUT: {"<tab>|<root_id_orig>": "YYYY-MM-DD" first day the bot saw it in progress}


def row_key(x):
    return f"{x['tab']}|{x['v'].get('root_id_orig', '') or x['v'].get('xyz', '')}"


def in_progress(status):
    return "in progress" in status.lower()


def day_of(text):
    """a date from a sheet cell ('2026-11-27 00:00:00', '26-11-27', '2026-11-27'), else None"""
    m = re.match(r"\s*(\d{2}|\d{4})-(\d{1,2})-(\d{1,2})", text or "")
    if not m:
        return None
    y = int(m.group(1)) + (2000 if len(m.group(1)) == 2 else 0)
    try:
        return datetime.date(y, int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def update_in_progress(history, rows, today):
    """the 'in progress' history after today's sheet: rows in progress keep their first day (today if new); rows no
    longer in progress drop out (a row that goes back to 'in progress' starts again)"""
    now = {row_key(x) for x in rows if in_progress(x["v"].get("status", ""))}
    return {k: history.get(k, today.isoformat()) for k in sorted(now)}


def check(rows, notes=None, off=(), history=None, today=None):
    """the issues: list of dicts (check, key, cell, tab, text, who); a check that could not run appends a line to
    `notes`; checks in `off` that cost a query (not_in_seatable, status_vs_seatable, incomplete_label,
    annotator_missing, stale_in_progress) are not run (the caller drops the rest). history = the 'in progress' history (update_in_progress)
    for stale_in_progress; today = the check's date"""
    today = today or datetime.datetime.now(datetime.timezone.utc).date()
    out = []
    for x in rows:
        v = x["v"]
        for k in ("root_id_orig", "root_id_curr"):
            if numlike(v.get(k, "")) and not ID.fullmatch(v[k]):
                ref = v.get("root_id_orig") if k == "root_id_curr" and ID.fullmatch(v.get("root_id_orig", "")) else ""
                out.append(dict(check="bad_id", key=f"bad_id|{x['tab']}|{k}|{v[k]}", cell=ref, tab=x["tab"],
                                who=v.get("proofreader", ""),
                                text=f"{k} is '{v[k]}'" + (f" ({len(v[k])} digits)" if v[k].isdigit() else "")
                                + (f" on the row of {ref}" if ref else "")))
        for k in x.get("num", []):
            out.append(dict(check="rounded_id", key=f"rounded_id|{x['tab']}|{k}|{v[k]}", cell=v[k], tab=x["tab"],
                            who=v.get("proofreader", ""),
                            text=f"{k} reads {v[k]}, but it is stored as a number, so its last digits may have "
                                 "changed. Format the column as plain text and paste the id again"))
        x["ok_xyz"] = len(XYZ.findall(v.get("xyz", ""))) == 3
        ref = next((v[k] for k in ("root_id_curr", "root_id_orig") if ID.fullmatch(v.get(k, ""))), "")
        if not x["ok_xyz"] and ref:
            out.append(dict(check="bad_xyz", key=f"bad_xyz|{x['tab']}|{ref}|{v.get('xyz', '')}", cell=ref,
                            tab=x["tab"], who=v.get("proofreader", ""),
                            text=f"{ref}: xyz is '{v.get('xyz', '')}'"))
        # annotation vs the label in the row's own SeaTable column (written by the sheet update): the update never
        # overwrites an annotation, so differences are asked about here (David 2026-11-20)
        ann, lab = v.get("annotation", "").strip(), AN.label_of_mark(v.get("SeaTable", ""))
        k = AN.kind(ann, lab) if ref and ann and lab else ""
        if k in (AN.CONFLICT, "finer"):
            chk = "annotation" if k == AN.CONFLICT else "types_not_in_seatable"
            out.append(dict(check=chk, key=f"{chk}|{x['tab']}|{ref}|{ann}|{lab}", cell=ref, tab=x["tab"],
                            who=v.get("proofreader", ""),
                            text=f"{ref}: annotation '{ann}', SeaTable '{lab}'"))

    # people as initials (David 2026-12-05): a proofreader / checker name the roster (faab.partners.people, the Users
    # tab) does not know - the sheet update converts every name it knows, so these are new people or typos
    roster = PEOPLE.load() if "unknown_people" not in off else None
    if roster is None and "unknown_people" not in off and notes is not None:
        notes.append(f"no roster ({PEOPLE.path()}), so the Users-tab name check was skipped")
    if roster is not None:
        resolve, where = PEOPLE.resolver(roster), collections.defaultdict(lambda: [0, set()])
        for x in rows:
            for col in ("proofreader", "checker"):
                for name in PEOPLE.to_initials(x["v"].get(col, ""), resolve)[1]:
                    where[name][0] += 1
                    where[name][1].add(x["tab"])
        for name, (n, tabs) in sorted(where.items()):
            out.append(dict(check="unknown_people", key=f"unknown_people|{name}", cell="", tab=", ".join(sorted(tabs)),
                            who="", text=f"'{name}' on {n} row{'s' if n != 1 else ''} ({', '.join(sorted(tabs))}): "
                                         "not on the Users tab; write the person's initials, or ask the bot's owner "
                                         "to add a new person"))

    # live roots: is root_id_curr current (1 call per 5,000 ids), and the root at every xyz (cached points + 1 call);
    # every CAVE call >= 2 s after the one before (2026-12-04: the 5,000-id batches went back to back)
    c = cave_client()
    ids = sorted({x["v"].get("root_id_curr") for x in rows if ID.fullmatch(x["v"].get("root_id_curr", ""))})
    t = 0.0
    latest = {}
    for i in range(0, len(ids), 5000):
        part = ids[i:i + 5000]
        t = throttle(t)
        latest.update(zip(part, np.asarray(c.chunkedgraph.is_latest_roots([int(r) for r in part])).astype(bool)))
    pts = [x for x in rows if x["ok_xyz"]]
    t = throttle(t)
    for x, r in zip(pts, roots_at_xyz([x["v"]["xyz"] for x in pts], client_=c)):
        x["at"] = str(r)
    by_cell = collections.defaultdict(list)
    for x in rows:
        v, cu, at = x["v"], x["v"].get("root_id_curr", ""), x.get("at", "")
        x["cell"] = cu if latest.get(cu) else (at if at not in ("", "0") else "")
        if x["cell"]:
            by_cell[x["cell"]].append(x)
        if latest.get(cu) and at and at != cu:
            where = f"on {at}" if at != "0" else "on no cell (empty space)"
            out.append(dict(check="xyz_off_cell", key=f"xyz_off_cell|{x['tab']}|{cu}|{at}", cell=cu, tab=x["tab"],
                            who=v.get("proofreader", ""),
                            text=f"{cu}: xyz {v.get('xyz')} is {where}"
                            + (f" (root_id_orig {v['root_id_orig']})" if v.get("root_id_orig") not in ("", cu) else "")))
    def on_sheet(x, cell):
        """' (row ID)' when the row's own root id is not the cell's current one: the report names the cell by its
        current root, which is on no row once the cell was edited after the last sheet update, so the reader could
        not find the rows (David 2026-12-31: "For this bot flag, I don't see the root_id")"""
        rid = next((x["v"][k] for k in ("root_id_curr", "root_id_orig") if ID.fullmatch(x["v"].get(k, ""))), "")
        return f" (row {rid})" if rid and rid != cell else ""

    def older(g, cell):
        """a closing note for a line whose rows carry other root ids than the cell's current one"""
        return (" (the rows still carry the root_ids in brackets: search the sheet for those; they are one cell now, "
                "with the root_id at the start of this line)" if any(on_sheet(x, cell) for x in g) else "")

    for cell, g in by_cell.items():
        if len(g) < 2:
            continue
        st = {x["v"].get("status", "").strip().lower() for x in g} - IGNORED_STATUS
        names = "; ".join(sorted({x["v"]["proofreader"].strip() for x in g if x["v"].get("proofreader", "").strip()}))
        tabs = ", ".join(sorted({x["tab"] for x in g}))
        # known words (the ranking's and SeaTable's): the update settles them (SeaTable's status, else the best)
        unknown = sorted(t for t in st if rank(t) >= len(RANK) and t not in SEATABLE_STATUSES)
        if len(st) > 1 and unknown:
            sel = [x for x in g if x["v"].get("status", "").strip().lower() not in IGNORED_STATUS]
            parts = sorted({f"{x['tab']} {x['v'].get('status', '').strip()}"
                            + (f" ({x['v']['proofreader'].strip()})" if x["v"].get("proofreader", "").strip() else "")
                            + on_sheet(x, cell) for x in sel})
            out.append(dict(check="status", key=f"status|{cell}|{'/'.join(sorted(st))}", cell=cell, tab=tabs,
                            who=names, text=f"{cell}: " + " · ".join(parts)
                            + f" (not a known status: {', '.join(repr(t) for t in unknown)})" + older(sel, cell)))
        # two rows each naming someone the other row does not ({A} vs {B}, {A, B} vs {A, C}); a row that lists
        # everyone on another row ({A} vs {A, B}) means that person saw who else is on the cell, so it is not flagged
        sets = list({people(x["v"].get("proofreader", "")) for x in g if x["v"].get("proofreader", "").strip()})
        union = frozenset().union(*sets) if sets else frozenset()
        if any(not (a <= b or b <= a) for i, a in enumerate(sets) for b in sets[i + 1:]):
            sel = [x for x in g if x["v"].get("proofreader", "").strip()]
            parts = sorted({f"{x['tab']} {x['v']['proofreader'].strip()}" + on_sheet(x, cell) for x in sel})
            out.append(dict(check="proofreader_collision",
                            key=f"proofreader_collision|{cell}|{'/'.join(sorted(union))}", cell=cell,
                            tab=tabs, who=names, text=f"{cell}: " + " · ".join(parts) + older(sel, cell)))

        # one photoreceptor, one group (David 2026-11-25: "different PR groups can't share the same exact PRs")
        grps = sorted({x["group"] for x in g if x.get("group") is not None})
        if len(grps) > 1:
            sel = [x for x in g if x.get("group")]
            cls = sorted({f"{x['v'].get('class', '').strip()} in group {x['group']}" + on_sheet(x, cell) for x in sel})
            out.append(dict(check="pr_groups", key=f"pr_groups|{cell}|{'/'.join(map(str, grps))}", cell=cell, tab="PRs",
                            who=names, text=f"{cell}: groups {', '.join(map(str, grps))} ({'; '.join(cls)})"
                                            + older(sel, cell)))

    # 'in progress' for STALE_DAYS or more with no edit to the cell for as long (David 2026-12-18: "add that bot check";
    # 57 of 86 cells in progress on 12-14 had never been edited). Claimed since = the row's pr_date when it has one (a
    # proofreader still on it can re-date it), else the first day the bot saw the row in progress (history); last
    # edit = the creation time of the cell's root (every merge or split makes a new root): one CAVE call for all cells
    if "stale_in_progress" not in off:
        hist = history or {}
        claims = collections.defaultdict(list)  # cell -> [(claimed since, row)]
        for cell, g in by_cell.items():
            for x in g:
                if in_progress(x["v"].get("status", "")):
                    since = day_of(x["v"].get("pr_date", ""))
                    if since is None and row_key(x) in hist:
                        since = datetime.date.fromisoformat(hist[row_key(x)])
                    if since is not None and (today - since).days >= STALE_DAYS:
                        claims[cell].append((since, x))
        made = []
        if claims:
            cells = sorted(claims)
            t = throttle(t)
            try:
                made = c.chunkedgraph.get_root_timestamps([int(r) for r in cells])
            except Exception as e:  # CAVE trouble: skip this check today, say so, and run the rest
                if notes is not None:
                    notes.append(f"stale_in_progress skipped: the edit times could not be read ({type(e).__name__})")
            for cell, ts in zip(cells, made):
                edited = pd.Timestamp(ts)
                edited = (edited.tz_localize("UTC") if edited.tzinfo is None else edited.tz_convert("UTC")).date()
                if (today - edited).days < STALE_DAYS:
                    continue
                since = min(s for s, _ in claims[cell])
                g = [x for _, x in claims[cell]]
                names = "; ".join(sorted({x["v"]["proofreader"].strip() for x in g
                                          if x["v"].get("proofreader", "").strip()}))
                xyz = next((x["v"]["xyz"] for x in g if x["ok_xyz"]), "")
                out.append(dict(check="stale_in_progress", key=f"stale_in_progress|{cell}", cell=cell,
                                tab=", ".join(sorted({x["tab"] for x in g})), who=names,
                                text=f"{cell} (xyz {xyz}): in progress since {since:%Y-%m-%d} or earlier "
                                     f"({(today - since).days} days), last edited {edited:%Y-%m-%d} "
                                     f"({(today - edited).days} days ago)"))

    # done on the sheet, but no SeaTable row on the cell (David 2026-11-24); every cell, also one on a single row
    if all(k in off for k in ("not_in_seatable", "status_vs_seatable", "incomplete_label", "annotator_missing",
                              "twig_status")):
        return out  # every SeaTable check turned off: no SeaTable query, no CAVE call
    st_cells, note = seatable_cells(c, t)
    if st_cells is None:
        if notes is not None:
            notes.append(note)
        return out
    for cell, g in (by_cell.items() if "not_in_seatable" not in off else ()):
        dn = [x for x in g if done(x["v"].get("status", ""))]
        if not dn or cell in st_cells:
            continue
        parts = sorted({f"{x['tab']} {x['v'].get('status', '').strip()}" for x in dn})
        old = sorted({x["v"].get("root_id_curr", "") for x in g} - {"", cell})
        marks = sorted({x["v"].get("SeaTable", "").strip() for x in g
                        if re.match(r"\s*(?:added|present)", x["v"].get("SeaTable", ""), re.I)})
        xyz = next((x["v"]["xyz"] for x in dn if x["ok_xyz"]), "")
        out.append(dict(check="not_in_seatable", key=f"not_in_seatable|{cell}", cell=cell,
                        tab=", ".join(sorted({x["tab"] for x in g})),
                        who="; ".join(sorted({x["v"]["proofreader"].strip() for x in dn
                                              if x["v"].get("proofreader", "").strip()})),
                        text=f"{cell} (xyz {xyz}): " + " · ".join(parts)
                        + (f"; the sheet still lists {', '.join(old)}" if old else "")
                        + (f"; its SeaTable column says '{marks[0][:60]}', but no SeaTable row is on this cell now"
                           if marks else "")))

    # status on the sheet vs SeaTable's (David 2026-12-05): a difference is a SeaTable that lags the sheet or a sheet
    # that lags SeaTable; since 2026-12-18 the update holds it (--hold-status default), so the proofreader fixes it
    for cell, g in (by_cell.items() if "status_vs_seatable" not in off else ()):
        if cell not in st_cells:
            continue
        st_words = words(st_cells[cell])
        st_text = "; ".join(dict.fromkeys(x for x in st_cells[cell] if x)) or "no status"
        # 'checked' on the sheet where SeaTable says adequate or proofread is no difference (status_agrees; David
        # 2026-12-13: the sheet's checker columns keep the check, the update writes SeaTable's word)
        diff = [x for x in g if x["v"].get("status", "").strip().lower() not in IGNORED_STATUS
                and not status_agrees(words([x["v"]["status"]]), st_words)]
        if not diff:
            continue
        parts = sorted({f"{x['tab']} {x['v']['status'].strip()}"
                        + (f" ({x['v']['proofreader'].strip()})" if x["v"].get("proofreader", "").strip() else "")
                        for x in diff})
        sheet_key = "/".join(sorted({"; ".join(sorted(words([x["v"]["status"]]))) for x in diff}))
        out.append(dict(check="status_vs_seatable", key=f"status_vs_seatable|{cell}|{sheet_key}|{st_text.lower()}",
                        cell=cell, tab=", ".join(sorted({x["tab"] for x in g})),
                        who="; ".join(sorted({x["v"]["proofreader"].strip() for x in diff
                                              if x["v"].get("proofreader", "").strip()})),
                        text=f"{cell}: sheet " + " · ".join(parts) + f"; SeaTable '{st_text}'"))

    # SeaTable label less complete than the other rows of its type (David 2026-12-09), for cells on the sheet only:
    # the rest of aedes_main (central brain) is not this sheet's business
    st_rows = getattr(st_cells, "rows", None)
    if "incomplete_label" in off and "annotator_missing" in off and "twig_status" in off:
        return out
    if st_rows is None:
        if isinstance(st_cells, Cells) and notes is not None:
            notes.append("SeaTable's label and people columns could not be read, so the incomplete-label, "
                         "missing-annotator and twig capture status checks were skipped")
        return out
    # twig capture was run on the cell, SeaTable does not say twigs_reviewed (David 2026-12-29). Optic-lobe rows, on
    # the sheet or not; only cells whose backbone is done; asked of whoever ran it, and only OL team members
    if "twig_status" not in off:
        people_roster = PEOPLE.load()
        cand = [r for r in st_rows if r.get("superclass") in OL_SUPERCLASS
                and (w := words(st_cells.get(r["root"], []))) and w <= DONE and "twigs_reviewed" not in w]
        if people_roster is None:
            if notes is not None:
                notes.append(f"no roster ({PEOPLE.path()}), so the twig capture status check was skipped")
        elif cand:
            by_cave = {str(u): k for k, e in people_roster.items() for u in (e.get("cave") or [])}
            try:
                runs, t = twig_runs(c, t, {r["root"] for r in cand})
            except Exception as e:  # CAVE trouble: skip this check today, say so, and run the rest
                runs = {}
                if notes is not None:
                    notes.append(f"twig capture status check skipped: the record could not be read ({type(e).__name__})")
            seen = set()
            for r in cand:
                run = runs.get(r["root"])
                if not run or not run["users"] or r["root"] in seen:
                    continue
                who = by_cave.get(run["users"].most_common(1)[0][0])
                if not who or not PEOPLE.on_team(people_roster[who]):
                    continue  # run by someone outside the OL team (or not on the roster): nobody to ask here
                seen.add(r["root"])
                g = by_cell.get(r["root"])
                st_text = "; ".join(dict.fromkeys(x for x in st_cells[r["root"]] if x))
                out.append(dict(check="twig_status", key=f"twig_status|{r['root']}", cell=r["root"],
                                tab=", ".join(sorted({x["tab"] for x in g})) if g else "SeaTable", who=who,
                                text=f"{r['root']}: SeaTable row {r['serial']} is '{st_text}', and twig capture was run "
                                     f"on the cell ({run['decisions']} decision{'s' if run['decisions'] != 1 else ''}, "
                                     f"last on {run['last']})"))
    # a SeaTable row with a proofreader and no annotator (David 2026-12-29: whoever adds a row puts their initials
    # as annotator, and as proofreader too if they also proofread it), for cells on the sheet only. One annotator is
    # enough (David 2026-12-30): only a row with an EMPTY annotator column is reported, never a row whose
    # proofreaders are not all among its annotators
    for r in (st_rows if "annotator_missing" not in off else ()):
        g = by_cell.get(r["root"])
        if not g or r["annotator"] or not r.get("proofreader"):
            continue
        out.append(dict(check="annotator_missing", key=f"annotator_missing|{r['serial']}", cell=r["root"],
                        tab=", ".join(sorted({x["tab"] for x in g})), who="; ".join(r["proofreader"]),
                        text=f"{r['root']}: SeaTable row {r['serial']} has proofreader "
                             f"'{', '.join(r['proofreader'])}', and its annotator column is empty"))
    for m in (incomplete_labels(st_rows) if "incomplete_label" not in off else ()):
        r, g = m["row"], by_cell.get(m["row"]["root"])
        if not g:
            continue
        names = sorted({x["v"]["proofreader"].strip() for x in g if x["v"].get("proofreader", "").strip()})
        have = frozenset().union(*(people(n) for n in names)) if names else frozenset()
        names += [a for a in r["annotator"] if initials(a) not in have]  # whoever labeled the row in SeaTable
        gaps = " and no ".join(f"{f} ({n} of the {peers} other '{m['value']}' rows say '{top}')"
                               for f, top, n, peers in m["missing"])
        out.append(dict(check="incomplete_label",
                        key=f"incomplete_label|{r['serial']}|{m['value']}|{'/'.join(f for f, *_ in m['missing'])}",
                        cell=r["root"], tab=", ".join(sorted({x["tab"] for x in g})), who="; ".join(names),
                        text=f"{r['root']}: SeaTable row {r['serial']} has {m['field']} '{m['value']}' but no {gaps}"))
    return out


def words(statuses):
    """status texts -> the set of their words, lowercase ('Adequate; needs_extending' -> {'adequate', 'needs_extending'});
    review spellings and combined statuses with a review part read as {'to_review'}, on both sides, as the sheet
    update writes them (faab.partners.reconcile.status_words; 2026-12-23: SeaTable's 'to review' and 'adequate;
    to_review' were reported against the sheet's 'to_review')"""
    from faab.partners.reconcile import status_words
    return status_words("; ".join(str(x or "") for x in statuses))


def people_lookup(pm):
    """people.json -> {initials, full name, or alias: {'slack': member id or '', 'team': on the OL team, 'key':
    initials, 'label': 'Full Name (XX)'}}. A value is either a member id ("ND": "U0...", the first format: a team
    member) or {"name", "aliases": [other spellings on the sheet], "slack", "teamOL"} (keyed by SeaTable initials).
    teamOL (David 2026-12-05): only OL team members are tagged in reports and answered; people who are only pulled into
    the sheet from SeaTable are named, never messaged ("we don't want to be sending those users messages asking for
    changes"). A missing teamOL counts as false, so nobody is tagged until marked; teamOL "partly" (David 2026-12-06:
    Paul Tang is "kind of in between") counts as team here.
    "include": [initials] (David 2026-12-31: "For bot updates to [his lab's students] please include [their
    supervisor] in the Slack messages") -> 'include': the member ids of those roster people, who then are in the
    conversation of this person's daily DM (send_dms). Only OL team members with a member id count, never the person
    themselves; the owner is left to 'owner_on_dms'"""
    out, by_key = {}, {}
    for key, v in (pm or {}).items():
        if isinstance(v, str):
            e, names = {"slack": v.strip(), "team": True, "key": key, "label": key, "include": []}, [key]
        else:
            v = v or {}
            name = str(v.get("name") or "").strip()
            e = {"slack": str(v.get("slack") or "").strip(), "team": PEOPLE.on_team(v), "key": key,
                 "label": f"{name} ({key})" if name and name != "?" else key,
                 "include": [str(x).strip() for x in (v.get("include") or [])]}
            names = [key, name] + list(v.get("aliases") or [])
        by_key[key] = e
        for k in names:
            if k and k != "?":
                out[k] = e
    own = owner()
    for e in by_key.values():  # initials -> member ids, in the order written, each once
        ids = [by_key[k]["slack"] for k in e["include"] if k in by_key and by_key[k]["team"] and by_key[k]["slack"]]
        e["include"] = [u for u in dict.fromkeys(ids) if u not in (e["slack"], own)]
    return out


def include_ids(member):
    """the member ids FAAB_OL_BOT_PEOPLE says to include on this member's daily DM ("include" in people.json), in the
    roster's order; [] without a roster or for anyone not in it"""
    p = os.environ.get("FAAB_OL_BOT_PEOPLE", "").strip()
    try:
        for e in (people_lookup(json.load(open(p))).values() if p else ()):
            if e["slack"] == member:
                return list(e["include"])
    except (OSError, ValueError):
        pass
    return []


def team_ids():
    """the member ids of the OL team in FAAB_OL_BOT_PEOPLE (empty without a roster)"""
    p = os.environ.get("FAAB_OL_BOT_PEOPLE", "").strip()
    try:
        return {e["slack"] for e in people_lookup(json.load(open(p))).values() if e["team"] and e["slack"]} if p else set()
    except (OSError, ValueError):
        return set()


def mention(text, who, people_map, tag=True):
    """for the names in `who` ('; '- or ','-separated) that the roster knows (exact spelling, else initials): tag the
    OL team members who have a member id; name the people outside the OL team, untagged, so a team member can ask them
    to clarify; unknown names are left as written. tag=False ('report both': the same people get the issue by DM)
    tags nobody and keeps the note on people outside the team"""
    if not people_map:
        return text
    ids, outside = [], []
    for name in (n.strip() for n in re.split(r"[;,/&]| and ", who)):
        e = (people_map.get(name) or people_map.get(initials(name))) if name else None
        if not e:
            continue
        if e["team"]:
            if tag and e["slack"] and e["slack"] not in ids:
                ids.append(e["slack"])
        elif e["label"] not in outside:
            outside.append(e["label"])
    return (text + ("  " + " ".join(f"<@{u}>" for u in ids) if ids else "")
            + (f"  (outside the OL team: {', '.join(outside)}; ask them only to clarify)" if outside else ""))


def compose(issues, new_keys, source, when, all_=True, max_lines=40, people_map=None, notes=(), off=(), resolved=0,
            tag=True):
    """(summary, [detail messages]) in Slack mrkdwn. Every open issue is listed, every time, until it is resolved
    (David 2026-12-05: "it should report any existing issues until they are resolved"); the new ones (not in the last
    report) come first in each check and are marked *new*; `resolved` = issues of the last report that are gone.
    `notes` = checks that could not run, `off` = checks turned off (named in the summary, so readers know they are not
    being checked). `tag` as in mention(). (`all_` is kept for old callers; it no longer changes anything.)"""
    n = collections.Counter(i["check"] for i in issues)
    nn = collections.Counter(i["check"] for i in issues if i["key"] in new_keys)
    head = (f"*faab-ol-bot sheet check* ({source}, {when:%Y-%m-%d %H:%M} UTC): "
            f"{len(issues)} open issue{'s' if len(issues) != 1 else ''}"
            + (f", {sum(nn.values())} of them new" if sum(nn.values()) else "")
            + (f"; {resolved} resolved since the last report" if resolved else ""))
    lines = [head] + [f"• *{HEADINGS[k]}*: {n[k]}" + (f" ({nn[k]} new)" if nn[k] else "") for k in TITLES if n[k]]
    if not issues:
        lines.append("No open issues. :white_check_mark:")
    lines += [f"• turned off for now: *{HEADINGS[k]}*" for k in TITLES if k in off]
    lines += [f"• {n}" for n in notes]
    details, chunk = [], []
    for k in TITLES:
        sel = [i for i in issues if i["check"] == k]
        if not sel:
            continue
        block = [section_head(k, n[k], nn[k])]
        for i in sorted(sel, key=lambda i: (i["key"] not in new_keys, i["tab"], i["text"]))[:max_lines]:
            block.append(mention(issue_line(i, new_keys), i["who"], people_map, tag))
        if len(sel) > max_lines:
            block.append(f"• … and {len(sel) - max_lines} more")
        text = "\n".join(block)
        if chunk and len("\n\n".join(chunk + [text])) > 3500:
            details.append("\n\n".join(chunk))
            chunk = []
        chunk.append(text)
    if chunk:
        details.append("\n\n".join(chunk))
    if details:
        lines.append("Details in the thread.")
    return "\n".join(lines), details


def help_url(k):
    """the wiki section on check k (an example and the fix): WIKI_ERRORS (or FAAB_OL_BOT_WIKI) + the anchor GitHub
    gives the section's heading, which is the HEADINGS text: lowercase, punctuation dropped except '-' and '_',
    spaces -> '-'. '' when FAAB_OL_BOT_WIKI is 'off' or empty"""
    base = os.environ.get("FAAB_OL_BOT_WIKI", WIKI_ERRORS).strip()
    if not base or base.lower() == "off":
        return ""
    return f"{base}#" + re.sub(r"[^\w\- ]", "", HEADINGS[k].lower()).replace(" ", "-")


def section_head(k, n, n_new=0):
    """a check's section heading in a message: a bar, its name in bold, the counts, its explanation in italics on
    the next line, and a link to its wiki section (an example and the fix) on the line after"""
    # sentence case, except where the sentence starts with a column name that is written in lowercase (David
    # 2026-12-31: "please make the xyz all lowercase in these messages"; it read "Xyz is not on the row's cell")
    expl = TITLES[k] if TITLES[k].split()[0] in KEEP_CASE else TITLES[k][:1].upper() + TITLES[k][1:]
    url = help_url(k)
    return (f"*▌{HEADINGS[k]}*  ·  {n} open" + (f", {n_new} new" if n_new else "") + f"\n_{expl}_"
            + (f"\n<{url}|How to fix it, with an example>" if url else ""))


def issue_line(i, new_keys):
    """one issue as a report line: '• *new* TAB: text (who)' (no tab for the cell-wide checks, no who where the text
    names the people)"""
    k = i["check"]
    tab = "" if k in ("status", "proofreader_collision", "not_in_seatable", "unknown_people", "status_vs_seatable") \
        else f"{i['tab']}: "
    who = f" ({i['who']})" if i["who"] and k not in ("status", "proofreader_collision", "status_vs_seatable") else ""
    return f"• {'*new* ' if i['key'] in new_keys else ''}{tab}{i['text']}{who}"


def dm_groups(issues, people_map):
    """{member id: {'label', 'items', 'include'}}: the OL team members (teamOL true or "partly") with a member id named
    in the issues' `who` (the rows' proofreaders), each with the issues that name them and the member ids their roster
    entry says to include on the DM. People outside the team get none"""
    out = {}
    for i in issues:
        for name in (n.strip() for n in re.split(r"[;,/&]| and ", i.get("who") or "")):
            e = (people_map.get(name) or people_map.get(initials(name))) if name else None
            if e and e["team"] and e["slack"]:
                g = out.setdefault(e["slack"], {"label": e["label"], "items": [],
                                                "include": list(e.get("include") or [])})
                if i not in g["items"]:
                    g["items"].append(i)
    return out


def listing(xs):
    """'A', 'A and B', 'A, B, and C'"""
    xs = [x for x in xs if x]
    return xs[0] if len(xs) == 1 else " and ".join(xs) if len(xs) == 2 else \
        (", ".join(xs[:-1]) + ", and " + xs[-1] if xs else "")


def person_dm(label, items, new_keys, source, when, max_lines=40, member=None, held=0, repeat_days=1, others=None):
    """one person's daily DM as Slack messages (each <= ~3500 characters): a hello naming the count, their issues by
    check (new first, marked), and how to look a cell up. A 1:1 DM has no @mentions (Slack notifies the person of a
    DM anyway); with `member` (their member id: the message goes to a group DM) the hello @mentions them, so it is
    plain whom the list is for, and the last line names who reads along: `others` = the member ids of the rest of
    the conversation (None = the owner, as before 2026-12-31). `held` = how
    many more of their open issues are left out today because they were sent less than `repeat_days` days ago
    (send_dms); the hello and the last line say so"""
    others = ([owner()] if owner() else []) if others is None else [u for u in others if u]
    along = listing([f"<@{u}>" for u in others])
    first = f"<@{member}>" if member else label.split()[0] if label else "there"
    n_new = sum(1 for i in items if i["key"] in new_keys)
    n_all = len(items) + held
    head = (f"Hi {first}, today's check of the OL targets sheet ({source}, {when:%Y-%m-%d %H:%M} UTC) lists "
            f"{n_all} open issue{'s' if n_all != 1 else ''} on rows with your name"
            + ((f". Here {'are' if len(items) != 1 else 'is'} the {len(items)} that {'are' if len(items) != 1 else 'is'} "
                "new or due for a reminder" + (f" ({n_new} new)" if n_new else "")) if held
               else (f", {n_new} of them new" if n_new else "")) + ":")
    blocks = []
    for k in TITLES:
        sel = sorted((i for i in items if i["check"] == k), key=lambda i: (i["key"] not in new_keys, i["tab"], i["text"]))
        if sel:
            n_new_k = sum(1 for i in sel if i["key"] in new_keys)
            blocks.append("\n".join([section_head(k, len(sel), n_new_k)]
                                    + [issue_line(i, new_keys) for i in sel[:max_lines]]
                                    + ([f"• … and {len(sel) - max_lines} more"] if len(sel) > max_lines else [])))
    foot = (("Each issue is listed every day until it is fixed on the sheet (or in SeaTable). " if repeat_days <= 1
             else f"An issue that stays open comes back every {repeat_days} days until it is fixed on the sheet (or in "
                  "SeaTable). ")
            + (f"The other {held} {'were' if held != 1 else 'was'} sent to you in the last {repeat_days} days and "
               f"{'are' if held != 1 else 'is'} still open. " if held else "")
            + (f"{along} {'is' if len(others) == 1 else 'are'} in this conversation too, so questions can go here. "
               "For a cell's rows, send me `cell ROOT_ID` in a direct message, or `help`." if member and along
               else "Send me `cell ROOT_ID` for a cell's rows, or `help`."))
    msgs, cur = [], head
    for b in blocks + [foot]:
        for j, ln in enumerate(b.split("\n")):  # split between lines, so no message passes ~3500 characters
            sep = "\n\n" if j == 0 else "\n"
            if len(cur) + len(sep) + len(ln) > 3500:
                msgs.append(cur)
                cur = ln
            else:
                cur += sep + ln
    return msgs + [cur]


def send_dms(issues, new_keys, source, when, top, users_on, people_map, max_lines=40, pause=1.0, mode="copy",
             dm_log=None, repeat_days=1):
    """'report dms' / 'report both': each OL team member's issues to them by DM (users_on). `top` = the message in
    the owner's DM whose thread takes the copies and notes: the owner's report ('dms'), or a short message that says
    the report is in the channel ('both'). `mode` = the owner's 'owner_on_dms'
    switch: 'copy' = a 1:1 DM, copied into the thread of `top` (David 2026-12-06: "includes
    me/owner Slack CC'd/copied"); 'group' = to the group DM of the person, the owner and the bot (David 2026-12-08:
    "I want the owner to be included on those DMs initially"), the person @mentioned, no copy; when Slack does not
    open the group DM, the 1:1 DM and a copy that says why; 'off' = a 1:1 DM, no copy. The thread always names who
    was written to, and shows every DM that was not sent. With 'users' off nothing goes to anyone and the thread gets
    previews. One message a second. Returns (people sent to, previews, failed).
    Repeats (David 2026-12-12: "once an error has been DM'd to a user, give them 2-3 days to fix it before repeating
    the issue in a DM"): `dm_log` = {member id: {issue key: 'YYYY-MM-DD' it was last sent to them}} (state.json;
    None = no memory, everything is sent) and `repeat_days` = the owner's 'dm_repeat'. A person's DM holds the issues
    never sent to them and those last sent >= repeat_days days ago; the rest are counted in its last line. Nothing
    due = no DM that day, and the owner's thread names who was skipped. dm_log is updated for every DM that went out
    (not for previews or failures)"""
    import time
    sent = previews = failed = 0
    quiet = []  # sent, and no copy is due: the owner is in the conversation ('group') or wants none ('off')
    waiting = []  # nothing new and nothing due for a reminder: no DM today
    today = when.date()

    def due_held(member, items):
        log = (dm_log or {}).get(member, {})
        if dm_log is None or repeat_days <= 1:
            return items, []
        fresh = lambda i: i["key"] in log and (today - datetime.date.fromisoformat(log[i["key"]])).days < repeat_days
        return [i for i in items if not fresh(i)], [i for i in items if fresh(i)]

    def note(text):
        try:
            slack("chat.postMessage", channel=top["channel"], thread_ts=top["ts"], unfurl_links=False,
                  unfurl_media=False, text=text)
        except SlackError as e:
            print(f"copy to the owner failed: {e}")
        time.sleep(pause)

    n_group, refused = 0, {}  # how many went to a group DM, and Slack's reasons for the ones that did not
    n_incl = 0  # DMs that went out with the roster's "include" people in the conversation (or copied to them)
    names = {e["slack"]: e["label"] for e in people_map.values() if e.get("slack")}
    for member, g in sorted(dm_groups(issues, people_map).items(), key=lambda kv: kv[1]["label"].lower()):
        to, why = member, ""
        # the roster's "include" people for this person (David 2026-12-31: a supervisor on their students' DMs): in
        # the conversation whatever 'owner_on_dms' says; the owner joins it only with 'group'
        inc = list(g.get("include") or [])
        with_names = listing([names.get(u, f"<@{u}>") for u in inc])
        due, held = due_held(member, g["items"])
        if not due:
            waiting.append(f"{g['label']} ({len(held)} open)")
            continue
        if users_on and (mode == "group" or inc):
            try:
                to = group_dm(member, inc, with_owner=mode == "group")
                n_group += 1
            except SlackError as e:
                why = f" (1:1, because the group DM could not be opened: {e})"
                refused[str(e)] = refused.get(str(e), 0) + 1
        grouped = to != member
        msgs = person_dm(g["label"], due, new_keys, source, when, max_lines, member=member if grouped else None,
                         held=len(held), repeat_days=repeat_days,
                         others=([owner()] if mode == "group" else []) + inc)
        how = "sent"
        if users_on:
            try:
                for m in msgs:
                    slack("chat.postMessage", channel=to, text=m, unfurl_links=False, unfurl_media=False)
                    time.sleep(pause)
                sent += 1
                n_incl += bool(inc)
                if dm_log is not None:
                    dm_log.setdefault(member, {}).update({i["key"]: today.isoformat() for i in due})
            except SlackError as e:
                how, failed = f"NOT sent ({e})", failed + 1
            if how == "sent" and inc and not grouped:  # no group DM: the people to include get a copy each
                for u in inc:
                    try:
                        for j, m in enumerate(msgs):
                            slack("chat.postMessage", channel=u, unfurl_links=False, unfurl_media=False,
                                  text=(f"Copy of my DM to {g['label']} (a group DM with you in it could not be "
                                        "opened):\n" if j == 0 else "") + m)
                            time.sleep(pause)
                    except SlackError as e:
                        print(f"copy to an included person failed: {e}")
        else:
            how, previews = "not sent, the `users` switch is off", previews + 1
        label = g["label"] + (f" (with {with_names})" if inc and grouped else
                              f" (copied to {with_names})" if inc and how == "sent" else "")
        if how == "sent" and ((grouped and mode == "group") or mode == "off"):
            quiet.append(label)
            continue
        head = (f"Copy of my DM to {label}{why}:" if how == "sent"
                else f"{g['label']}: {how}; the DM would say" + (f" (with {with_names} in the conversation)" if inc
                                                                 else "") + ":")
        for j, m in enumerate(msgs):
            note((head + "\n" if j == 0 else "") + m)
    if quiet:
        note(("Sent in a group DM with you in it: " if mode == "group"
              else "Sent by DM, with no copy here (`owner_on_dms off`): ") + ", ".join(quiet) + ".")
    if waiting:
        note(f"No DM today (nothing new, and their open issues were sent less than {repeat_days} days ago; "
             "`dm_repeat` sets the days): " + ", ".join(waiting) + ".")
        print(f"dm_repeat {repeat_days}: no DM to {len(waiting)} of the people named (nothing new or due)")
    if n_incl:
        print(f"include: {n_incl} DM(s) with the roster's `include` people in the conversation or copied")
    if users_on and (mode == "group" or refused):
        # 2026-12-11: the log said 'DMs to 17 people' whether they went to group DMs or fell back to 1:1, and the
        # reason was only inside the thread. Say it in the log (Slack's error text only), and to the owner in a
        # message of its own, not in the thread
        print((f"owner_on_dms group: {n_group} in a group DM with the owner" if mode == "group"
               else f"include: {n_group} in a group DM") + f", {sum(refused.values())} 1:1 instead"
              + ("".join(f"; {n} x {why}" for why, n in refused.items())))
        if refused:
            n_ref = sum(refused.values())
            try:
                slack("chat.postMessage", channel=top["channel"], unfurl_links=False, unfurl_media=False,
                      text=(f"*Group DMs could not be opened* for {n_ref} of {n_ref + n_group} people, so each of them got "
                            "a 1:1 DM from me instead (copies are in the thread of my message above). Slack's reason: "
                            + "; ".join(f"`{why}` ({n} x)" for why, n in refused.items())
                            + (". To fix it: add the bot scope `mpim:write` to the app and reinstall it to the workspace "
                               "(guide, Part 2). No restart is needed; the next check then opens the group DMs."
                               if any("missing_scope" in w or "mpim:write" in w for w in refused) else ".")))
            except SlackError as e:
                print(f"note to the owner about the group DMs failed: {e}")
    return sent, previews, failed


GROUP_DM = {}  # {(member id, included ids, with the owner): id of that group DM}, filled by group_dm()


def group_dm(member, include=(), with_owner=True):
    """the id of the group DM of one OL team member, the bot, the owner (`with_owner`: 'owner_on_dms group') and the
    people the roster says to include on that member's DMs (`include`: member ids, as include_ids() gives them): Slack
    opens it, or hands back the one that exists (conversations.open; bot scope mpim:write). SlackError when the
    switches or Slack say no"""
    key = (member, tuple(include), bool(with_owner))
    if key not in GROUP_DM:
        d = slack("conversations.open", users=",".join(([owner()] if with_owner else []) + [member] + list(include)))
        GROUP_DM[key] = (d.get("channel") or {}).get("id") or ""
        if not GROUP_DM[key]:
            del GROUP_DM[key]
            raise SlackError("Slack conversations.open gave no conversation id")
    return GROUP_DM[key]


def person_label(member):
    """'Full Name (XX)' of a member id from the roster, else a Slack mention of it"""
    p = os.environ.get("FAAB_OL_BOT_PEOPLE", "").strip()
    try:
        for e in (people_lookup(json.load(open(p))).values() if p else ()):
            if e["slack"] == member:
                return e["label"]
    except (OSError, ValueError):
        pass
    return f"<@{member}>"


class SlackError(RuntimeError):
    """a Slack call that Slack refused, or that the owner's output switches did not let out"""


OWNER_DM = set()  # ids (D...) of the owner's direct-message conversation with the bot, learned from Slack
MENTION = re.compile(r"<!(?:channel|here|everyone|subteam\^[^>]*)>|<@([UW][A-Z0-9]+)(?:\|[^>]*)?>")


def owner():
    """the bot's owner, the one member who may change its switches and who always gets its output:
    FAAB_OL_BOT_OWNER (FAAB_OL_BOT_ONLY, the name used before 2026-12-04, still counts)"""
    return (os.environ.get("FAAB_OL_BOT_OWNER", "") or os.environ.get("FAAB_OL_BOT_ONLY", "")).strip()


def destination(channel):
    """'owner' (the owner's DM), 'channel' (FAAB_OL_BOT_CHANNEL), 'users' (another person: a member id, their DM, or
    a group DM that group_dm() opened for them and the owner) or None (any other channel: never)"""
    ch, own = str(channel or ""), owner()
    if ch and (ch == own or ch in OWNER_DM):
        return "owner"
    if ch and ch == os.environ.get("FAAB_OL_BOT_CHANNEL", "").strip():
        return "channel"
    return "users" if ch[:1] in ("U", "W", "D") or (ch and ch in GROUP_DM.values()) else None


def slack(method, **payload):
    """one Slack Web API call as the bot; SlackError when Slack says no. The owner's switches (settings()) are
    checked here, before anything leaves the machine: chat.postMessage to the owner's DM always; to the channel only
    with 'channel' on; to anyone else only with 'users' on; to no other channel ever. With 'users' off, @mentions of
    anyone but the owner are removed; @channel / @here always are. The one other call let through is
    conversations.open for the group DM of one OL team member with the owner ('owner_on_dms' = 'group') and / or
    exactly the people the roster says to include on that member's DMs ("include" in people.json), with 'users' on.
    A refused call raises SlackError and sends nothing."""
    import requests
    st, own, where = settings(), owner(), None
    if method == "conversations.open":
        ids = str(payload.get("users", "")).split(",")
        with_owner = bool(own) and ids[0] == own
        rest = ids[1:] if with_owner else ids  # the member the DM is for, then the people to include
        if not (set(payload) == {"users"} and own and rest and rest[0] and own not in rest and st["users"]
                and rest[0] in team_ids() and rest[1:] == include_ids(rest[0])
                and (st["owner_on_dms"] == "group" if with_owner else len(rest) > 1)):
            raise SlackError("not opened: a group DM is only for one OL team member with the owner (`owner_on_dms "
                             "group`) and the people the roster includes on that member's DMs, with the `users` "
                             "switch on")
    else:
        where = destination(payload.get("channel"))
        if method != "chat.postMessage" or where is None or (where != "owner" and not st[where]):
            raise SlackError(f"not sent: {method} to {payload.get('channel')} ("
                             + (f"the owner's '{where}' switch is off" if where in ("channel", "users")
                                else "not the bot's channel, the owner, or a person") + ")")
        payload["text"] = MENTION.sub(lambda m: m.group(0) if m.group(1) and (st["users"] or m.group(1) == own) else "",
                                      payload.get("text", ""))
    r = requests.post(f"https://slack.com/api/{method}", timeout=30, data=json.dumps(payload),
                      headers={"Authorization": f"Bearer {os.environ['SLACK_BOT_TOKEN']}",
                               "Content-Type": "application/json; charset=utf-8"})
    d = r.json()
    if not d.get("ok"):
        raise SlackError(f"Slack {method} failed: {d.get('error')}"
                         + (f" (the app needs the `{d['needed']}` scope: guide, Part 2)" if d.get("needed") else ""))
    if where == "owner" and d.get("channel"):
        OWNER_DM.add(d["channel"])
    return d


def post(channel, summary, details=(), thread_ts=None):
    """summary as a message (in thread_ts's thread when given), details as replies in its thread; one message a second
    (Slack's pace for posting to one conversation)"""
    import time
    top = slack("chat.postMessage", channel=channel, text=summary, unfurl_links=False, unfurl_media=False,
                **({"thread_ts": thread_ts} if thread_ts else {}))
    for d in details:
        time.sleep(1)
        slack("chat.postMessage", channel=top["channel"], text=d, thread_ts=thread_ts or top["ts"],
              unfurl_links=False, unfurl_media=False)
    return top


def activity_dir():
    """the time-spent page's data: the CAVE edit-log cache, the tables, the names file, and the page (www/)"""
    return os.path.join(OUT, "activity")


def publish(page, site, log=print):
    """copy the page to site/index.html for a web server (David 2026-12-04: a faab_usercontrib folder in his site's
    web folder, behind nginx). The folder must exist already: it is made by hand after the server's password
    protection is in place, so the page never sits unprotected in a web folder. Written to a hidden file first and
    then renamed, so the server never hands out half a page; readable by the server (644). True when published."""
    import shutil
    if not os.path.isdir(site):
        log(f"time-spent page: NOT published: {site} does not exist (make it after nginx's password is in place, "
            "see the guide)")
        return False
    tmp = os.path.join(site, ".index.html.part")
    shutil.copyfile(page, tmp)
    os.chmod(tmp, 0o644)
    os.replace(tmp, os.path.join(site, "index.html"))
    log(f"time-spent page: published to {site}/index.html")
    import grp
    st = os.stat(site)
    try:
        web_group = grp.getgrgid(st.st_gid).gr_name in ("www-data", "nginx")
    except KeyError:
        web_group = False
    if not (st.st_mode & 0o001) and not (web_group and st.st_mode & 0o010):
        # 2026-12-04: a folder made with the umask 027 (drwxr-x---) gave nginx's www-data user 403 Forbidden. To open
        # index.html by name the server only needs to enter the folder (x), not list it: 751 like its parent works
        log(f"time-spent page: WARNING: the web server cannot enter {site} (permissions "
            f"{oct(st.st_mode & 0o777)}), so it answers 403 Forbidden: chmod 751 {site}")
    return True


def run_activity(log=print, site=None):
    """the proofreaders' time-spent page (David 2026-11-21: generated on the Ubuntu machine, hosted there, nothing
    posted): scripts/admin/user_activity_ops.py reads the CAVE edit log since the last run (read-only view key; the
    cache in activity_dir() makes daily runs a few calls), scripts/admin/user_activity_plot.py --all writes
    activity/www/index.html, which publish() copies to `site` when given. Names: FAAB_OL_BOT_NAMES or
    activity/cave_user_names.csv (copied from David's cave_user_names.py run; the edit key never comes here, so a new
    account shows as 'user <id>' until that file is refreshed). Returns True when done."""
    import glob
    import subprocess
    act = activity_dir()
    www = os.path.join(act, "www")
    admin = os.path.join(REPO_DIR, "scripts", "admin")
    misc = sorted(glob.glob(os.path.join(REPO_DIR, "figures", "misc", "*_cave_user_names.csv")))
    cands = [os.environ.get("FAAB_OL_BOT_NAMES"), os.path.join(act, "cave_user_names.csv")] + misc[-1:]
    names = next((c for c in cands if c and os.path.exists(c)), os.path.join(act, "cave_user_names.csv"))
    nm = ["--names", names] if os.path.exists(names) else []
    os.makedirs(www, exist_ok=True)
    steps = [("edit log", [sys.executable, os.path.join(admin, "user_activity_ops.py"), "--cache", "faab_ol_bot",
                           "--out-dir", act] + nm),
             ("page", [sys.executable, os.path.join(admin, "user_activity_plot.py"), "--all", "--ops",
                       os.path.join(act, "user_activity_ops.csv"), "--out", os.path.join(www, "index.html")] + nm)]
    for what, cmd in steps:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=2 * 3600)
        except subprocess.TimeoutExpired:
            log(f"time-spent page: {what} gave no result after 2 h, stopped")
            return False
        out = [ln for ln in (p.stdout + p.stderr).splitlines() if ln.strip() and not re.search(r"it/s\]|s/it\]", ln)]
        if p.returncode:
            log(f"time-spent page: {what} FAILED (exit {p.returncode}): " + " / ".join(out[-3:]))
            return False
        log(f"time-spent page: {what} done; " + (out[-1] if out else ""))
    if not nm:
        log(f"time-spent page: no names file at {names} - people are shown as 'user <id>' (see the guide)")
    return publish(os.path.join(www, "index.html"), site, log) if site else True


def host(bind, port, log=print):
    """serve activity/www (the time-spent page) over HTTP in a background thread; bind 127.0.0.1 (default) = this
    machine only, reach it through an SSH tunnel (see the guide). Not needed with --site behind nginx"""
    import functools
    import http.server
    import threading
    www = os.path.join(activity_dir(), "www")
    os.makedirs(www, exist_ok=True)
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):  # keep the bot's screen quiet
            pass
    srv = http.server.ThreadingHTTPServer((bind, port), functools.partial(Quiet, directory=www))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(f"time-spent page served at http://{bind}:{port}/ (directory {www})")
    return srv


# ---- the listener: direct messages, @mentions and /faab-ol (David 2026-12-04), in the style of banc-bot (plain-text
# commands in a DM, the answer in the same conversation, a long one in a thread under the question)
CELL_ID = re.compile(r"(?<!\d)\d{18}(?!\d)")
CELL_FIELDS = ("status", "proofreader", "annotation", "xyz", "SeaTable", "notes")
GREETINGS = {"hi", "hello", "hey", "hiya", "howdy", "yo", "morning", "hallo", "hej"}
THANKS = {"thanks", "thank", "thx", "ty", "cheers"}
HELP = ("*faab-ol-bot* reads the FAAB optic-lobe tracking sheet; it never edits anything. Send me a direct message "
        "(or `/faab-ol ...`, or @mention me) with:\n"
        "• `check`: check the sheet now and list every open issue (new = not in the last daily post). At most once "
        "every 10 minutes\n"
        "• `cell 648518347606609544`, or just the root id, or the id and `?`: that cell's rows on the sheet\n"
        "• `status`: when the sheet was last checked and when it is checked next\n"
        "• `checks`: the list of checks, and which are turned off\n"
        "• `settings`: where the bot's output goes (channel, other people) and which checks are off\n"
        "Only the bot's owner can change its switches:\n"
        "• `off NAME` / `on NAME` (a name or number from `checks`): turn a check off or back on, for every report\n"
        "• `channel on` / `channel off`: the daily report goes to the channel, or to the owner only\n"
        "• `users on` / `users off`: the bot answers other people (with a copy to the owner) and @mentions or DMs "
        "them, or writes to the owner only\n"
        "• `report channel` / `report dms` / `report both`: the daily report goes where `channel` says, or each OL "
        "team member gets their own issues by DM and the owner the full report, or both (the report where `channel` "
        "says, and the DMs)\n"
        "• `owner_on_dms copy` / `group` / `off`: the owner gets a copy of every DM the bot sends someone, or the "
        "daily DMs go to a group DM with the owner in it, or neither\n"
        "• `dm_repeat N`: an issue a person already got by DM is sent to them again after N days if it is still open "
        "(1 = every day)\n"
        "• `pause until 2026-12-27` / `pause 2026-12-25 to 2026-12-27` / `pause off`: a quiet period (UTC, whole "
        "days): the daily check runs but posts nothing, to nobody\n"
        "• `help`: this list")
OWNER_ON_DMS_TEXT = {
    "copy": "each person gets a 1:1 DM, and the owner a copy (daily DMs in the thread under the owner's report, "
            "answers to commands in the owner's DM)",
    "group": "each person's daily DM goes to a group DM of them, the owner, and the bot, with the person @mentioned; "
             "answers to commands stay 1:1, with a copy to the owner",
    "off": "each person gets a 1:1 DM, and the owner no copies (the owner's report still names who was written to)"}


def settings_text():
    st, ch = settings(), os.environ.get("FAAB_OL_BOT_CHANNEL", "").strip()
    since = lambda k: f" (since {st['since'][k]})" if st["since"].get(k) else ""
    off = st["checks_off"]
    return ("*Settings* (only the bot's owner can change them)\n"
            + "• `channel` *" + ("on" if st["channel"] else "off") + "*" + since("channel") + ": the daily report goes "
            + ((f"to <#{ch}>" if ch else "to the channel (none set: FAAB_OL_BOT_CHANNEL)") if st["channel"]
               else "to the owner only") + "\n"
            + "• `users` *" + ("on" if st["users"] else "off") + "*" + since("users") + ": "
            + ("the bot answers other people (copies to the owner) and @mentions or DMs them" if st["users"]
               else "the bot writes to the owner only") + "\n"
            + "• `report` *" + st["report"] + "*" + since("report") + ": "
            + (("each OL team member gets their own issues by DM, and the owner the full report"
                if st["report"] == "dms" else "the daily report goes where `channel` says, with nobody @mentioned, "
                "and each OL team member also gets their own issues by DM")
               + ("" if st["users"] else " (while `users` is off the DMs are only previewed to the owner)")
               if st["report"] in ("dms", "both") else "the daily report goes where `channel` says") + "\n"
            + "• `owner_on_dms` *" + st["owner_on_dms"] + "*" + since("owner_on_dms") + ": "
            + OWNER_ON_DMS_TEXT[st["owner_on_dms"]] + "\n"
            + "• `dm_repeat` *" + str(st["dm_repeat"]) + "*" + since("dm_repeat") + ": " + dm_repeat_text(st["dm_repeat"])
            + "\n"
            + "• checks off: " + (", ".join(f"`{k}`" for k in off) if off else "none") + "\n"
            + "• `pause` (quiet periods: the daily check runs but posts nothing): "
            + pauses_text(datetime.datetime.now(datetime.timezone.utc)))


def dm_repeat_text(n):
    return ("a person's daily DM lists every open issue on their rows, every day" if n <= 1 else
            f"an issue a person already got by DM is sent to them again after {n} days if it is still open; new issues "
            "go out at the next check, and a day with nothing new or due sends that person no DM (the owner's report "
            "still lists everything every day)")


def switch_dm_repeat(user, arg, now):
    """'dm_repeat N' from the listener: (answer text, changed); only owner() may. N = days before an issue already
    sent to a person by DM is sent to them again (1 = every day)"""
    if not owner() or user != owner():
        return "Only the bot's owner can change where the bot's output goes.", False
    st = settings()
    if not (arg or "").isdigit() or not 1 <= int(arg) <= DM_REPEAT_MAX:
        return (f"Say `dm_repeat N` with N from 1 to {DM_REPEAT_MAX}: the days before an issue a person already got by "
                f"DM is sent to them again (1 = every day). It is `{st['dm_repeat']}` now."), False
    n = int(arg)
    if st["dm_repeat"] == n:
        return f"`dm_repeat` is already `{n}`.\n" + settings_text(), False
    st["dm_repeat"] = n
    st["since"]["dm_repeat"] = f"{now:%Y-%m-%d %H:%M} UTC"
    save_settings(st)
    return f"`dm_repeat`: `{n}` from the next check on.\n" + settings_text(), True


def switch_output(user, what, state, now):
    """'channel on|off' / 'users on|off' from the listener: (answer text, changed); only owner() may"""
    if not owner() or user != owner():
        return "Only the bot's owner can change where the bot's output goes.", False
    st = settings()
    on = state == "on"
    if what == "channel" and on and not os.environ.get("FAAB_OL_BOT_CHANNEL", "").strip():
        return "No channel is set: add FAAB_OL_BOT_CHANNEL (the channel's C... id) to the env file first.", False
    if st[what] == on:
        return f"`{what}` is already {state}.\n" + settings_text(), False
    st[what] = on
    st["since"][what] = f"{now:%Y-%m-%d %H:%M} UTC"
    save_settings(st)
    return f"Turned `{what}` {state}.\n" + settings_text(), True


def switch_report(user, mode, now):
    """'report channel|dms|both' from the listener: (answer text, changed); only owner() may"""
    if not owner() or user != owner():
        return "Only the bot's owner can change where the bot's output goes.", False
    want = {"channel": "channel", "dms": "dms", "dm": "dms", "direct": "dms", "both": "both"}.get(mode)
    if not want:
        return ("Say `report channel` (the daily report where `channel` says), `report dms` (each person by DM), or "
                "`report both` (the report where `channel` says, and each person by DM)."), False
    st = settings()
    if st["report"] == want:
        return f"The daily report is already `{want}`.\n" + settings_text(), False
    st["report"] = want
    st["since"]["report"] = f"{now:%Y-%m-%d %H:%M} UTC"
    save_settings(st)
    return f"Daily report: `{want}` from the next check on.\n" + settings_text(), True


def switch_owner_on_dms(user, mode, now):
    """'owner_on_dms copy|group|off' from the listener: (answer text, changed); only owner() may"""
    if not owner() or user != owner():
        return "Only the bot's owner can change where the bot's output goes.", False
    want = {"copy": "copy", "copies": "copy", "cc": "copy", "on": "copy", "group": "group", "groups": "group",
            "off": "off", "none": "off"}.get(mode)
    st = settings()
    if not want:
        return ("Say `owner_on_dms copy`, `owner_on_dms group`, or `owner_on_dms off`. It is `"
                + st["owner_on_dms"] + "` now.\n"
                + "\n".join(f"• `{k}`: {OWNER_ON_DMS_TEXT[k]}" for k in OWNER_ON_DMS)), False
    if st["owner_on_dms"] == want:
        return f"`owner_on_dms` is already `{want}`.\n" + settings_text(), False
    st["owner_on_dms"] = want
    st["since"]["owner_on_dms"] = f"{now:%Y-%m-%d %H:%M} UTC"
    save_settings(st)
    return (f"`owner_on_dms`: `{want}` from now on.\n"
            + ("Group DMs need the bot scope `mpim:write` (guide, Part 2). Where Slack does not open one, that person "
               "gets the 1:1 DM, and you get a copy that says why.\n" if want == "group" else "")
            + settings_text()), True


def checks_text():
    off = checks_off()
    lines = ["*Checks* (`off NAME` / `on NAME` turns one off or back on; only the bot's owner can)"]
    for n, (k, title) in enumerate(TITLES.items(), 1):
        state = f"*OFF* since {off[k]['since']}" if k in off else "on"
        lines.append(f"{n}. *{HEADINGS[k]}* (`{k}`, {state}): {title}")
    return "\n".join(lines)


def switch_check(user, cmd, arg, now):
    """'on' / 'off' from the listener: (answer text, changed). Only owner() may; the change is written to
    settings.json and holds for every report from the next check on"""
    if not owner() or user != owner():
        return "Only the bot's owner can turn checks on or off.", False
    k, why = find_check(arg)
    if not k:
        return why, False
    st = settings()
    off = st["checks_off"]
    if (cmd == "off") == (k in off):
        return f"`{k}` is already {cmd} ({TITLES[k]}).", False
    if cmd == "off":
        off[k] = {"since": f"{now:%Y-%m-%d %H:%M} UTC", "by": user}
    else:
        off.pop(k)
    save_settings(st)
    if cmd == "off":
        return (f"Turned off `{k}` ({TITLES[k]}). Reports leave it out, and their summary says it is off. "
                f"`on {k}` turns it back on."), True
    return (f"Turned `{k}` back on ({TITLES[k]}). The next report includes it again, and its issues count as new. "
            f"`off {k}` turns it off."), True


CELL_FIELD_MAX = {"notes": 600}  # characters of a field in a 'cell' answer (others 150)
SLACK_MAX = 3900  # characters per message we send (Slack shows ~4,000 before folding a message)


def cut(text, n):
    """text shortened to n characters, ending in '...' when anything was left out (a proofreader, 2026-12-18: long
    notes came back cut off without a sign; David: end it with a simple '...')"""
    t = text.strip()
    return t if len(t) <= n else t[:n].rstrip() + "..."


def split_message(text, limit=SLACK_MAX):
    """text in parts of <= limit characters, split between lines (a single longer line is split inside), so a long
    answer goes out as several messages instead of being cut off"""
    parts, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(line[:limit])
            line = line[limit:]
        if cur and len(cur) + 1 + len(line) > limit:
            parts.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur or not parts:
        parts.append(cur)
    return parts


def cell_rows(rows, rid, source):
    """Slack text: the sheet's rows of cell rid: its root_id_curr or root_id_orig is rid, or its xyz is on rid now
    (x['at'], the root at the xyz, as in the bot's messages; the sheet's ids can be older)"""
    ids = lambda x: (x["v"].get("root_id_curr", ""), x["v"].get("root_id_orig", ""), x.get("at", ""))
    hit = [x for x in rows if rid in ids(x)]
    if not hit:
        return (f"{rid} is on no row of the {source}: no root_id_curr or root_id_orig is this id, and no row's xyz "
                "is on this cell now.")
    out = [f"*{rid}* on the {source}: {len(hit)} row{'s' if len(hit) != 1 else ''}"]
    for x in sorted(hit, key=lambda x: (x["tab"], x.get("group") or 0)):
        v, (cu, orig, at) = x["v"], ids(x)
        where = x["tab"] + (f" group {x['group']}" if x.get("group") is not None else "")
        if cu != rid and at == rid:
            where += f" (its xyz is on this cell; the sheet's root_id_curr is {cu or 'blank'})"
        elif cu != rid:
            where += f" (as root_id_orig; root_id_curr {cu or 'blank'})"
        elif at and at != rid:
            where += " (its xyz is on " + ("no cell" if at == "0" else at) + ")"
        bits = [f"{k} {cut(v[k], CELL_FIELD_MAX.get(k, 150))}" for k in CELL_FIELDS if v.get(k, "").strip()]
        out.append(f"• {where}: " + (" · ".join(bits) or "no status, people, annotation, or xyz"))
    return "\n".join(out)


def parse_command(text):
    """(command, argument) from a DM, an @mention or /faab-ol text: 'check' | 'cell' (root id) | 'status' | 'checks' |
    'on' / 'off' (the check named after it) | 'report' (channel / dms) | 'owner_on_dms' (copy / group / off) | 'hello'
    | 'thanks' | 'help' | 'unknown' (the unknown word)"""
    t = MENTION.sub(" ", text or "").replace("&gt;", ">")
    words = t.lower().split()
    m = CELL_ID.search(t)
    if not words:
        return "help", ""
    if words[0] in ("check", "run"):
        return "check", ""
    if words[0] in ("checks", "settings"):
        return words[0], ""
    if words[0] in ("channel", "users") and len(words) > 1 and words[1] in ("on", "off"):
        return words[0], words[1]
    if words[0] in ("pause", "quiet", "resume", "unpause"):  # 'pause until 2026-12-27', 'pause A to B', 'pause off', 'resume'
        return "pause", ("off" if words[0] in ("resume", "unpause") else " ".join(words[1:]))
    if words[0] == "report":
        return "report", (words[1] if len(words) > 1 else "")
    if words[0] in ("dm_repeat", "dm-repeat", "repeat", "remind") or words[:2] == ["dm", "repeat"]:
        return "dm_repeat", (words[-1] if words[-1].isdigit() else "")  # 'dm_repeat 3', 'dm repeat 3', 'repeat 3'
    if words[0] in ("owner", "owner-on-dms", "owner_on_dms"):  # also 'owner on dms group', 'owner dms off', 'owner copy'
        return "owner_on_dms", (words[-1] if len(words) > 1 and words[-1] not in ("dms", "dm") else "")
    if words[0].strip("!.,") in GREETINGS:
        return "hello", ""
    if words[0].strip("!.,") in THANKS:
        return "thanks", ""
    if words[0] in ("on", "off"):
        return words[0], " ".join(words[1:])
    if words[0] == "cell" or (m and words[0].rstrip("?") == m.group()):
        return "cell", m.group() if m else ""
    if words[0] in ("status", "help", "?"):
        return ("help" if words[0] == "?" else words[0]), ""
    return "unknown", words[0][:40]


def make_handler(allowed, start, ack, log):
    """the Socket Mode request handler, handle(type, envelope_id, payload). ack(envelope_id, payload or None) answers
    Slack at once (within its 3 s). A request from a member for whom allowed(member) is true (asked per request: the
    owner's 'users' switch can change any time) goes to start(user, text, where), where = (channel, ts of the
    question) for a DM (the answer goes there, a long one in its thread) and (member id, None) otherwise (the answer
    goes to their DM, never into a channel). Anyone else gets no answer at all: an empty acknowledgement, so their
    /faab-ol just disappears. Skipped like banc-bot: bot messages, edits and other subtypes, replies inside threads;
    also a repeat (one DM can come as message.im and as app_mention)."""
    seen = collections.deque(maxlen=500)

    def handle(kind, envelope_id, payload):
        if kind == "slash_commands":
            user = payload.get("user_id", "")
            ok = allowed(user)
            ack(envelope_id, {"text": "On it: my answer comes as a direct message."} if ok else None)
            if ok:
                start(user, payload.get("text", ""), (user, None))
            else:
                log("listener: /faab-ol from someone the bot does not answer now, not answered")
            return
        ack(envelope_id, None)
        if kind != "events_api":
            return
        ev = payload.get("event") or {}
        dm = ev.get("type") == "message" and ev.get("channel_type") == "im"
        if not (dm or ev.get("type") == "app_mention") or ev.get("bot_id") or ev.get("subtype"):
            return
        if dm and ev.get("thread_ts"):
            return
        key = f"{ev.get('channel')}|{ev.get('ts')}"
        if key in seen:
            return
        seen.append(key)
        user = ev.get("user", "")
        if not allowed(user):
            log("listener: a message from someone the bot does not answer now, not answered")
            return
        if dm and user == owner():
            OWNER_DM.add(ev.get("channel"))  # message.im = the 1:1 conversation of this person with the bot
        start(user, ev.get("text", ""), (ev.get("channel"), ev.get("ts")) if dm else (user, None))
    return handle


def may_use(user):
    """who the listener answers: the owner always; others only with the owner's 'users' switch on, and then: the
    members in FAAB_OL_BOT_ADMINS when that is set, else the OL team of the roster (teamOL true or "partly"; David 2026-12-05: the
    people only pulled in from SeaTable are not to be messaged), else (no roster) anyone in the workspace"""
    if user and user == owner():
        return True
    if not user or not settings()["users"]:
        return False
    admins = {u.strip() for u in os.environ.get("FAAB_OL_BOT_ADMINS", "").split(",") if u.strip()}
    if admins:
        return user in admins
    team = team_ids()
    return user in team if team else True


def listen(start, log):
    """connect to Slack in Socket Mode (SLACK_APP_TOKEN): DMs, @mentions and /faab-ol reach this process with no
    open port; the slack_sdk package's built-in client reconnects by itself. Returns the client, or None when off."""
    try:
        from slack_sdk.socket_mode import SocketModeClient
        from slack_sdk.socket_mode.response import SocketModeResponse
        from slack_sdk.web import WebClient
    except ImportError:
        log("listener OFF: the slack_sdk package is missing (pip install -e 'faab[bot]', see the guide)")
        return None
    if not owner():
        log("listener OFF: no owner (set FAAB_OL_BOT_OWNER to your Slack member id, see the guide)")
        return None
    sm = SocketModeClient(app_token=os.environ["SLACK_APP_TOKEN"],
                          web_client=WebClient(token=os.environ["SLACK_BOT_TOKEN"]))
    handle = make_handler(may_use, start, lambda eid, p: sm.send_socket_mode_response(
        SocketModeResponse(envelope_id=eid, payload=p)), log)

    def on_request(client, req):
        try:
            handle(req.type, req.envelope_id, req.payload or {})
        except Exception as e:  # keep listening whatever one request does
            log(f"listener: {type(e).__name__}: {e}")
    sm.socket_mode_request_listeners.append(on_request)
    sm.connect()
    log("listener on: answers the owner" + (", and others ('users' switch on)" if settings()["users"]
                                             else " only ('users' switch off)") + "; send it 'help'")
    return sm


def serve(a):
    """persistent mode: the daily check at a.at UTC, each run a fresh subprocess; retries; never twice a day. With
    a.listen also the listener (commands check / cell / status / help); one check at a time (check_lock)"""
    import subprocess
    import threading
    import time
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # the faab repository
    log_path, last_path = os.path.join(OUT, "serve.log"), os.path.join(OUT, "last_run.txt")
    hh, mm = (int(x) for x in a.at.split(":"))
    utcnow = lambda: datetime.datetime.now(datetime.timezone.utc)
    me = [sys.executable, os.path.abspath(__file__)]
    source = ["--book", a.book] if a.book else ["--live"]
    check_lock, cell_lock, log_lock = threading.Lock(), threading.Lock(), threading.Lock()
    info = dict(started=utcnow(), manual=None, next=None)

    def rotate(today):
        """serve.log holds one UTC day (David 2026-12-04: "make the logs rotate daily"): on the first line of a new
        day the old file moves to logs/<stamp of its first line>_serve.log; old days are kept, never deleted"""
        if not os.path.exists(log_path):
            return
        first = open(log_path, encoding="utf-8").readline()
        try:
            t0 = datetime.datetime.strptime(first[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            t0 = datetime.datetime.fromtimestamp(os.path.getmtime(log_path), datetime.timezone.utc).replace(tzinfo=None)
        if t0.date() >= today:
            return
        os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
        dest = os.path.join(OUT, "logs", f"{t0:%Y%m%dd%H%M%St}UTC_serve.log")
        if os.path.exists(dest):  # never overwrite: add this file's lines to it
            with open(dest, "a", encoding="utf-8") as f:
                f.write(open(log_path, encoding="utf-8").read())
            os.remove(log_path)
        else:
            os.replace(log_path, dest)

    def log(msg):
        now = utcnow()
        line = f"{now:%Y-%m-%d %H:%M:%S} UTC  {msg}"
        print(line, flush=True)
        with log_lock:  # the listener's threads log too
            rotate(now.date())
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def slot(day):
        return datetime.datetime.combine(day, datetime.time(hh, mm), tzinfo=datetime.timezone.utc)

    def run_check(manual=False):
        """the check in a fresh subprocess, which reads the config file afresh (the caller holds check_lock): daily
        = as configured (--post), manual = every open issue, nothing posted by it, the state read but not changed;
        (ok, stdout)"""
        if a.pull:
            p = subprocess.run(["git", "-C", repo, "pull", "--ff-only"], capture_output=True, text=True)
            log("code: " + ((p.stdout or p.stderr).strip().splitlines() or ["?"])[-1])
        what = "manual check" if manual else "check"
        cmd = me + source + (["--all"] if manual else (["--post"] if a.post else [])) \
            + ([] if a.snapshot else ["--no-snapshot"])
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=3 * 3600, env=child_env())
        except subprocess.TimeoutExpired:
            log(f"{what}: no result after 3 h, stopped")
            return False, ""
        for ln in (p.stdout + p.stderr).splitlines():
            if ln.strip() and not re.search(r"it/s\]|s/it\]|Segmentation IDs", ln):
                log("  " + ln)
        log(f"{what}: {'done' if p.returncode == 0 else f'FAILED (exit {p.returncode})'}")
        return p.returncode == 0, p.stdout

    def hour_mark(now):
        """the last full hour (David 2026-12-29: "make the bot backups happen on the hour"; until then they ran at
        the daily check's minute, :30). The daily check still takes its own pair under its stamp (06:30)"""
        return now.replace(minute=0, second=0, microsecond=0)

    def run_backup():
        """the hourly backups of the live sheet and of SeaTable (David 2026-12-28: "every hour unless the 'current'
        backup is byte identical to the previous backup, in which case it is deleted"), in a fresh subprocess like the
        check (--backup-now); a failure is logged and the next hour tries again"""
        try:
            p = subprocess.run(me + ["--backup-now"], capture_output=True, text=True, timeout=1800, env=child_env())
        except subprocess.TimeoutExpired:
            return log("backup: no result after 30 min, stopped")
        for ln in (p.stdout + p.stderr).splitlines():
            if ln.strip() and not re.search(r"it/s\]|s/it\]", ln):
                log("  " + ln)
        log(f"backup: {'done' if p.returncode == 0 else f'FAILED (exit {p.returncode})'}")

    ctx = threading.local()  # who asked what, per listener thread: for the owner's copy

    def copy_to_owner(text):
        """a copy of an answer to anyone but the owner, in the owner's DM (David 2026-12-06: "includes me/owner
        Slack CC'd/copied"); none while the owner's 'owner_on_dms' switch is 'off'"""
        u = getattr(ctx, "user", "")
        if not u or u == owner() or settings()["owner_on_dms"] == "off":
            return
        try:
            parts = split_message(f"Copy of my answer to {person_label(u)}, who sent "
                                  f"`{getattr(ctx, 'text', '')[:200]}`:\n" + text)
            post(owner(), parts[0], parts[1:])
        except Exception as e:  # SlackError included
            log(f"listener: copy to the owner failed: {type(e).__name__}: {e}")

    def say(where, text):
        """an answer in the asker's DM; in the thread of their question when it is long (banc-bot's 1500); an answer
        longer than one Slack message continues in further messages in that thread (never cut off); copied to the
        owner when the asker is someone else"""
        ch, ts = where
        parts = split_message(text)
        out = post(ch, parts[0], parts[1:], thread_ts=ts if ts and len(text) > 1500 else None)
        copy_to_owner(text)
        return out

    def manual_check(where):
        now = utcnow()
        if check_lock.locked():
            return say(where, "A check is running right now; ask again when it is done (a few minutes).")
        if info["manual"] and now - info["manual"] < datetime.timedelta(minutes=10):
            nxt = info["manual"] + datetime.timedelta(minutes=10)
            return say(where, f"The last check on request started at {info['manual']:%H:%M} UTC; the next one can "
                              f"start at {nxt:%H:%M} UTC.")
        if not check_lock.acquire(blocking=False):
            return say(where, "A check is running right now; ask again when it is done (a few minutes).")
        try:
            info["manual"] = now
            say(where, "Checking the sheet now; it takes a few minutes.")
            ok, out = run_check(manual=True)
        finally:
            check_lock.release()
        m = re.search(r"^message: (.+?) \(\d+ detail", out, re.M)
        if not ok or not m:
            return say(where, "The check failed; serve.log on the bot's machine says why.")
        parts = [p.strip() for p in open(m.group(1), encoding="utf-8").read().split("\n\n---\n\n")]
        post(where[0], parts[0], [p for p in parts[1:] if p])  # like the daily post: details in its thread
        copy_to_owner(parts[0] + "\n(The details went to the thread under it.)")

    def cell(where, rid):
        if not rid:
            return say(where, "Which cell? Send its 18-digit root id, e.g. `cell 648518347606609544`.")
        if not cell_lock.acquire(blocking=False):
            return say(where, "One cell at a time: ask again in a moment.")
        try:  # one CAVE call per lookup, >= 10 s apart
            if info.get("cell") and (wait := 10 - (utcnow() - info["cell"]).total_seconds()) > 0:
                time.sleep(wait)
            info["cell"] = utcnow()
            p = subprocess.run(me + ["--cell", rid] + source, capture_output=True, text=True, timeout=600,
                               env=child_env())
        finally:
            cell_lock.release()
        m = re.search(r"^answer: (.+)$", p.stdout, re.M)
        if p.returncode or not m:
            log(f"cell: FAILED (exit {p.returncode}): " + " / ".join((p.stdout + p.stderr).strip().splitlines()[-2:]))
            return say(where, "The lookup failed; serve.log on the bot's machine says why.")
        say(where, open(m.group(1), encoding="utf-8").read().strip())

    def status():
        return (f"faab-ol-bot has been running since {info['started']:%Y-%m-%d %H:%M} UTC. It checks the "
                + ("live sheet" if not a.book else "backup " + os.path.basename(a.book)[:19])
                + f" every day at {a.at} UTC"
                + ((" and DMs each OL team member their open issues (the full report to the owner)"
                    if settings()["users"] else " and sends the owner the full report and previews of each person's DM")
                   if a.post and settings()["report"] == "dms" else
                   " and posts every open issue " + ("to the channel" if settings()["channel"] else "to the owner only")
                   + ("" if settings()["report"] != "both" else ", and DMs each OL team member their open issues"
                      if settings()["users"] else ", and sends the owner previews of each person's DM")
                   if a.post else " without posting (dry runs)")
                + f". Last daily check: {last or 'none yet'}; next: "
                + (f"{info['next']:%Y-%m-%d %H:%M} UTC" if info["next"] else "not known yet")
                + ". Last check on request: " + (f"{info['manual']:%Y-%m-%d %H:%M} UTC" if info["manual"] else "none")
                + ("; one is running now." if check_lock.locked() else ".") + "\n" + settings_text())

    def job(user, text, where):
        cmd, arg = parse_command(text)
        ctx.user, ctx.text = user, text
        log(f"listener: {cmd}")
        try:
            if cmd == "check":
                manual_check(where)
            elif cmd == "cell":
                cell(where, arg)
            elif cmd == "status":
                say(where, status())
            elif cmd == "checks":
                say(where, checks_text())
            elif cmd == "settings":
                say(where, settings_text())
            elif cmd in ("channel", "users"):
                answer, changed = switch_output(user, cmd, arg, utcnow())
                log(f"listener: {cmd} {arg}" + ("" if changed else " not done"))
                say(where, answer)
            elif cmd == "report":
                answer, changed = switch_report(user, arg, utcnow())
                log(f"listener: report {arg}" + ("" if changed else " not done"))
                say(where, answer)
            elif cmd == "owner_on_dms":
                answer, changed = switch_owner_on_dms(user, arg, utcnow())
                log(f"listener: owner_on_dms {arg}" + ("" if changed else " not done"))
                say(where, answer)
            elif cmd == "dm_repeat":
                answer, changed = switch_dm_repeat(user, arg, utcnow())
                log(f"listener: dm_repeat {arg}" + ("" if changed else " not done"))
                say(where, answer)
            elif cmd == "pause":
                answer, changed = switch_pause(user, arg, utcnow())
                log(f"listener: pause {arg}" + ("" if changed else " not done"))
                say(where, answer)
            elif cmd == "hello":
                say(where, "Hi! " + HELP)
            elif cmd == "thanks":
                say(where, "You're welcome!")
            elif cmd in ("on", "off"):
                answer, changed = switch_check(user, cmd, arg, utcnow())
                if changed:
                    log(f"listener: check {cmd}: {find_check(arg)[0]}")
                else:
                    log(f"listener: {cmd} not done")
                say(where, answer)
            elif cmd == "unknown":
                say(where, f"Sorry, `{arg}` is not one of my commands. Here is what I can do:\n" + HELP)
            else:
                say(where, HELP)
        except Exception as e:  # SlackError included: the listener goes on
            log(f"listener: {cmd} failed: {type(e).__name__}: {e}")

    def start(user, text, where):
        threading.Thread(target=job, args=(user, text, where), daemon=True).start()

    def next_check(now):
        if retry_at:
            return retry_at
        return slot(now.date()) if now < slot(now.date()) and last != now.date().isoformat() \
            else slot(now.date() + datetime.timedelta(days=1))

    last = open(last_path).read().strip() if os.path.exists(last_path) else ""
    now = utcnow()
    if a.run_now:
        last = ""
    elif not last and now >= slot(now.date()):
        last = now.date().isoformat()  # first start after today's time: the first run is tomorrow
    if a.host:
        host(a.bind, a.port, log)
    waits, attempt, retry_at, beat = [15, 30, 60], 0, None, None
    hourly = a.snapshot and not a.book  # backups of the live sheet and SeaTable every hour, on the hour
    backed = hour_mark(now)  # the first one comes at the next hour mark
    log(f"faab-ol-bot serving: the check runs every day at {a.at} UTC ("
        + (("posts to the channel" if settings()["channel"] else "posts to the owner only ('channel' switch off)")
           + f"; 'report' switch {settings()['report']}"
           if a.post else "dry runs: nothing is posted") + ("; pulls the code first" if a.pull else "")
        + ("; then the time-spent page" if a.activity else "")
        + ("; backups of the sheet and SeaTable every hour on the hour, kept when changed" if hourly else "")
        + f"); log {log_path}; stop with Ctrl+C")
    if os.path.isdir(OLD_OUT) and not os.path.exists(state_path()):
        log(f"NOTE: the bot's data now lives in {OUT}; {OLD_OUT} still holds the old data: stop the bot and move it "
            f"(mv {OLD_OUT} {OUT}; see the guide, 'Where the bot keeps things')")
    if a.activity and a.site:
        log(f"time-spent page: published after each daily check to {a.site}/index.html")
    sm = listen(start, log) if a.listen else None
    try:
        while True:
            now = utcnow()
            info["next"] = next_check(now)
            due = (retry_at is not None and now >= retry_at) or (
                retry_at is None and (a.run_now and not last or now >= slot(now.date())) and last != now.date().isoformat())
            if due:
                with check_lock:  # waits for a check on request to finish
                    ok, _ = run_check()
                if a.activity and (ok or attempt >= len(waits)):  # once a day, after the check
                    run_activity(log, a.site)
                if ok or attempt >= len(waits):
                    if not ok:
                        log("giving up for today")
                    last, attempt, retry_at = now.date().isoformat(), 0, None
                    open(last_path, "w").write(last)
                else:
                    retry_at = utcnow() + datetime.timedelta(minutes=waits[attempt])
                    attempt += 1
                    log(f"retry {attempt} of {len(waits)} at {retry_at:%H:%M} UTC")
                a.run_now = False
                if ok:
                    backed = hour_mark(utcnow())  # the check took this hour's backups itself, under its stamp
            if hourly and hour_mark(utcnow()) != backed:
                backed = hour_mark(utcnow())
                run_backup()
            if beat is None or now - beat >= datetime.timedelta(hours=6):
                log(f"alive; next check {next_check(now):%Y-%m-%d %H:%M} UTC")
                beat = now
            time.sleep(30)
    except KeyboardInterrupt:
        log("stopped (Ctrl+C)")
    finally:
        if sm is not None:
            sm.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--book", help="an xlsx backup of the sheet")
    src.add_argument("--live", action="store_true", help="export the live Google Sheet (service account)")
    ap.add_argument("--post", action="store_true", help="post to Slack (default: write the message to a file only)")
    ap.add_argument("--all", action="store_true", help="(no effect since 2026-12-05: every open issue is always listed)")
    ap.add_argument("--no-state", action="store_true", help="neither read nor update the state file")
    ap.add_argument("--snapshot", action=argparse.BooleanOptionalAction, default=True,
                    help="keep dated backups of the live sheet and of SeaTable's aedes_main table in snapshots/: "
                    "from each daily check and, with --serve, every hour; one that holds the same as the last one "
                    "kept is deleted (default on)")
    ap.add_argument("--backup-now", action="store_true", help="take the two backups (sheet and SeaTable) into "
                    "snapshots/ now, by the same rule as the hourly ones, and stop (read-only; nothing is posted)")
    ap.add_argument("--seatable-backup-now", action="store_true", help="take one copy of SeaTable's aedes_main table "
                    "into snapshots/ now, kept whatever it holds, and stop (read-only; nothing is posted)")
    ap.add_argument("--max-lines", type=int, default=40, help="issues listed per check")
    ap.add_argument("--serve", action="store_true", help="stay running and check every day at --at UTC")
    ap.add_argument("--at", default="06:30", help="daily check time, UTC HH:MM (with --serve)")
    ap.add_argument("--pull", action="store_true", help="git pull --ff-only before each daily check (with --serve)")
    ap.add_argument("--run-now", action="store_true", help="also run once right away (with --serve)")
    ap.add_argument("--activity", action="store_true", help="after each daily check, regenerate the proofreaders' "
                    "time-spent page on this machine (with --serve; nothing is posted)")
    ap.add_argument("--activity-now", action="store_true", help="regenerate the time-spent page once and stop")
    ap.add_argument("--host", action="store_true", help="serve the time-spent page over HTTP (with --serve)")
    ap.add_argument("--bind", default="127.0.0.1", help="address for --host (default 127.0.0.1 = this machine only)")
    ap.add_argument("--port", type=int, default=8765, help="port for --host (default 8765)")
    ap.add_argument("--site", help="with --activity / --activity-now: publish the page as SITE/index.html for a web "
                    "server (the folder must exist; make it after the server's password is in place)")
    ap.add_argument("--listen", action="store_true", help="answer DMs, @mentions and /faab-ol (with --serve; needs "
                    "SLACK_APP_TOKEN and FAAB_OL_BOT_OWNER)")
    ap.add_argument("--cell", help="write one cell's rows on the sheet to a file and print its path (the listener's "
                    "'cell' command)")
    a = ap.parse_args()
    load_config()
    if a.activity_now:
        os.makedirs(OUT, exist_ok=True)
        return None if run_activity(site=a.site) else sys.exit(1)
    if a.seatable_backup_now:
        os.makedirs(os.path.join(OUT, "snapshots"), exist_ok=True)
        n_st, st_note = seatable_snapshot(os.path.join(OUT, "snapshots", utc_stamp() + SNAP_SEATABLE))
        print(st_note + (f"\nin {os.path.join(OUT, 'snapshots')}" if n_st else ""))
        return None if n_st else sys.exit(1)
    if a.backup_now:  # the hourly backup of --serve runs this in a subprocess
        lines, failed = backup(utc_stamp())
        print("\n".join(lines) + f"\nin {os.path.join(OUT, 'snapshots')}")
        return sys.exit(1) if failed else None
    if a.cell:
        if not (a.book or a.live) or not CELL_ID.fullmatch(a.cell):
            ap.error("--cell needs an 18-digit root id and --book BACKUP.xlsx or --live")
        book = export_live(cache_path("live_cell.xlsx")) if a.live else a.book  # not the check's live.xlsx
        source = "live sheet" if a.live else f"backup {os.path.basename(a.book)[:19]}"
        rows, note = scan(openpyxl.load_workbook(book)), ""
        pts = [x for x in rows if len(XYZ.findall(x["v"].get("xyz", ""))) == 3]
        try:  # the root at each row's xyz, as the bot's messages name cells: one CAVE call (the points are cached)
            for x, r in zip(pts, roots_at_xyz([x["v"]["xyz"] for x in pts])):
                x["at"] = str(r)
        except Exception as e:
            note = f"\n(CAVE could not be reached ({type(e).__name__}), so only the sheet's own ids were compared.)"
        path = cache_path(f"{utc_stamp()}_cell.md")
        open(path, "w", encoding="utf-8").write(cell_rows(rows, a.cell, source) + note + "\n")
        print(f"answer: {path}")  # the path only: the answer names people and root ids
        return None
    if a.listen and not a.serve:
        ap.error("--listen runs with --serve")
    if a.post:
        need("SLACK_BOT_TOKEN")
        if not owner() and not (settings()["channel"] and os.environ.get("FAAB_OL_BOT_CHANNEL")):
            sys.exit(f"nowhere to post: set FAAB_OL_BOT_OWNER (the owner gets the report while the 'channel' switch "
                     f"is off) in {CONFIG}; see faab/docs/faab-ol-bot.md")
    if a.listen:
        need("SLACK_BOT_TOKEN", "SLACK_APP_TOKEN")
    if a.serve:
        if not a.book:
            need("FAAB_SHEET_ID")
        os.makedirs(OUT, exist_ok=True)
        return serve(a)
    if not (a.book or a.live):
        ap.error("give --book BACKUP.xlsx or --live (or --serve)")
    os.makedirs(OUT, exist_ok=True)
    stamp, when = utc_stamp(), datetime.datetime.now(datetime.timezone.utc)
    if a.live:
        book, source = export_live(cache_path("live.xlsx")), "live sheet"  # one copy, replaced each run
    else:
        book, source = a.book, f"backup {os.path.basename(a.book)[:19]}"
    keep = a.live and not a.all and not a.no_state  # the daily check (not a manual one, not a test run)
    quiet = paused(when) if a.post else None
    if quiet:  # a quiet period (pauses()): the check runs, nothing is posted or marked as reported
        print(f"quiet period until {quiet[1]:%Y-%m-%d %H:%M} UTC" + (f" ({quiet[2]})" if quiet[2] else "")
              + f", from {quiet[3]}: the check runs, nothing is posted")
        a.post = False
    notes = []
    if keep and a.snapshot:  # dated backups of the workbook just checked (David 2026-12-18) and of SeaTable (David
        # 2026-12-28) under the check's stamp, each kept unless it holds the same as the last one kept (the hourly
        # backups of --serve follow the same rule); a backup that fails is named in the report
        lines, failed = backup(stamp, book)
        print("\n".join(lines), flush=True)
        notes.extend(failed)
    rows = scan(openpyxl.load_workbook(book))
    print(f"{len(rows)} rows with a root id in {len({x['tab'] for x in rows})} tabs; checking", flush=True)
    off = checks_off()
    hist_path = os.path.join(OUT, IN_PROGRESS)
    history = {} if a.no_state or not os.path.exists(hist_path) else json.load(open(hist_path))
    history = update_in_progress(history, rows, when.date())
    issues = [i for i in check(rows, notes, off, history=history, today=when.date())
              if i["check"] not in off]  # off: not reported, not remembered
    if keep:  # only the daily check moves the history on (a manual check or a test run reads it at most)
        tmp_path = hist_path + ".tmp"
        json.dump(history, open(tmp_path, "w"), indent=0)
        os.replace(tmp_path, hist_path)
    state = {} if a.no_state or not os.path.exists(state_path()) else json.load(open(state_path()))
    seen = {rekey(k) for k in state.get("open", [])}
    # who got which issue by DM, and when: {member id: {issue key: 'YYYY-MM-DD'}}; None (--no-state) = no memory, so
    # every DM lists everything. Only a real post writes it back (below)
    dm_log = None if a.no_state else {m: {rekey(k): d for k, d in v.items()} for m, v in (state.get("dm") or {}).items()}
    first = not a.no_state and not os.path.exists(state_path())
    keys = {i["key"] for i in issues}
    new_keys = keys if (first or a.no_state) else keys - seen
    # resolved = in the last report and gone now; an issue of a check turned off since (or renamed) is not 'resolved'
    resolved = sum(1 for k in seen - keys if RENAMED.get(k.split("|")[0], k.split("|")[0]) not in off
                   and k.split("|")[0] not in RENAMED)
    st = settings()
    roster = people_lookup(json.load(open(os.environ["FAAB_OL_BOT_PEOPLE"]))) \
        if os.environ.get("FAAB_OL_BOT_PEOPLE") else None
    to_channel = st["channel"] and os.environ.get("FAAB_OL_BOT_CHANNEL", "").strip()
    # 'report both' (David 2026-12-09: "channel report plus DMs"): the report to the channel and each person theirs by
    # DM. With 'channel' off the report goes to the owner anyway, so 'both' is then the same as 'dms'
    both = st["report"] == "both" and bool(to_channel)
    dms = st["report"] in ("dms", "both") and not both
    pm = roster if st["users"] and not dms else None  # 'users' off, or report by DM: nobody @mentioned in the report
    if both and st["users"] and roster and dm_groups(issues, roster):
        notes = notes + ["each OL team member also gets the issues on rows with their name by DM"]
    if dms:
        notes = notes + [("each OL team member gets the issues on their rows by "
                          + {"copy": "DM; copies in this thread", "off": "DM; this thread names who (no copies)",
                             "group": "group DM with you in it; this thread names who"}[st["owner_on_dms"]]
                          if st["users"] else "report by DM, but `users` is off: previews of each person's DM in "
                          "this thread, nothing sent to them") if roster else "report by DM, but there is no roster "
                          "(FAAB_OL_BOT_PEOPLE): no DMs"]
    summary, details = compose(issues, new_keys, source, when, max_lines=a.max_lines, people_map=pm, notes=notes,
                               off=off, resolved=resolved, tag=not both)  # 'both': the DM tells them, no @mention too
    msg_path = report_path(stamp, "message.md")
    open(msg_path, "w", encoding="utf-8").write(summary + "\n\n---\n\n" + "\n\n---\n\n".join(details) + "\n")
    pd.DataFrame(issues, columns=["check", "cell", "tab", "who", "text", "key"]).assign(
        new=lambda d: d.key.isin(new_keys)).to_csv(report_path(stamp, "issues.tsv"), sep="\t", index=False)
    print(summary)  # counts only: names and root ids are in the detail messages, never printed
    print(f"message: {msg_path} ({len(details)} detail message(s))")
    if a.post and dms:  # 'report dms' (David 2026-12-06): the full report to the owner, each person theirs by DM
        try:
            top = post(owner(), summary, details)
        except SlackError as e:
            sys.exit(str(e))
        n_sent, n_prev, n_fail = send_dms(issues, new_keys, source, when, top, st["users"], roster or {},
                                          max_lines=a.max_lines, mode=st["owner_on_dms"], dm_log=dm_log,
                                          repeat_days=st["dm_repeat"]) if roster else (0, 0, 0)
        print(f"posted to Slack (report by DM): the full report to the owner; DMs to {n_sent} people, "
              f"{n_prev} previews, {n_fail} failed")
    elif a.post:  # every check posts (David 2026-12-05): the open issues until they are resolved, else an all-clear
        try:  # the owner's 'channel' switch: the channel, else the owner's DM
            post(to_channel or owner(), summary, details)
        except SlackError as e:
            sys.exit(str(e))
        print(f"posted to Slack ({'the channel' if to_channel else 'the owner only'}): summary + {len(details)} "
              "thread message(s)")
        if both and roster and dm_groups(issues, roster):
            # the DMs: their copies and notes go into a thread in the owner's DM, never into the channel
            head = (f"*faab-ol-bot daily DMs* ({source}, {when:%Y-%m-%d %H:%M} UTC): the report is in "
                    f"<#{to_channel}>. "
                    + ({"copy": "Each OL team member got the issues on their rows by DM; copies in this thread.",
                        "group": "Each OL team member got the issues on their rows in a group DM with you in it; this "
                                 "thread names who.",
                        "off": "Each OL team member got the issues on their rows by DM; this thread names who (no "
                               "copies)."}[st["owner_on_dms"]]
                       if st["users"] else "`users` is off, so nothing was sent to anyone: this thread has a preview "
                       "of each person's DM."))
            try:  # no exit when this fails: the channel has its report, and a failed check would post it again
                top = post(owner(), head)
            except SlackError as e:
                print(f"report both: the channel report was posted, the DMs were NOT sent: {e}")
            else:
                n_sent, n_prev, n_fail = send_dms(issues, new_keys, source, when, top, st["users"], roster,
                                                  max_lines=a.max_lines, mode=st["owner_on_dms"], dm_log=dm_log,
                                                  repeat_days=st["dm_repeat"])
                print(f"posted to Slack (report both, the DMs): DMs to {n_sent} people, {n_prev} previews, "
                      f"{n_fail} failed")
        elif both:
            n_named = sum(1 for i in issues if i.get("who"))
            n_team = len({e["slack"] for e in (roster or {}).values() if e["team"] and e["slack"]})
            print("report both: no DMs (" + ("no roster: FAAB_OL_BOT_PEOPLE" if not roster else
                                             "nobody in the roster is an OL team member with a member id" if not n_team
                                             else "nobody on the OL team is named in an open issue") + ")")
            # the rows name people and the roster cannot reach anyone: a setup fault, so the owner is told (2026-12-10:
            # a 'both' run that sent no DMs said nothing). Quiet when the roster is fine and only others are named
            if n_named and not n_team and owner():
                why = ("the roster has no OL team member with a Slack member id (`teamOL` and `slack` in people.json; "
                       "guide, Part 6)." if roster else
                       "this machine has no roster: `FAAB_OL_BOT_PEOPLE` is not set in the bot's config, or the file "
                       "it names is empty (guide, Part 6).")
                try:
                    post(owner(), f"*faab-ol-bot daily DMs* ({source}, {when:%Y-%m-%d %H:%M} UTC): the report is in "
                                  f"<#{to_channel}>. No DMs went out: " + why)
                except SlackError as e:
                    print(f"report both: the note to the owner was not sent: {e}")
    if not a.no_state and a.post:  # only a real post moves the 'already reported' line; dry runs leave it
        # the DM memory keeps open issues only: one that was fixed and comes back is new again, and goes out at once
        dm = {m: {k: d for k, d in v.items() if k in keys} for m, v in (dm_log or {}).items()}
        json.dump({"updated": f"{when:%Y-%m-%d %H:%M} UTC", "open": sorted(keys),
                   "dm": {m: v for m, v in dm.items() if v}}, open(state_path(), "w"), indent=1)
        print(f"state: {len(keys)} open issues remembered in {state_path()}")


if __name__ == "__main__":
    main()
