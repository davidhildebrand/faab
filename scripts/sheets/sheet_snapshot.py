"""A backup of the LIVE OL targets sheet, taken on request (David 2026-12-27: "The bot has the ability to connect to
the sheet and see current status, right? That means you can, too? Let's build that out... so you can take
backups/snapshots when asked to just like the bot does daily and for checks").

Read-only: downloads the sheet's xlsx export with the bot's own export_live (the sheet is shared as 'anyone with the
link can view', so no login; with GOOGLE_APPLICATION_CREDENTIALS set, the read-only service account instead). Nothing
is written to the sheet, and no CAVE, Slack or SeaTable call is made unless --check is given.

The sheet's id is never in the repo: FAAB_SHEET_ID in the environment, or a FAAB_SHEET_ID=... line in
~/.config/faab-ol-bot/env (the bot's config file; values are never printed).

Usage (venv python):
  sheet_snapshot.py                 -> <tmp>/<stamp>_FAAB_OpticLobeTargets_Backup.xlsx (stamp = download time, UTC),
                                       the same name and place as a backup made by hand, so every tool takes it
  sheet_snapshot.py --out DIR       another folder
  sheet_snapshot.py --check         then run the bot's checks on it (faab_ol_bot.py --book FILE --all --no-state:
                                    nothing posted, nothing remembered; CAVE read-only, throttled by the bot)
  sheet_snapshot.py --diff OLD.xlsx rows with a root id per tab, next to those of an older backup
Prints the file, its size, and the rows with a root id per tab."""
import argparse
import collections
import os
import re
import subprocess
import sys

import openpyxl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bot"))
import faab_ol_bot as B  # noqa: E402
from faab.config import TMP  # noqa: E402
from faab.partners.sheet import utc_stamp  # noqa: E402

NAME = "FAAB_OpticLobeTargets_Backup.xlsx"


def tab_rows(path):
    wb = openpyxl.load_workbook(path, read_only=False)
    n = collections.Counter(x["tab"] for x in B.scan(wb))
    for ws in wb.worksheets:  # tabs without the usual header (TwigSub: ids in the first two columns): count id rows
        if not n.get(ws.title):
            k = sum(1 for r in ws.iter_rows(max_col=2, values_only=True) if any(v is not None and re.fullmatch(r"\d{18}", str(v).strip()) for v in r))
            if k:
                n[ws.title] = k
    return wb.sheetnames, n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=TMP, help="folder for the backup (default: the project's tmp)")
    ap.add_argument("--check", action="store_true", help="run the bot's checks on the backup (no posting, no state)")
    ap.add_argument("--diff", metavar="OLD.xlsx", help="an older backup to compare the row counts with")
    a = ap.parse_args()
    B.load_config()
    if not os.environ.get("FAAB_SHEET_ID"):
        sys.exit(f"no FAAB_SHEET_ID in the environment or in {B.CONFIG} (a line FAAB_SHEET_ID=<the id in the sheet's URL>)")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{utc_stamp()}_{NAME}")
    B.export_live(path)
    tabs, n = tab_rows(path)
    print(f"backup of the live sheet: {path} ({os.path.getsize(path) / 1e6:.1f} MB, {len(tabs)} tabs)")
    old = tab_rows(a.diff)[1] if a.diff else None
    for t in tabs:
        line = f"  {t}: {n.get(t, 0)} rows with a root id"
        if old is not None:
            line += f" (was {old.get(t, 0)})"
        print(line)
    if old is not None:
        for t in sorted(set(old) - set(tabs)):
            print(f"  {t}: gone (was {old[t]})")
    if a.check:
        bot = os.path.join(os.path.dirname(os.path.abspath(B.__file__)), "faab_ol_bot.py")
        sys.exit(subprocess.call([sys.executable, bot, "--book", path, "--all", "--no-state"]))


if __name__ == "__main__":
    main()
