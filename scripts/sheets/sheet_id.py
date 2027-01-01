"""Print the live OL targets sheet's id, and nothing else, for the Google Sheets connector calls of the daily refresh
(scripts/sheets/daily_refresh.py). The id is not in the repo: FAAB_SHEET_ID in the environment, or the
FAAB_SHEET_ID=... line of ~/.config/faab-ol-bot/env (no other line of that file is read out)."""
import os
import sys

v = os.environ.get("FAAB_SHEET_ID", "").strip()
if not v:
    p = os.path.expanduser("~/.config/faab-ol-bot/env")
    for ln in open(p) if os.path.exists(p) else []:
        if ln.strip().startswith("FAAB_SHEET_ID="):
            v = ln.strip().split("=", 1)[1].strip().strip('"').strip("'")
if not v:
    sys.exit("no FAAB_SHEET_ID in the environment or in ~/.config/faab-ol-bot/env")
print(v)
