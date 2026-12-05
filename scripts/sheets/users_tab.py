"""The OL targets sheet's Users tab as a one-tab file to import (David 2026-12-05: "create a new sheet tab for 'Users' or
something that shows which initials go with which users"): initials, full name, OL team yes / no, from the roster
(faab.partners.people; ~/.config/faab-ol-bot/people.json, not in this repository). Only names and the team flag go on
the tab (the sheet is shared by link): no Slack or CAVE ids. Every sheet update keeps the tab in step with the roster
(seatable_sync.people_initials) and exports it when it changed; this script is for adding it by hand.
Writes figures/sheets/<stamp>_FAABopticlobetargets-Users.xlsx. Usage: users_tab.py"""
import openpyxl

from faab.config import FIGURES
from faab.partners import people as P
from faab.partners.sheet import utc_stamp

roster = P.load()
if roster is None:
    raise SystemExit(f"no roster at {P.path()}")
wb = openpyxl.Workbook()
wb.remove(wb.active)
P.write_users_tab(wb, roster)
out = f"{FIGURES}/sheets/{utc_stamp()}_FAABopticlobetargets-{P.USERS_TAB}.xlsx"
wb.save(out)
rows = P.users_rows(roster)
print(f"wrote {out}: {len(rows)} people ({sum(r[2] == 'yes' for r in rows)} on the OL team)")
