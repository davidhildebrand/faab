"""The daily refresh of the OL targets sheet, up to the plan (David 2026-12-31: "let's run the daily refresh under a
standing go and build the planner for it"). Nothing here writes to the sheet: it ends with a plan file.

Steps
  1. sheet_snapshot.py            a backup of the live sheet (BASE), unless --base is given
  2. update_book.py BASE          the normal update with its defaults (worked statuses held), -> BUILT (full workbook)
  3. the bot's checks on BASE and on BUILT (faab_ol_bot.py --book X --no-state: nothing posted, nothing remembered),
     then bot_issue_diff.py: an update must not close what the bot is waiting on people for, except autocorrections
  4. sheet_plan.py plan BASE BUILT    the in-place edits, self-checked, with the verdict 'in place' or 'too big'
The last lines name the files for the next steps, which are done by hand (through the Google Sheets connector):
  - a new backup (LIVE) right before the edits; if a planned tab changed since BASE:
    carry_edits.py BASE LIVE BUILT, then sheet_plan.py plan LIVE CARRIED
  - each tab's request files as batchUpdate calls, in the order written
  - a backup after, and sheet_plan.py verify AFTER BUILT --tabs <planned> --other LIVE --skip-cols <the same>

Usage (venv python): daily_refresh.py [--base BACKUP.xlsx] [--built FULL.xlsx] [--skip-bot] [--sheet-ids IDS.json]
  --built skips the update (the plan for a workbook that exists); --sheet-ids defaults to
  ~/.config/faab-ol-bot/sheet_tabs.json (tab ids and grid sizes of the live sheet; not in the repo)"""
import argparse
import os
import re
import subprocess
import sys

from faab.config import TMP
from faab.partners.sheet import utc_stamp

HERE = os.path.dirname(os.path.abspath(__file__))
BOT = os.path.join(os.path.dirname(HERE), "bot")
IDS = os.path.expanduser("~/.config/faab-ol-bot/sheet_tabs.json")
# long lists of partner ids that change on hundreds of rows whenever a partner is edited: too bulky to send cell by
# cell every day, so on rows the sheet already has they wait for the next whole-tab update
SKIP = "T4T5_root_id,T4T5-1_root_id,hop2_root_id,hop1_root_id"


def run(name, args, log, show=25):
    p = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    out = p.stdout + p.stderr
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {name}: {' '.join(args)}\n{out}")
    lines = [ln for ln in out.splitlines() if ln.strip()]
    print(f"\n== {name}" + (f" (exit {p.returncode})" if p.returncode else ""))
    print("\n".join(lines[-show:]), flush=True)
    return p.returncode, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base")
    ap.add_argument("--built")
    ap.add_argument("--skip-bot", action="store_true")
    ap.add_argument("--sheet-ids", default=IDS)
    ap.add_argument("--skip-cols", default=SKIP, help="sheet_plan.py --skip-cols (default: the partner id lists)")
    ap.add_argument("--catch-up", type=int, default=40,
                    help="sheet_plan.py --catch-up: list cells rewritten per tab and run, beyond the root swaps")
    a = ap.parse_args()
    log = os.path.join(TMP, f"{utc_stamp()}_daily_refresh.log")
    base = a.base
    if not base:
        rc, out = run("backup", [os.path.join(HERE, "sheet_snapshot.py")], log)
        hit = re.search(r"backup of the live sheet: (\S+\.xlsx)", out)
        if rc or not hit:
            sys.exit(f"no backup; see {log}")
        base = hit.group(1)
    built = a.built
    if not built:
        rc, out = run("update", [os.path.join(HERE, "update_book.py"), base], log, show=60)
        hits = re.findall(r"full workbook (\S+\.xlsx)", out)
        if rc or not hits:
            sys.exit(f"the update failed or wrote no workbook; see {log}")
        built = hits[-1]
    issues = []
    if not a.skip_bot:
        for name, book in (("bot checks on BASE", base), ("bot checks on BUILT", built)):
            rc, out = run(name, [os.path.join(BOT, "faab_ol_bot.py"), "--book", book, "--no-state"], log, show=4)
            hit = re.search(r"message: (\S+)_message\.md", out)
            if rc or not hit:
                print(f"   no issue table from {name}; the comparison is skipped (see {log})")
                issues = []
                break
            issues.append(hit.group(1) + "_issues.tsv")
        if len(issues) == 2:
            run("bot issues before vs after", [os.path.join(BOT, "bot_issue_diff.py"), *issues], log, show=80)
    args = [os.path.join(HERE, "sheet_plan.py"), "plan", base, built, "--skip-stamps"]
    if a.skip_cols:
        # David 2026-12-31: "Slowly fix the 679 cells with older roots. No need for it to be immediate."
        args += ["--skip-cols", a.skip_cols, "--catch-up", str(a.catch_up)]
    if os.path.exists(a.sheet_ids):
        args += ["--sheet-ids", a.sheet_ids]
    rc, out = run("plan", args, log, show=60)
    print(f"\nBASE  {base}\nBUILT {built}\nlog   {log}")
    if rc:
        sys.exit("no plan (see the lines above)")


if __name__ == "__main__":
    main()
