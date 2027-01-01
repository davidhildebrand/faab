"""Why is a roster "include" person in one daily DM and not in another? Read-only: replays the bot's own roster
lookup and DM grouping on this machine and prints initials, counts, and dates only (never a member id, a name, or a
secret). Nothing is sent to Slack.
  1. the switches that matter (users, report, owner_on_dms, dm_repeat);
  2. every roster entry with "include": how many of its include people resolve to a member id, and why not;
  3. member ids and spellings that more than one roster entry claims (the DM then takes one entry's include);
  4. the newest issue table (state/reports/*_issues.tsv, or the one given): per person with a DM group, the issues,
     the include people on it, and how the person is written on the sheet;
  5. the DM log (state.json): the last day a DM went to each of those people, and how many issues it listed.
Usage: include_check.py [ISSUES.tsv]"""
import collections
import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import faab_ol_bot as B  # noqa: E402

B.load_config()
path = os.environ.get("FAAB_OL_BOT_PEOPLE", "").strip()
if not path:  # not the bot's machine: the roster draft next to the config, so the replay still runs
    path = os.path.join(B.CONFIG_DIR, "people.json")
    os.environ["FAAB_OL_BOT_PEOPLE"] = path
    print("FAAB_OL_BOT_PEOPLE is not set: using people.json in the config folder")
if not os.path.exists(path):
    sys.exit("no roster: the file FAAB_OL_BOT_PEOPLE names is missing")
raw = json.load(open(path))
pm = B.people_lookup(raw)
own = B.owner()
st = B.settings()
print("switches:", {k: st.get(k) for k in ("users", "report", "owner_on_dms", "dm_repeat")})

slack_of = {k: (v if isinstance(v, str) else (v or {}).get("slack") or "").strip() for k, v in raw.items()}
print("\nroster entries with include (key: include keys -> people in the conversation):")
for k, v in raw.items():
    inc = [str(x).strip() for x in (v.get("include") or [])] if isinstance(v, dict) else []
    if not inc:
        continue
    why = []
    for x in inc:
        if x not in raw:
            why.append(f"{x}: no such roster key")
        elif not slack_of.get(x):
            why.append(f"{x}: no member id")
        elif not (isinstance(raw[x], str) or B.PEOPLE.on_team(raw[x])):
            why.append(f"{x}: not on the OL team")
        elif slack_of[x] == own:
            why.append(f"{x}: is the owner (left to owner_on_dms)")
        elif slack_of[x] == slack_of.get(k):
            why.append(f"{x}: the same member id as {k}")
    e = pm.get(k) or {}
    print(f"  {k}: {inc} -> {len(e.get('include') or [])}" + (f"; has no member id itself" if not slack_of.get(k) else "")
          + (f"; looked up under another entry ({e.get('key')})" if e.get("key") != k else "")
          + (f"; {'; '.join(why)}" if why else ""))

by_slack = collections.defaultdict(list)
for k, s in slack_of.items():
    if s:
        by_slack[s].append(k)
print("\nmember ids held by more than one roster entry:", [ks for ks in by_slack.values() if len(ks) > 1] or "none")
claims = collections.defaultdict(set)
for k, v in raw.items():
    for n in [k] + ([v.get("name", "")] + list(v.get("aliases") or []) if isinstance(v, dict) else []):
        if n and n != "?":
            claims[n].add(k)
dup = {", ".join(sorted(ks)) for ks in claims.values() if len(ks) > 1}
print("roster entries that share a spelling (the later entry wins):", sorted(dup) or "none")

tables = sorted(glob.glob(os.path.join(B.OUT, "reports", "*_issues.tsv")))
table = sys.argv[1] if len(sys.argv) > 1 else (tables[-1] if tables else "")
state = json.load(open(B.state_path())) if os.path.exists(B.state_path()) else {}
log = state.get("dm") or {}
if not table:
    sys.exit("\nno issue table in state/reports")
issues = pd.read_csv(table, sep="\t", dtype=str).fillna("").to_dict("records")
groups = B.dm_groups(issues, pm)
print(f"\nissue table {os.path.basename(table)}: {len(issues)} issues; {len(groups)} people with a DM group")
print("  key(s): issues; include people on the DM; written on the sheet as; last DM day (issues listed that day)")
for member, g in sorted(groups.items(), key=lambda kv: kv[1]["label"].lower()):
    keys = sorted({e["key"] for e in pm.values() if e["slack"] == member})
    whos = sorted({n.strip() for i in g["items"] for n in B.re.split(r"[;,/&]| and ", i.get("who") or "")
                   if n.strip() and (pm.get(n.strip()) or pm.get(B.initials(n.strip())) or {}).get("slack") == member})
    days = collections.Counter((log.get(member) or {}).values())
    last = max(days) if days else "never"
    print(f"  {'/'.join(keys)}: {len(g['items'])}; {len(g['include'])} (include_ids: {len(B.include_ids(member))}); "
          f"{whos}; {last}" + (f" ({days[last]})" if days else ""))
quiet = sorted(k for k, v in raw.items() if isinstance(v, dict) and v.get("include") and slack_of.get(k) not in groups)
print("entries with include and no issue in this table (no DM from it):", quiet or "none")
