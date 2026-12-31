"""Link people.json to the CAVE user ids of the time-spent page and set who is on the OL team (David 2026-12-05: "link
these Slack IDs and names with the CAVE IDs used in faab_usercontrib ... MFM for example"; teamOL: "Some are just
being pulled into the sheet from SeaTable but are not going to be responsible for the issues"). Offline: reads the
roster and a cave_user_names.csv (user, name; made by scripts/admin/cave_user_names.py with David's key).
For each roster entry (keyed by SeaTable initials) the CAVE ids whose name is
  - the entry's full name or one of its aliases (case, accents, dots ignored)                         -> sure
  - for a code without a name ('?'): the only CAVE name whose words' initials spell the code (MFM =
    Mohd Freezely Mazri); the name is filled in                                                        -> sure
  - the same first and last word as the full name (Mohd Mazri = Mohd Freezely Mazri), or only the first
    name when CAVE has nothing more ('Aleyna' for Aleyna Salem)                                        -> probable
go into "cave": [ids] (ids already there are kept). --team KEY ... / --not-team KEY ... set "teamOL" true / false;
--partly KEY ... sets "partly" (in between: 'partly' on the Users tab, still tagged by the bot; David 2026-12-06).
The result is written next to the roster as people.json.proposed (the roster itself is unchanged); the CAVE editors
who are in no roster entry are listed. Usage:
  roster_update.py [--roster PATH] [--names CSV] [--team KEY ...] [--not-team KEY ...] [--partly KEY ...]
                   [--include KEY ... --on KEY ...]
  --include YY --on XX ZZ puts YY in the conversation of XX's and ZZ's daily DMs (the roster's "include" field)
  (defaults: ~/.config/faab-ol-bot/people.json; the newest figures/misc/*_cave_user_names.csv, else the bot's
  state/activity/cave_user_names.csv)"""
import argparse
import glob
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import faab_ol_bot as B  # noqa: E402
from slack_people import norm  # noqa: E402

WORD = re.compile(r"[A-Za-zÀ-ÿ]+")


def all_initials(name):
    return "".join(w[0] for w in WORD.findall(name)).upper()


def match_cave(key, e, cave):
    """[(user id, how, CAVE name)] for one roster entry; cave = [(id, name)]"""
    name = str(e.get("name") or "").strip()
    known = {norm(x) for x in [name] + list(e.get("aliases") or []) if x and x != "?"}
    sure = [(u, "sure", n) for u, n in cave if norm(n) in known]
    if sure:
        return sure
    out = []
    if name in ("", "?"):
        hits = [(u, "sure", n) for u, n in cave if all_initials(n) == key and len(key) >= 2]
        if len(hits) != 1:
            return []
        out, name = hits, hits[0][2]  # then also this person's other accounts (Mohd Mazri for MFM)
    w = norm(name).split()
    for u, n in cave:
        if any(u == x for x, _, _ in out):
            continue
        c = norm(n).split()
        if len(w) >= 2 and len(c) >= 2 and c[0] == w[0] and c[-1] == w[-1]:
            out.append((u, "probable", n))
        elif len(c) == 1 and c[0] == w[0]:
            out.append((u, "probable", n))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roster", default=os.path.join(B.CONFIG_DIR, "people.json"))
    ap.add_argument("--names")
    ap.add_argument("--team", nargs="*", default=[])
    ap.add_argument("--not-team", nargs="*", default=[])
    ap.add_argument("--partly", nargs="*", default=[])
    ap.add_argument("--patch", help="a JSON file {KEY: {field: value}} applied first: a new KEY adds a person; 'name' "
                    "replaces the name (the old one becomes an alias); 'aliases' and 'cave' ids are added to the lists "
                    "(ids of accounts not in the names file: no Aedes edits in its window)")
    ap.add_argument("--include", nargs="*", default=[], metavar="KEY",
                    help="with --on: the people (initials) to put in the conversation of the daily DMs of the --on "
                         "people (\"include\" in the roster; added to what is there)")
    ap.add_argument("--on", nargs="*", default=[], metavar="KEY", help="whose daily DMs --include applies to")
    a = ap.parse_args(argv)
    if bool(a.include) != bool(a.on):
        sys.exit("--include and --on go together: --include YY --on XX ZZ")
    names = a.names or next(iter(sorted(glob.glob(os.path.join(B.REPO_DIR, "figures", "misc",
                                                             "*_cave_user_names.csv")))[-1:]), None) \
        or os.path.join(B.OUT, "activity", "cave_user_names.csv")
    roster = json.load(open(a.roster))
    for key, fields in (json.load(open(a.patch)) if a.patch else {}).items():
        e = roster.setdefault(key, {"name": "?", "aliases": [], "slack": ""})
        if isinstance(e, str):
            roster[key] = e = {"name": "?", "aliases": [], "slack": e}
        for f, v in fields.items():
            if f in ("aliases", "cave"):  # lists: added to, never replaced (cave ids as text, like the names file's)
                e[f] = list(dict.fromkeys(list(e.get(f) or []) + [str(x) for x in v]))
            elif f == "name":
                old = str(e.get("name") or "")
                if old and old not in ("?", v):
                    e["aliases"] = list(dict.fromkeys(list(e.get("aliases") or []) + [old]))
                e["name"] = v
            else:
                e[f] = v
    c = pd.read_csv(names, dtype=str).fillna("")
    cave = [(str(u), n.strip()) for u, n in zip(c["user"], c["name"]) if n.strip()]
    print(f"{len(roster)} people in {a.roster}; {len(cave)} CAVE users in {names}")
    unknown = [k for k in a.team + a.not_team + a.partly + a.include + a.on if k not in roster]
    if unknown:
        sys.exit(f"not in the roster: {', '.join(unknown)}")
    used, report = set(), []
    for key, e in roster.items():
        if isinstance(e, str):
            roster[key] = e = {"name": "?", "aliases": [], "slack": e}
        hits = match_cave(key, e, cave)
        ids = list(dict.fromkeys(list(e.get("cave") or []) + [u for u, _, _ in hits]))
        if ids:
            e["cave"] = ids
        used |= set(ids)
        if hits and str(e.get("name") or "?") == "?":
            e["name"] = hits[0][2]
        for u, how, n in hits:
            if how != "sure":
                report.append(f"  {key:6s} {e.get('name', '')!s:26s} probable  CAVE {u} '{n}'")
        if not hits and not e.get("cave"):
            report.append(f"  {key:6s} {e.get('name', '')!s:26s} no CAVE user")
        if key in a.team:
            e["teamOL"] = True
        if key in a.not_team:
            e["teamOL"] = False
        if key in a.partly:
            e["teamOL"] = "partly"
        if key in a.on:
            e["include"] = list(dict.fromkeys(list(e.get("include") or []) + [k for k in a.include if k != key]))
    out = a.roster + ".proposed"
    with open(out, "w") as f:
        f.write("{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in roster.items())
                + "\n}\n")
    os.chmod(out, 0o600)
    n_team = sum(1 for v in roster.values() if v.get("teamOL") is True)
    n_part = sum(1 for v in roster.values() if v.get("teamOL") == "partly")
    n_not = sum(1 for v in roster.values() if v.get("teamOL") is False)
    print(f"CAVE ids on {sum(1 for v in roster.values() if v.get('cave'))} people; teamOL: {n_team} on the team, "
          f"{n_part} partly, {n_not} not, {len(roster) - n_team - n_part - n_not} not set (= not on the team)")
    if report:
        print("check these:")
        print("\n".join(report))
    rest = [f"{n} ({u})" for u, n in cave if u not in used]
    if rest:
        print(f"CAVE editors in no roster entry ({len(rest)}): " + "; ".join(rest))
    print(f"written {out} (the roster itself is unchanged): check it, then: mv {out} {a.roster}")


if __name__ == "__main__":
    main()
