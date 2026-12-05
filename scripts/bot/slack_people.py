"""Fill in the Slack member ids of people.json from Slack's member list, instead of copying each from a profile (David
2026-12-04: "It's a lot of users"). Read-only: one users.list call per 200 members (needs the bot scope users:read;
nothing is sent to anyone), at most one call a second. Each roster entry (people.json, keyed by SeaTable initials:
{"name", "aliases", "slack"}) is matched to an active, non-bot member:
  sure      the full name equals the member's real name or display name (case and accents ignored), and only one
            member has it
  probable  one member whose first name is the roster's first name and whose last name starts with the roster's last
            initial (e.g. roster 'Numa Salim' / Slack 'Numa S.'), or whose real name equals one of the aliases
  none      no member, or several (listed for you to choose)
Sure matches are filled in; probable ones too, marked in the report; an id already in the file is kept. The result is
written NEXT TO the roster as people.json.proposed (the roster itself is not changed): check it, then rename it.
Tokens from ~/.config/faab-ol-bot/env (SLACK_BOT_TOKEN), never printed.
Usage: slack_people.py [ROSTER.json]   (default ~/.config/faab-ol-bot/people.json)"""
import json
import os
import re
import sys
import time
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import faab_ol_bot as B  # noqa: E402


def norm(x):
    """'Édouard  Babo' -> 'edouard babo' (accents, case, dots, and extra spaces ignored)"""
    x = unicodedata.normalize("NFKD", str(x or "")).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[.\-_]", " ", x).lower().split())


def members(get=None):
    """every active human member: [{'id', 'real', 'display'}]; get(cursor) -> users.list answer (for tests)"""
    import requests

    def slack_get(cursor):
        r = requests.get("https://slack.com/api/users.list", timeout=30,
                         params={"limit": 200, **({"cursor": cursor} if cursor else {})},
                         headers={"Authorization": f"Bearer {os.environ['SLACK_BOT_TOKEN']}"})
        d = r.json()
        if not d.get("ok"):
            sys.exit(f"Slack users.list failed: {d.get('error')}"
                     + (" (add the bot scope users:read to the Slack app and reinstall it)"
                        if d.get("error") == "missing_scope" else ""))
        return d
    get = get or slack_get
    out, cursor = [], None
    while True:
        d = get(cursor)
        for m in d.get("members", []):
            if m.get("deleted") or m.get("is_bot") or m.get("id") == "USLACKBOT":
                continue
            p = m.get("profile") or {}
            out.append({"id": m["id"], "real": p.get("real_name") or m.get("real_name") or "",
                        "display": p.get("display_name") or ""})
        cursor = (d.get("response_metadata") or {}).get("next_cursor")
        if not cursor:
            return out
        time.sleep(1.0)


def match(entry, ms):
    """('sure' | 'probable' | 'none', member or None, note)"""
    name = entry.get("name", "")
    if name and name != "?":
        hits = [m for m in ms if norm(name) in (norm(m["real"]), norm(m["display"]))]
        if len(hits) == 1:
            return "sure", hits[0], ""
        if len(hits) > 1:
            return "none", None, "several members named " + name + ": " + ", ".join(h["id"] for h in hits)
        w = norm(name).split()
        if len(w) >= 2:
            hits = [m for m in ms if (n := norm(m["real"]).split()) and len(n) >= 2 and n[0] == w[0]
                    and n[-1][:1] == w[-1][:1]]
            if len(hits) == 1:
                return "probable", hits[0], f"first name + last initial: Slack '{hits[0]['real']}'"
    for al in entry.get("aliases") or []:
        hits = [m for m in ms if norm(al) in (norm(m["real"]), norm(m["display"]))]
        if len(hits) == 1:
            return "probable", hits[0], f"alias '{al}': Slack '{hits[0]['real']}'"
    return "none", None, "no member found" if name and name != "?" else "full name unknown"


def main(argv=None, get=None):
    argv = sys.argv[1:] if argv is None else argv
    B.load_config()
    roster_path = argv[0] if argv else os.path.join(B.CONFIG_DIR, "people.json")
    roster = json.load(open(roster_path))
    if get is None:
        B.need("SLACK_BOT_TOKEN")
    ms = members(get)
    print(f"{len(ms)} active members in Slack; {len(roster)} people in {roster_path}")
    counts, report = {"kept": 0, "sure": 0, "probable": 0, "none": 0}, []
    for key, e in roster.items():
        if isinstance(e, str):  # the first format: an id already
            counts["kept"] += 1
            continue
        if str(e.get("slack") or "").strip():
            counts["kept"] += 1
            continue
        how, m, note = match(e, ms)
        counts[how] += 1
        if m:
            e["slack"] = m["id"]
        if how != "sure":
            report.append(f"  {key:6s} {e.get('name', '')!s:28s} {how:8s} {m['id'] if m else '':12s} {note}")
    out = roster_path + ".proposed"
    with open(out, "w") as f:
        f.write("{\n" + ",\n".join(f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in roster.items())
                + "\n}\n")
    os.chmod(out, 0o600)
    print(f"filled: {counts['sure']} sure, {counts['probable']} probable; {counts['none']} not found; "
          f"{counts['kept']} already had an id")
    if report:
        print("check these (probable = filled, please confirm; none = fill in by hand or leave blank):")
        print("\n".join(report))
    print(f"written {out} (the roster itself is unchanged): check it, then: mv {out} {roster_path}")


if __name__ == "__main__":
    main()
