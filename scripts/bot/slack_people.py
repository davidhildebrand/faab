"""Fill in the Slack member ids of people.json from Slack's member list, instead of copying each from a profile (David
2026-12-04: "It's a lot of users"). Read-only, nothing is sent to anyone, about one call a second: users.list (this
workspace; bot scope users:read) and, for the bot's channel (FAAB_OL_BOT_CHANNEL), conversations.members + users.info
for the members from other organizations (Slack Connect; bot scope channels:read). Each roster entry (people.json, keyed by SeaTable initials:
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


SCOPE_HINT = {"users.list": "users:read", "users.info": "users:read",
              "conversations.members": "channels:read (a public channel; groups:read for a private one)"}


def slack_get(method, params):
    """one read-only Slack Web API call (GET) with the bot token; stops with a hint on a missing scope"""
    import requests
    r = requests.get(f"https://slack.com/api/{method}", params=params, timeout=30,
                     headers={"Authorization": f"Bearer {os.environ['SLACK_BOT_TOKEN']}"})
    d = r.json()
    if not d.get("ok"):
        sys.exit(f"Slack {method} failed: {d.get('error')}"
                 + (f" (add the bot scope {SCOPE_HINT.get(method, '?')} to the Slack app and reinstall it)"
                    if d.get("error") == "missing_scope" else ""))
    return d


def person(m):
    """an active human member as {'id', 'real', 'display'}, else None"""
    if not m or m.get("deleted") or m.get("is_bot") or m.get("id") == "USLACKBOT":
        return None
    p = m.get("profile") or {}
    return {"id": m["id"], "real": p.get("real_name") or m.get("real_name") or "", "display": p.get("display_name") or ""}


def paged(get, method, params, key):
    out, cursor = [], None
    while True:
        d = get(method, {**params, "limit": 200, **({"cursor": cursor} if cursor else {})})
        out += d.get(key, [])
        cursor = (d.get("response_metadata") or {}).get("next_cursor")
        if not cursor:
            return out
        time.sleep(1.0)


def members(get=None, channel=None):
    """every active human member of this workspace (users.list), plus, with `channel`, every member of that channel
    from OTHER organizations (2026-12-05: #aedes-optic-lobe is shared with other organizations through Slack Connect,
    and their people are not in users.list): conversations.members, then users.info for each id not in the
    workspace, about one call a second. Returns ([{'id', 'real', 'display'}], number from other organizations)"""
    get = get or slack_get
    out = [p for p in map(person, paged(get, "users.list", {}, "members")) if p]
    if not channel:
        return out, 0
    have = {p["id"] for p in out}
    n_other = 0
    for uid in paged(get, "conversations.members", {"channel": channel}, "members"):
        if uid in have:
            continue
        time.sleep(0.7)
        p = person(get("users.info", {"user": uid}).get("user"))
        if p:
            out.append(p)
            have.add(uid)
            n_other += 1
    return out, n_other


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
    channel = os.environ.get("FAAB_OL_BOT_CHANNEL", "").strip()
    ms, n_other = members(get, channel or None)
    print(f"{len(ms) - n_other} active members in this workspace"
          + (f" + {n_other} from other organizations in the bot's channel" if channel else
             " (no FAAB_OL_BOT_CHANNEL: members from other organizations not read)")
          + f"; {len(roster)} people in {roster_path}")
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
