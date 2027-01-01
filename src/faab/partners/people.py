"""The OL targets sheet's people as initials (David 2026-12-05: "switch the OL targets sheet to using specific initials
... and making sure (with additional checks) that they are used/enforced"; "create a new sheet tab for 'Users' ... that
shows which initials go with which users").

The roster is people.json, keyed by each person's SeaTable initials: {"ND": {"name": full name, "aliases": [other
spellings], "slack": member id, "cave": [CAVE user ids], "teamOL": true / "partly" / false}} ("partly", David
2026-12-06: Paul Tang is "kind of in between": the Users tab says 'partly', the bot treats him as team). It holds names and ids, so it is NOT in this
repository: ~/.config/faab-ol-bot/people.json (or the path in FAAB_OL_BOT_PEOPLE), the same file the bot uses.

A name on the sheet resolves to a person when it is (case, dots, extra spaces ignored) their initials, full name, or an
alias, or a 'First L.'-style spelling whose first word is their first name AND whose last word starts with their last
name's letter ('Nandita Dx' -> ND; 'Nadia Diaz' does not become ND). Collisions are never guessed (David 2026-12-05: "be
careful about any name->initials collisions"): a spelling two people claim, or a first name + last letter two people
share, stays as written (collisions() lists them). A trailing '?' stays on the initials ('Nafisa B.?' -> 'NB?').
Anything else is unknown and left as written.
"""
import json
import os
import re

ROSTER = os.path.expanduser("~/.config/faab-ol-bot/people.json")
SPLIT = re.compile(r"\s*[;,/&]\s*|\s+and\s+")
WORD = re.compile(r"[A-Za-zÀ-ÿ]+")
USERS_TAB = "Users"
USERS_NOTE = ("People on this sheet. In the proofreader and checker columns, write each person as their initials "
              "(the sheet update converts other spellings it knows). OL team = works on the optic-lobe targets "
              "(partly = in between); the others appear because SeaTable lists them.")


def path():
    return os.environ.get("FAAB_OL_BOT_PEOPLE", "").strip() or ROSTER


def load(p=None):
    """the roster as {initials: {...}} (the first format, "ND": "U...", becomes {"slack": ...}), or None without one"""
    p = p or path()
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return {k: (v if isinstance(v, dict) else {"name": "?", "aliases": [], "slack": v}) for k, v in d.items()}


def _norm(x):
    return " ".join(re.sub(r"[.\s]+", " ", str(x)).lower().split())


def _initials(name):
    w = WORD.findall(name)
    return (w[0][0] + w[-1][0]).upper() if len(w) >= 2 else name.strip().upper()


def _indexes(roster):
    """({normalized spelling: {keys}}, {(first word, last word's letter): {keys}}) over everyone's initials, full
    name, and aliases"""
    exact, first = {}, {}
    for key, e in roster.items():
        for x in [key, e.get("name", "")] + list(e.get("aliases") or []):
            if x and x != "?":
                exact.setdefault(_norm(x), set()).add(key)
        for x in [e.get("name", "")] + list(e.get("aliases") or []):
            w = WORD.findall(x or "")
            if len(w) >= 2 and x != "?":
                first.setdefault((w[0].lower(), w[-1][0].lower()), set()).add(key)
    return exact, first


def collisions(roster):
    """the roster's ambiguities, as plain lines: a spelling two people claim (never converted), a first name + last
    letter two people share (a 'First L.' spelling of it is never converted)"""
    exact, first = _indexes(roster)
    return ([f"'{k}' is claimed by {', '.join(sorted(v))}" for k, v in sorted(exact.items()) if len(v) > 1]
            + [f"'{f.title()} {l.upper()}.' could be {', '.join(sorted(v))}" for (f, l), v in sorted(first.items())
               if len(v) > 1])


def resolver(roster):
    """name -> initials (a roster key) or None; ambiguous spellings -> None"""
    exact, first = _indexes(roster)

    def resolve(name):
        n = _norm(name)
        if not n:
            return None
        if n in exact:
            keys = exact[n]
            return next(iter(keys)) if len(keys) == 1 else None
        w = WORD.findall(name)
        if len(w) >= 2:
            keys = first.get((w[0].lower(), w[-1][0].lower()), set())
            return next(iter(keys)) if len(keys) == 1 else None
        return None
    return resolve


def to_initials(text, resolve):
    """('ND; KT', [unknown names]) for a proofreader / checker cell: each name as its initials, once each, in order;
    a trailing '?' kept ('NB?'); unknown names kept as written"""
    out, unknown = [], []
    for tok in (t.strip() for t in SPLIT.split(str(text or ""))):
        if not tok:
            continue
        base, q = re.fullmatch(r"(.*?)\s*(\?*)", tok).groups()
        key = resolve(base) if base else None
        if key is None:
            unknown.append(tok)
        val = key + q if key else tok
        if val not in out:
            out.append(val)
    return "; ".join(out), unknown


def write_users_tab(wb, roster):
    """make the Users tab match the roster (a note line, a header, one row per person); created at the end when
    missing; left alone when it already matches. True when it was created or changed"""
    from openpyxl.styles import Font
    want = [[USERS_NOTE], ["initials", "name", "OL team"]] + [list(r) for r in users_rows(roster)]
    ws = wb[USERS_TAB] if USERS_TAB in wb.sheetnames else None
    lead = 0  # empty rows a person put above the note line stay (2026-12-31: the live tab has one)
    if ws is not None:
        have = [[("" if v is None else str(v).strip()) for v in row] for row in ws.iter_rows(values_only=True)]
        while have and not any(have[-1]):  # Google Sheets pads tabs with empty rows
            have.pop()
        while have and not any(have[0]):
            have.pop(0)
            lead += 1
        have = [r[:len(w)] + [""] * (len(w) - len(r[:len(w)])) for r, w in zip(have, want)] + have[len(want):]
        if have == want:
            return False
        wb.remove(ws)
    ws = wb.create_sheet(USERS_TAB)
    for _ in range(lead):
        ws.append([None])
    for row in want:
        ws.append(row)
    ws.cell(1 + lead, 1).font = Font(italic=True)
    for c in ws[2 + lead]:
        c.font = Font(bold=True)
    ws.freeze_panes = f"A{3 + lead}"
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width, ws.column_dimensions["C"].width = 10, 30, 10
    return True


def team_label(e):
    """'yes' (teamOL true), 'partly' (teamOL "partly"), or 'no' (false or not set)"""
    v = e.get("teamOL")
    return "yes" if v is True else ("partly" if str(v).strip().lower() == "partly" else "no")


def on_team(e):
    """tagged and answered by the bot: the OL team, and the people who are partly on it"""
    return team_label(e) in ("yes", "partly")


def users_rows(roster):
    """the Users tab's rows: (initials, full name, 'yes' / 'partly' / 'no' for the OL team); the OL team first, then
    'partly', then the others, each by name"""
    rows = [(k, (e.get("name") if e.get("name") not in (None, "", "?") else ""), team_label(e)) for k, e in roster.items()]
    order = {"yes": 0, "partly": 1, "no": 2}
    return sorted(rows, key=lambda r: (order[r[2]], r[1].lower() or r[0].lower()))
