"""The OL targets sheet's people as initials (David 2026-12-05: "switch the OL targets sheet to using specific initials
... and making sure (with additional checks) that they are used/enforced"; "create a new sheet tab for 'Users' ... that
shows which initials go with which users").

The roster is people.json, keyed by each person's SeaTable initials: {"ND": {"name": full name, "aliases": [other
spellings], "slack": member id, "cave": [CAVE user ids], "teamOL": bool}}. It holds names and ids, so it is NOT in this
repository: ~/.config/faab-ol-bot/people.json (or the path in FAAB_OL_BOT_PEOPLE), the same file the bot uses.

A name on the sheet resolves to a person when it is (case, dots, extra spaces ignored) their initials, full name, or an
alias, or a 'First L.'-style spelling whose initials (first + last word) are theirs AND whose first word is their first
name ('Nandita Dx' -> ND; 'Nadia Diaz' does not become ND). Anything else is unknown and left as written.
"""
import json
import os
import re

ROSTER = os.path.expanduser("~/.config/faab-ol-bot/people.json")
SPLIT = re.compile(r"\s*[;,/&]\s*|\s+and\s+")
WORD = re.compile(r"[A-Za-zÀ-ÿ]+")
USERS_TAB = "Users"
USERS_NOTE = ("People on this sheet. In the proofreader and checker columns, write each person as their initials "
              "(the sheet update converts other spellings it knows). OL team = works on the optic-lobe targets; "
              "the others appear because SeaTable lists them.")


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


def resolver(roster):
    """name -> initials (a roster key) or None"""
    exact, first = {}, {}
    for key, e in roster.items():
        for x in [key, e.get("name", "")] + list(e.get("aliases") or []):
            if x and x != "?":
                exact[_norm(x)] = key
        for x in [e.get("name", "")] + list(e.get("aliases") or []):
            w = WORD.findall(x or "")
            if len(w) >= 2 and x != "?":
                first.setdefault(key, set()).add(w[0].lower())

    def resolve(name):
        n = _norm(name)
        if not n:
            return None
        if n in exact:
            return exact[n]
        w = WORD.findall(name)
        if len(w) >= 2:
            key = _initials(name)
            if key in roster and w[0].lower() in first.get(key, ()):
                return key
        return None
    return resolve


def to_initials(text, resolve):
    """('ND; KT', [unknown names]) for a proofreader / checker cell: each name as its initials, once each, in order;
    unknown names kept as written"""
    out, unknown = [], []
    for tok in (t.strip() for t in SPLIT.split(str(text or ""))):
        if not tok:
            continue
        key = resolve(tok)
        if key is None:
            unknown.append(tok)
        val = key or tok
        if val not in out:
            out.append(val)
    return "; ".join(out), unknown


def write_users_tab(wb, roster):
    """make the Users tab match the roster (a note line, a header, one row per person); created at the end when
    missing; left alone when it already matches. True when it was created or changed"""
    from openpyxl.styles import Font
    want = [[USERS_NOTE], ["initials", "name", "OL team"]] + [list(r) for r in users_rows(roster)]
    ws = wb[USERS_TAB] if USERS_TAB in wb.sheetnames else None
    if ws is not None:
        have = [[("" if v is None else str(v).strip()) for v in row] for row in ws.iter_rows(values_only=True)]
        while have and not any(have[-1]):  # Google Sheets pads tabs with empty rows
            have.pop()
        have = [r[:len(w)] + [""] * (len(w) - len(r[:len(w)])) for r, w in zip(have, want)] + have[len(want):]
        if have == want:
            return False
        wb.remove(ws)
    ws = wb.create_sheet(USERS_TAB)
    for row in want:
        ws.append(row)
    ws["A1"].font = Font(italic=True)
    for c in ws[2]:
        c.font = Font(bold=True)
    ws.freeze_panes = "A3"
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width, ws.column_dimensions["C"].width = 10, 30, 10
    return True


def users_rows(roster):
    """the Users tab's rows: (initials, full name, 'yes' / 'no' for the OL team); the OL team first, then the others,
    each by name"""
    rows = [(k, (e.get("name") if e.get("name") not in (None, "", "?") else ""), "yes" if e.get("teamOL") is True else "no")
            for k, e in roster.items()]
    return sorted(rows, key=lambda r: (r[2] != "yes", r[1].lower() or r[0].lower()))
