"""Sheet annotation vs SeaTable label (superclass / class / subclass / subsubclass / type), shared by the sheet sync
(scripts/sheets/seatable_sync.py) and the sheet checker (scripts/bot/faab_ol_bot.py).

Rule (David 2026-11-20/21): the sheet shows SeaTable's annotation where it exists and agrees - a blank annotation, a
short form or an older, coarser copy becomes SeaTable's label ("we want to show SeaTable annotations when they exist").
A real conflict is never overwritten (the annotators settle it: messages, the bot's 'annotation' check), and an
annotation naming a type SeaTable lacks is kept (the bot asks to add it to SeaTable).

kind(sheet, label) ->
  'same'          the same text (spaces around '/' and case ignored)
  'sheet blank'   the sheet has no annotation, SeaTable has a label
  'no label'      SeaTable has no label
  'labels differ' the cell has several SeaTable rows with different labels
  'coarser'       the sheet holds an older, coarser copy of SeaTable's label ('ol_intrinsic / LMC / visual' while
                  SeaTable now says 'ol_intrinsic / LMC / visual / L4')
  'short form'    every word of the sheet's text is part of SeaTable's label ('Mi' for 'ol_intrinsic / visual / Mi')
  'no type'       the sheet's annotation is a note, not a cell type ('not found', '?', 'fragment'): left alone, not
                  compared, not reported (David 2026-12-04)
  'finer'         the sheet names a type SeaTable lacks: SeaTable's label is generic ('Tm' vs 'ol_intrinsic /
                  visual') or the sheet names a subtype of SeaTable's class ('L2?' vs 'ol_intrinsic / LMC / visual')
  'conflict'      both name a type and they differ ('L5' vs 'ol_intrinsic / visual / Mi'), or they name different
                  superclasses ('ol_sensory' vs 'ol_intrinsic / visual', David 2026-12-04)
"""
import re

# label words that name no cell type (superclasses and the modality): a label made only of these is generic
GENERIC = {"ol_intrinsic", "visual", "ol_sensory", "olsn", "visual_projection", "visual_centrifugal", "cb_intrinsic",
           "central_tbc", "descending_neuron", "ascending_neuron", "sensory", "outer", "inner"}
# a SeaTable class and the start of its subtypes' names: a sheet annotation naming such a subtype is finer
SUBTYPES = {"lmc": r"l[1-5]", "l-like": r"l[1-5]", "tm": r"tm", "mi": r"mi", "t4": r"t4", "t5": r"t5", "dm": r"dm",
            "metu": r"metu"}
CONFLICT = "conflict"
# label words that are superclasses: a sheet annotation naming another superclass than SeaTable's disagrees with it
SUPERCLASSES = {"ol_intrinsic", "ol_sensory", "ol_bilateral", "visual_projection", "visual_centrifugal", "cb_intrinsic",
                "central_tbc", "descending_neuron", "ascending_neuron"}
# sheet annotations that are notes, not cell types (2026-12-01 backup: '?', 'not found', 'fragment', 'orphan segment')
NOTE = re.compile(r"\?*|not found|unknown|unclear|none|n/?a|tbd|(orphan )?(fragment|segment)", re.I)
SHOW_SEATABLE = {"sheet blank": "blank filled", "short form": "sheet had a short form", "coarser": "sheet had an older copy"}


def parts(x):
    return [p.strip() for p in str(x).split("/") if p.strip()]


def norm(x):
    return " / ".join(parts(x)).lower()


def word(w):
    """one label word for comparison: no spaces, no '-like' ('LO ME' = 'LOME', 'CT1' = 'CT1-like')"""
    return re.sub(r"-like$", "", w.lower().replace(" ", ""))


def label_of_mark(seatable_cell):
    """SeaTable's label from the sheet's SeaTable column ('present: <label>', 'added (AK): <label>'); '' when none"""
    m = re.match(r"\s*(?:added|present)[^:]*:\s*(.+)$", str(seatable_cell or ""), re.I)
    return m.group(1).strip() if m else ""


def kind(sheet, label):
    sheet, label = str(sheet or "").strip(), str(label or "").strip()
    if not label:
        return "no label"
    if ";" in label:
        return "labels differ"
    if not sheet:
        return "sheet blank"
    if NOTE.fullmatch(sheet):
        return "no type"
    a, l = norm(sheet), norm(label)
    if a == l:
        return "same"
    if l.startswith(a):
        return "coarser"
    lp = [p.lower() for p in parts(label)]
    words = [w.strip().rstrip("?").lower() for w in re.split(r"[;/,]", sheet) if w.strip()]
    lpw = {word(p) for p in lp}
    if all(word(w) in lpw or word(re.sub(r"-[a-z]{2,3}$", "", w)) in lpw for w in words):
        return "short form"  # also 'LO ME, CT1' for 'LOME / CT1-like' and 'L5-ND' (initials) for '.. / L5'
    sup_sheet, sup_label = {word(w) for w in words} & SUPERCLASSES, set(lp) & SUPERCLASSES
    if sup_sheet and sup_label and not sup_sheet & sup_label:
        return CONFLICT
    spec =[p for p in lp if p not in GENERIC]
    if not spec:
        return "finer"
    sub = SUBTYPES.get(spec[-1])
    if sub and all(re.match(sub, w) for w in words if w not in lp):
        return "finer"
    return CONFLICT


def fill_from_seatable(sheet, label):
    """the annotation the sync writes, or None to leave the cell alone: SeaTable's label where it agrees (SHOW_SEATABLE)"""
    return str(label).strip() if kind(sheet, label) in SHOW_SEATABLE else None
