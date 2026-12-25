"""The 'Cutouts' tab of the OL targets sheet (David 2026-12-01: "add the cutouts to a tab in the next sheet update.
Highlight in light green the top 4 most important cutouts and include links and short descriptions for all").
One row per synapse-annotation box, most important first, from a scripts/cutouts/refresh_boxes.py table (live counts,
today's roots, short links) and the combined registry it was made from (expected R7 counts): plain description, what
to annotate, where, counts, the cells in the box, the link, and blank annotator / status / date columns for tracking.
The tab has no root_id_orig / xyz header, so the sheet update (scan_book, seatable_sync) leaves it alone.
Writes figures/sheets/<stamp>_FAABopticlobetargets-Cutouts.xlsx (import with File > Import > Insert new sheet).
Usage: cutouts_tab.py REFRESHED.tsv REGISTRY_ALL.tsv [--top N]"""
import re
import sys

import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from faab.config import fig
from faab.partners.sheet import utc_stamp

TAB = "SynBox"  # David renamed the imported 'Cutouts' tab to SynCutouts (2026-12-01), then to SynBox (seen in the 2026-12-25 backup); the sheet update trims / fixes dates there
GREEN = "FFD9EAD3"  # Google Sheets 'light green 3'
SIDE = {"R": "right", "L": "left"}
NEUROPIL = {"ME": "medulla", "LA": "lamina", "LO": "lobula", "LOP": "lobula plate"}
MARK_R7 = "Mark every R7 presynaptic site in the box (compare with the hidden predicted-synapse layer afterwards)."
MARK_ALL = "Mark every synapse in the box (compare with the hidden predicted-synapse layer afterwards)."
COLS = [("priority", 8), ("box", 16), ("description", 70), ("what to annotate", 45), ("where", 16),
        ("center (x, y, z voxels)", 20), ("predicted synapses in the box", 14), ("of the target cells", 12),
        ("cells in the box", 70), ("link", 45), ("annotator", 14), ("status", 12), ("date", 10)]


def groups_of(terminals, cls):
    """'group 13' / 'groups 1, 2, 4' for the photoreceptors of class cls (R7 / R8 / R1-R6) listed in the box"""
    gs = list(dict.fromkeys(re.findall(rf"\b{re.escape(cls)} of group (\d+)", terminals)))
    return "" if not gs else f"group {gs[0]}" if len(gs) == 1 else f"groups {', '.join(gs)}"


def main_r7(terminals):
    """the box's main R7: its first listed R7 terminal (the target, listed first by refresh_boxes)"""
    return next((t for t in re.split(r";\s(?=\d{18} \()", terminals) if re.search(r"\bR7 of group \d+", t)), "")


def unproofread_r7(terminals):
    """the box's main R7 is still a candidate (not proofread)"""
    return "candidate" in main_r7(terminals)


def describe(x, expected):
    b, k = x.box_id, x.kind
    cls = "R1-R6" if b.startswith("R1-R6") else "R8" if b.startswith("R8") else "R7"
    g = groups_of(main_r7(x.terminals) if cls == "R7" else x.terminals, cls)
    on = f" ({g})" if g else ""
    first = (" The R7 is not proofread yet: proofread it before annotating."
             if b.startswith("R7") and unproofread_r7(x.terminals) else "")
    n = int(x.target_synapses_now or 0)
    if k == "R7 missed, typical":
        return (f"Random spot on an R7 terminal{on}, chosen without looking at the predictions. Shows what share of "
                f"R7 synapses the prediction misses overall.{first}"), MARK_R7
    if k == "R7 missed, under-predicted":
        return (f"R7 terminal{on} with only {n} predicted R7 synapse{'s' * (n != 1)} where about {expected:.0f} are "
                f"expected from its size. Likely to hold synapses the prediction missed.{first}"), MARK_R7
    if k == "R7 missed, cold":
        d = (f"R7 terminal{on} with no predicted R7 synapses where about {expected:.0f} are expected from its size. "
             f"Tests whether the prediction misses whole stretches.")
        if b == "R7-cold-R-1":
            d += " Probably on the axon just above the terminal (all of this R7's predicted synapses lie lower): low priority."
        return d + first, MARK_R7
    what = {"R1-R6": "lamina terminals of R1-R6 photoreceptors", "R8": "lamina terminal of an R8 photoreceptor",
            "R7": "R7 terminal where the most R7 synapses are predicted", "L1": "medulla terminal of an L1",
            "L2": "medulla terminal of an L2", "L3": "medulla terminal of an L3",
            "LMC": "medulla terminals of lamina monopolar cells", "T4": "T4 dendrites (inputs) in the medulla",
            "T5": "T5 dendrites (inputs) in the lobula"}.get(b.split("-")[0] if not b.startswith("R1-R6") else "R1-R6", b)
    on = on if b.startswith("R") else ""  # an LMC / T4 / T5 box: its photoreceptor neighbours are not the subject
    return (f"Prediction check: {what}{on}. Mainly checks that the predicted synapses are real.{first}"), MARK_ALL


def main():
    a = sys.argv[1:]
    top = int(a[a.index("--top") + 1]) if "--top" in a else 4
    T = pd.read_csv(a[0], sep="\t", dtype=str).fillna("")
    Rg = pd.read_csv(a[1], sep="\t", dtype=str).fillna("").set_index("box_id")
    exp = pd.to_numeric(Rg.get("expected_r7_outputs", pd.Series(dtype=str)), errors="coerce")
    T = T.assign(p=T.priority.astype(int)).sort_values("p")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = TAB
    ws.cell(1, 1).value = (f">>> Synapse-annotation cutouts: {len(T)} boxes of 125 x 125 x 50 voxels (2 x 2 x 2.25 um), "
                           f"most important first; the top {top} in light green. Counts are predicted synapses "
                           f"(live, {utc_stamp()[:8]}); links open the box with its cells (predicted synapses hidden).")
    ws.cell(1, 1).font = Font(bold=True)
    hdr = 3
    for j, (name, w) in enumerate(COLS, 1):
        c = ws.cell(hdr, j)
        c.value, c.font = name, Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[get_column_letter(j)].width = w
    for i, x in enumerate(T.itertuples(index=False)):
        r = hdr + 1 + i
        desc, mark = describe(x, float(exp.get(x.box_id, float("nan"))) if x.box_id in exp.index else float("nan"))
        vals = [int(x.priority), x.box_id, desc, mark, f"{SIDE.get(x.side, x.side)} {NEUROPIL.get(x.neuropil, x.neuropil)}",
                x.center_xyz, int(x.n_synapses_now), int(x.target_synapses_now or 0), x.terminals, x.link, "", "", ""]
        for j, v in enumerate(vals, 1):
            c = ws.cell(r, j)
            c.value = v
            c.alignment = Alignment(wrap_text=j in (3, 4, 9), vertical="top")
            if j == 10 and v:
                c.hyperlink = v
                c.font = Font(color="FF1155CC", underline="single")
            if i < top:
                c.fill = PatternFill("solid", fgColor=GREEN)
    ws.freeze_panes = ws.cell(hdr + 1, 3)
    out = fig(f"{utc_stamp()}_FAABopticlobetargets-{TAB}.xlsx")
    wb.save(out)
    print(f"{len(T)} boxes, top {top} highlighted: " + ", ".join(T.box_id.head(top)))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
