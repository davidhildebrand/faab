"""Slides for the update deck: the fly motion circuit beside the Aedes circuit as our data shows it (David 2026-12-30:
"make a schematic of the fly circuit and the current state of the Aedes circuit from our data showing what is similar
and what is different").

The text is the STATE OF 2026-12-30 (run figures/motion/20261230; input groups of scratch/t4t5/input_types.py, the
column test input_column_tests.py, the skeleton test input_nblast_tests.py, fly numbers from the same code on the
male optic lobe). It is written by hand: update STATE and the lanes when the picture changes.

usage:  circuit_slides.py OUT_DIR      writes OUT_DIR/project/slides/circuitON.html, circuitOFF.html, circuitSame.html
                                       and OUT_DIR/circuit.css (the rules to append to project/deck.css)
biweekly_update.py deck adds the same slides after the 'what feeds the T5 cells' slide.
"""
import html
import os
import sys

STATE = "30 December 2026"
SAME, DIFF, OPEN, REF = "same", "diff", "open", "ref"
DOT = {SAME: "#0072B2", DIFF: "#E69F00", OPEN: "#8A909C"}

CSS = """
.circ h2 { margin: 0 0 28px 0; }
.halves { display: flex; gap: 64px; align-items: flex-start; margin: 0 0 4px 0; }
.sp { width: 800px; }
.sp h3 { margin: 0 0 14px 0; }
.lane { display: flex; gap: 12px; align-items: stretch; margin: 0 0 12px 0; }
.lam, .inp, .part { background: #FFFFFF; border-radius: 10px; padding: 14px 16px; box-sizing: border-box; border-left: 8px solid #1F2430; }
.lam { width: 176px; }
.inp { width: 372px; }
.part { width: 140px; }
.lane p { font-size: 24px; line-height: 1.25; margin: 0; }
.lane .nm { font-size: 26px; font-weight: 600; margin: 0 0 4px 0; }
.lane .go { font-size: 40px; line-height: 1; width: 32px; align-self: center; text-align: center; color: #5A6070; }
.same { border-left-color: #0072B2; }
.diff { border-left-color: #E69F00; }
.open { border-left-color: #8A909C; }
.twocol { display: flex; gap: 64px; align-items: flex-start; }
.twocol .col { width: 800px; }
.twocol li { font-size: 28px; line-height: 1.3; margin: 0 0 14px 0; }
"""

# every lane: (lamina cells feeding the input cells, state), (name, text, state), dendrite part
ON = {
    "fly": [
        (("L3", REF), ("Mi9", "One per column. Lamina cells give 22% of its input.", REF), "tips"),
        (("L1, L5", REF), ("Mi1 and Tm3", "One of each per column. Mi1 is the strongest input (35%).", REF), "middle"),
        (("L5, L1", REF), ("Mi4, C3, and CT1", "Mi4 and C3 one per column. CT1 is one wide-field cell.", REF), "base"),
    ],
    "aedes": [
        (("almost none", DIFF), ("Tips cells (269)", "Like Mi9: at the tips, two-way with T4. Unlike Mi9: a lobula branch that takes OFF-pathway input.", DIFF), "tips"),
        (("L5- and L4-shaped", DIFF), ("Main cells (778)", "Like Mi1: medulla only, one per column, strongest input. No Tm3 partner.", SAME), "middle"),
        (("not seen", OPEN), ("Base inputs", "CT1 at the base, as in the fly. No Mi4- or C3-like cell found yet.", OPEN), "base"),
    ],
}
OFF = {
    "fly": [
        (("L3", REF), ("Tm9", "One per column. Lamina cells give 28% of its input.", REF), "tips"),
        (("L2", REF), ("Tm1, Tm2, and Tm4", "One of each per column. Tm2 is the strongest, 13 synapses per T5.", REF), "middle"),
        (("through Tm cells", REF), ("CT1", "One wide-field cell at the dendrite base, two-way with T5.", REF), "base"),
    ],
    "aedes": [
        (("mostly L3-shaped", SAME), ("Tips cells (481)", "Like Tm9: Tm-shaped, own class at the tips. Probably more than one type.", SAME), "tips"),
        (("mostly L3-shaped", DIFF), ("Main cells (522)", "Like Tm1, Tm2, Tm4: Tm-shaped, the strongest input. Probably more than one type.", SAME), "middle"),
        (("not seen", OPEN), ("Base inputs", "CT1 at the base, as in the fly. Also small two-way pieces and wide cells.", OPEN), "base"),
    ],
}
SAME_LIST = [
    "Medulla cells feed T4 and Tm-shaped cells feed T5: 70 to 85% and 51 to 75% of the dendrite input.",
    "Tips, middle, and base of the dendrite get different cells, and the tips have their own class.",
    "The main T4 input is one cell per column, like Mi1.",
    "One wide-field CT1 per lobe sits at the dendrite base, two-way with T4 and T5.",
    "Four T4 and four T5 subtypes in about equal numbers, in four lobula plate layers.",
]
DIFF_LIST = [
    "Fewer input types so far: one main T4 class where the fly has Mi1 and Tm3. Tm-shaped cells give 3% of T4 input (fly Tm3: 15%).",
    "The T4 tips cells are Tm-shaped and two-way with T4: 1.7 synapses back per synapse given (fly Mi9: 0.14).",
    "Lamina partners differ: L5- and L4-shaped cells feed the main T4 class, and L3-shaped cells feed both T5 classes.",
    "A second, CT1-like wide-field cell in each lobe.",
    "Open: no Mi4- or C3-like base cells yet, and 43% of the dendrite input comes from pieces under 10 synapses.",
]


def esc(t):
    return html.escape(str(t), quote=True)


def dot(state):
    return f'<span style="color:{DOT[state]}">&#9679;</span> '


def lane(row):
    (lam, s1), (name, text, s2), part = row
    c1 = "" if s1 == REF else f" {s1}"
    c2 = "" if s2 == REF else f" {s2}"
    return (f'<div class="lane"><div class="lam{c1}"><p>{esc(lam)}</p></div><p class="go">&#8594;</p>'
            f'<div class="inp{c2}"><p class="nm">{esc(name)}</p><p>{esc(text)}</p></div><p class="go">&#8594;</p>'
            f'<div class="part"><p class="nm">{esc(part)}</p></div></div>')


def pathway(sid, title, lanes, cell):
    halves = ""
    for key, head in (("fly", "Fly"), ("aedes", "Aedes, our data so far")):
        halves += f'<div class="sp">\n<h3>{head}</h3>\n' + "\n".join(lane(r) for r in lanes[key]) + "\n</div>\n"
    cap = (f'Lamina cells, the cells they feed, and where those contact the {cell} dendrite. Aedes: {dot(SAME)}as in the fly, '
           f'{dot(DIFF)}differs, {dot(OPEN)}not resolved. Aedes lamina names are shape names, from a typed list of about 150 columns. '
           f'State of {STATE}.')
    return (f'<section id="{sid}" class="circ">\n<h2>{esc(title)}</h2>\n<div class="halves">\n{halves}</div>\n'
            f'<p class="small">{cap}</p>\n</section>')


def summary(sid="circuitSame"):
    def col(head, items, state):
        return (f'<div class="col">\n<h3>{dot(state)}{head}</h3>\n<ul>\n' + "\n".join(f"<li>{esc(t)}</li>" for t in items) + "\n</ul>\n</div>\n")
    return (f'<section id="{sid}" class="circ">\n<h2>Fly and Aedes: same and different so far</h2>\n<div class="twocol">\n'
            + col("The same", SAME_LIST, SAME) + col("Different, or still open", DIFF_LIST, DIFF)
            + f'</div>\n<p class="small">Fly numbers come from the male optic lobe, measured with the same code. State of {STATE}.</p>\n</section>')


def slides():
    """ordered {slide id: section html}"""
    return {"circuitON": pathway("circuitON", "ON pathway into T4: fly and Aedes", ON, "T4"),
            "circuitOFF": pathway("circuitOFF", "OFF pathway into T5: fly and Aedes", OFF, "T5"),
            "circuitSame": summary()}


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(os.path.join(out, "project", "slides"), exist_ok=True)
    for k, v in slides().items():
        open(os.path.join(out, "project", "slides", f"{k}.html"), "w").write(v + "\n")
    open(os.path.join(out, "circuit.css"), "w").write(CSS.strip() + "\n")
    print(f"written {len(slides())} slides and circuit.css in {out}")
