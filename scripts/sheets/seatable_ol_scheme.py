"""Dry run of an annotation scheme for the optic lobe rows of SeaTable (David 2026-12-27: "We need a better OL
SeaTable annotation strategy for clearly describing cell classes, types, on-off pathways, etc. Please recommend some
new schemes using the available columns and factoring in what AL groups and CX groups have done").

Nothing is written to SeaTable (we never edit it): this reads a local SeaTable copy and writes a table of proposed
values per row, for the annotators to review.

Each optic lobe row (superclass ol_* / visual_*) is first read into parts, wherever its labels sit today:
  family       LMC, OLSN, Mi, Tm, T, CT, C, Sm, Dm, Pm, Li, LPi, LC, LT, MeTu, MeVP, MeVC, LPT, Lawf, ...
  type family  L1..L5, T4, T5, MeTu4, outer / inner (photoreceptors), ...
  type         the finest name (T4d, R7, LT51, ...)
  doubt        a '?' or '-like' on any label -> '_tbc' (the suffix the AL and CX rows already use)
  pathway      ON / OFF / ON_OFF, only where it is not in question (T4 = ON, T5 = OFF, CT1 = ON_OFF)
  span         which optic neuropils hold >= 10% of the cell's synapses (from a neuropil scan, when its root is in it)
then laid out as scheme A (the AL way: family, then type):
  class = family, always filled (span code such as MELO, or <neuropil>VPN / <neuropil>VCN, where no family is known)
  subclass = type family (what the Spelunker label shows after the class)
  subsubclass = pathway, or a provisional cluster code already there (metu_c09)
  type = finest name; flywire_type = the fly counterpart where the name is a fly name; neuropils = list
Scheme B (the CX way) is written next to it: class = span, subclass = family, subsubclass = type family.

Usage: seatable_ol_scheme.py SEATABLE.tsv [SCAN.parquet]  -> figures/sheets/<stamp>_seatable_ol_scheme_dryrun.tsv"""
import collections
import re
import sys

import pandas as pd

from faab.config import fig
from faab.partners.sheet import utc_stamp

FAMILY = {"LMC": "LMC", "OLSN": "OLSN", "Tm": "Tm", "TmY": "TmY", "Mi": "Mi", "T": "T", "LPi": "LPi", "LPT": "LPT", "Dm": "Dm", "Pm": "Pm",
          "Li": "Li", "MeVC": "MeVC", "MeVP": "MeVP", "LOVPN": "LOVPN", "Lawf": "Lawf", "MeTu": "MeTu", "LC": "LC", "OLMB": "OLMB",
          "OLMB+": "OLMB+", "MBOL": "MBOL", "MELA": None, "LOME": None, "MELO": None, "ME": None, "MeMe": None}
DROP = {"visual", "bilateral", ""}          # words that name no family or type
PATH = {"T4": "ON", "T5": "OFF", "CT1": "ON_OFF"}
FLY = re.compile(r"^(L[1-5]|R[78]|T4[a-d]?|T5[a-d]?|CT1|H1|LT\d+|Pm\d+|C[23]|Mi\d+|Tm\d+|MeVPOL1|MeTu4?|OA-AL2i1)$")


def parse(row):
    """(family, type_family, type, doubt, cluster, leftovers) from the four label columns"""
    fam = tf = typ = clu = None
    doubt, left = False, []
    for col in ("class", "subclass", "subsubclass", "type"):
        v = row[col].strip()
        if v.lower() in DROP:
            continue
        if "?" in v or v.endswith("-like"):
            doubt = True
        b = v.rstrip("?")
        b = b[:-5] if b.endswith("-like") else b
        if col == "class" and v in FAMILY:
            fam = FAMILY[v] or fam
            continue
        if re.fullmatch(r"L[1-5]", b):
            fam, tf, typ = "LMC", b, b
        elif b == "L":
            fam = "LMC"
        elif re.fullmatch(r"R\d(/R\d)?", b):
            fam, typ = "OLSN", b
        elif b.lower() in ("outer", "inner"):
            fam, tf = "OLSN", b.lower()
        elif re.fullmatch(r"T[45][a-d]?", b):
            fam, tf = "T", b[:2]
            typ = b if len(b) == 3 else typ
        elif b == "CT1":
            fam, tf, typ = "CT", "CT1", "CT1"
        elif re.fullmatch(r"C2/C3|C[23]", b):
            fam, typ = "C", b
        elif b in ("Mi", "Tm", "TmY", "Dm", "Pm", "Li", "LPi", "LC", "T"):
            fam = fam or b
        elif b == "sm":
            fam = "Sm"
        elif re.fullmatch(r"Pm\d+", b):
            fam, tf, typ = "Pm", b, b
        elif b in ("MeTu", "MeTu4"):
            fam, tf = "MeTu", (b if b != "MeTu" else tf)
        elif re.fullmatch(r"metu_c\d+", b):
            clu = b
        elif re.fullmatch(r"LT\d+", b):
            fam, tf, typ = "LT", b, b
        elif b in ("H1", "Nod"):
            fam, tf = "LPT", b
            typ = b if b == "H1" else typ
        elif b in ("MeVP", "MeVPMe", "MeVPOL1"):
            fam = "MeVP"
            tf, typ = (b, b) if b != "MeVP" else (tf, typ)
        elif b in ("LPT", "BI_LPT"):
            fam = "LPT"
        elif b in FAMILY and FAMILY[b]:
            fam = fam or FAMILY[b]
        else:
            left.append(f"{col}={v}")
    return fam, tf, typ, doubt, clu, left


def span(r):
    """optic neuropils with >= 10% of the cell's synapses, in order LA ME LO LOP (None when the cell is not in the scan)"""
    tot = sum(r[f"{d}_{n}_{s}"] for d in ("in", "out") for n in ("LA", "ME", "LO", "LOP") for s in ("R", "L"))
    if tot < 30:
        return None
    keep = [n for n in ("LA", "ME", "LO", "LOP") if sum(r[f"{d}_{n}_{s}"] for d in ("in", "out") for s in ("R", "L")) >= 0.10 * tot]
    return keep or None


def main():
    T = pd.read_csv(sys.argv[1], sep="\t", dtype=str).fillna("")
    G = T[T.superclass.str.match(r"(ol_|visual_)")].copy()
    scan = None
    if len(sys.argv) > 2:
        scan = pd.read_parquet(sys.argv[2]).set_index("root")
        print(f"neuropil scan: checkpoint {scan.checkpoint.iloc[0]}, {len(scan):,} cells")
    rows, leftovers = [], collections.Counter()
    for r in G.to_dict("records"):
        fam, tf, typ, doubt, clu, left = parse(r)
        leftovers.update(left)
        sp = None
        if scan is not None:
            for k in (r["root_now"], r["root_id"]):
                if k.isdigit() and int(k) in scan.index:
                    sp = span(scan.loc[int(k)])
                    break
        code = "".join(sp) if sp else ""
        if fam:
            cls = fam
        elif any(x.startswith("class=") for x in left):  # a class the rules do not know: kept as it is
            cls = r["class"]
        elif r["superclass"] == "visual_projection":
            cls = (sp[0] if sp else "OL") + "VPN"
        elif r["superclass"] == "visual_centrifugal":
            cls = (sp[-1] if sp else "OL") + "VCN"
        else:
            cls = code
        tbc = "_tbc" if doubt else ""
        fine = typ or tf
        a = dict(A_class=cls, A_subclass=(tf or "") + (tbc if tf and not typ else ""), A_subsubclass=PATH.get(tf or typ or "", "") or (clu or ""),
                 A_type=(typ + tbc) if typ else "", A_flywire_type=(fine if fine and FLY.match(fine) else ""), A_neuropils=str(sp) if sp else "")
        b = dict(B_class=code, B_subclass=fam or "", B_subsubclass=tf or (clu or ""), B_type=a["A_type"])
        changed = [c for c in ("class", "subclass", "subsubclass", "type") if r[c] != a[f"A_{c}"]]
        rows.append({**{k: r[k] for k in ("serial_id", "root_now", "side", "superclass", "class", "subclass", "subsubclass", "type", "status")},
                     **a, **b, "A_changes": ", ".join(changed), "not_understood": "; ".join(left)})
    D = pd.DataFrame(rows)
    out = fig(f"{utc_stamp()}_seatable_ol_scheme_dryrun.tsv")
    D.to_csv(out, sep="\t", index=False)
    n = len(D)
    print(f"optic lobe rows {n}")
    print(f"  class filled: now {int((D['class'] != '').sum())} ({100 * (D['class'] != '').mean():.0f}%) -> scheme A {int((D.A_class != '').sum())} ({100 * (D.A_class != '').mean():.0f}%), "
          f"of which a cell family {int(D.A_class.isin(set(FAMILY) | {'CT', 'C', 'Sm', 'LT'}).sum())}, a neuropil code {int((~D.A_class.isin(set(FAMILY) | {'CT', 'C', 'Sm', 'LT'}) & (D.A_class != '')).sum())}")
    print(f"  subclass says 'visual': now {int((D.subclass == 'visual').sum())} -> 0; subclass filled with a type family: {int((D.A_subclass != '').sum())}")
    print(f"  type filled: now {int((D.type != '').sum())} -> {int((D.A_type != '').sum())}; with '_tbc' {int(D.A_type.str.endswith('_tbc').sum() + D.A_subclass.str.endswith('_tbc').sum())}")
    print(f"  pathway (subsubclass): " + ", ".join(f"{k} {v}" for k, v in D.A_subsubclass[D.A_subsubclass.isin(['ON', 'OFF', 'ON_OFF'])].value_counts().items()))
    print(f"  neuropils list filled: {int((D.A_neuropils != '').sum())}; rows with any column changed: {int((D.A_changes != '').sum())}")
    print("  scheme A class values: " + ", ".join(f"{k} {v}" for k, v in D.A_class.replace("", "(blank)").value_counts().head(30).items()))
    print("  labels the rules did not understand (left for the annotators): " + ", ".join(f"{k} x{v}" for k, v in leftovers.most_common(30)))
    print("  examples (now -> scheme A):")
    seen = set()
    for r in D.itertuples():
        key = (r.superclass, r._5, r.subclass, r.subsubclass, r.type)
        if key in seen or not r.A_changes:
            continue
        seen.add(key)
        if len(seen) > 14:
            break
        print(f"    {' / '.join(x or '-' for x in key[1:])}  ->  {' / '.join(x or '-' for x in (r.A_class, r.A_subclass, r.A_subsubclass, r.A_type))}")
    print("written", out)


if __name__ == "__main__":
    main()
