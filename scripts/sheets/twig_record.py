"""Which cells have been through twig capture, by the record? The CAVE table twig_capture_decisions has one row per
human decision on a candidate twig (tags merge / no_merge / unsure / ...; pt = a point on the NEURON; tag2 holds
src=<root at run time>_<time>, the run). A cell counts as run when it was the SUBJECT of a run (it holds most of that
run's decisions); a run also leaves one or two decisions on neighboring cells, which do not count. The table begins
2026-10-06, so it says nothing about earlier use. The pace of merges is NOT a test: fast hand merging looks the same.

For a sheet backup (BOOK.xlsx):
  TwigSub tab   every listed cell: decisions (accepted / rejected / unsure), first and last day, against its status
  every tab     cells whose status is twigs_reviewed: do they have a record?
Read-only CAVE: one table query, one get_roots for the decisions' points; the sheet's root_id_curr values are taken as
today's roots when is_latest_roots says so, else get_latest_roots (15 s apart; at most MAX_STALE cells, the rest are
reported as 'root changed, not looked up').
For the SeaTable copy (--seatable SEATABLE.tsv): every cell against the record (its supervoxel -> today's root, 10,000
per get_roots call, 15 s apart), and two lists for the optic-lobe team's cells in tmp.
Usage: twig_record.py BOOK.xlsx  -> figures/misc/<stamp>_twig_record.tsv
       twig_record.py --seatable SEATABLE.tsv -> tmp/<stamp>_twig_run_not_twigs_reviewed.tsv, _twigs_reviewed_never_run.tsv"""
import os
import re
import sys
import time

import numpy as np
import openpyxl
import pandas as pd

from faab.clients.cave import client as cave_client
from faab.config import TMP, fig
from faab.partners.sheet import cell_text as s, scan_book, utc_stamp

ID = re.compile(r"\d{18}")
MAX_STALE = 40


def decision_stats(c, D):
    """per cell (today's root): decisions, own decisions and runs it was the subject of, verdict counts, first / last
    day. Adds 'cell', 'src' and 'own' to D. One get_roots call."""
    D["cell"] = np.asarray(c.chunkedgraph.get_roots(D.pt_supervoxel_id.astype(np.int64).to_numpy())).astype(np.int64)
    # which cell was each run FOR? tag2 carries src=<root at run time>_<time>, the run's result file; a run's decisions
    # sit mostly on its own cell (median 94%) and a few on neighbors, so the subject = the cell with most of them
    D["src"] = D.tag2.astype(str).str.extract(r"src=([^;]+)")[0].fillna("")
    top = D.groupby("src").cell.agg(lambda v: v.value_counts().index[0])
    D["own"] = D.cell == D.src.map(top)
    g = D.groupby("cell")
    return pd.DataFrame({"decisions": g.size(), "own": g.own.sum().astype(int), "runs": D[D.own].groupby("cell").src.nunique(),
                         "accepted": g.tag.apply(lambda v: int((v.astype(str) == "merge").sum())),
                         "rejected": g.tag.apply(lambda v: int((v.astype(str) == "no_merge").sum())),
                         "unsure": g.tag.apply(lambda v: int((v.astype(str) == "unsure").sum())),
                         "first": g.created.min().dt.strftime("%Y-%m-%d"), "last": g.created.max().dt.strftime("%Y-%m-%d")})


OL_TEAM = ("ol_intrinsic", "ol_sensory", "visual_projection", "visual_centrifugal")


def seatable(path):
    """every SeaTable cell against the record; two lists for the optic-lobe team's cells go to tmp (they hold
    proofreader initials, which are never printed): run subjects not marked twigs_reviewed, and twigs_reviewed
    cells that were never the subject of a run"""
    S = pd.read_csv(path, sep="\t", dtype=str, low_memory=False).fillna("")
    S = S[S.supervoxel_id.str.fullmatch(r"\d+")].copy()
    c = cave_client()
    D = c.materialize.query_table("twig_capture_decisions", limit=500000)
    D["created"] = pd.to_datetime(D.created, utc=True)
    time.sleep(15)
    stat = decision_stats(c, D)
    sv = S.supervoxel_id.astype(np.int64).to_numpy()
    now = np.zeros(len(sv), dtype=np.int64)
    for i in range(0, len(sv), 10000):
        time.sleep(15)
        now[i:i + 10000] = np.asarray(c.chunkedgraph.get_roots(sv[i:i + 10000])).astype(np.int64)
    S["root_today"] = now
    S = S.drop_duplicates("root_today").join(stat[["decisions", "own", "runs", "first", "last"]], on="root_today")
    for k in ("decisions", "own", "runs"):
        S[k] = S[k].fillna(0).astype(int)
    S["record"] = np.where(S.runs > 0, "twig capture run", np.where(S.decisions > 0, "decisions from other cells' runs only", "no twig capture record"))
    pd.set_option("display.width", 250)
    print(f"decisions {len(D):,}, runs {D.src.nunique():,}, {D.created.min():%Y-%m-%d} to {D.created.max():%Y-%m-%d %H:%M} UTC; SeaTable cells {len(S):,}")
    ct = pd.crosstab(S.status.replace("", "(blank)"), S.record, margins=True)
    print("\nSeaTable cells by status and record (statuses with a run):")
    print(ct[ct.get("twig capture run", 0) > 0].to_string())
    ol = S[S.superclass.isin(OL_TEAM)]
    r = ol[ol.runs > 0]
    print("\noptic-lobe-team cells that were the subject of a run, by subclass and status:")
    print(pd.crosstab([r.superclass, r.subclass], r.status.replace("", "(blank)")).to_string())
    cols = ["serial_id", "root_today", "superclass", "class", "subclass", "type", "status", "proofreader", "runs", "own", "first", "last"]
    a = r[~r.status.str.contains("twigs_reviewed")].sort_values(["superclass", "subclass", "status", "own"], ascending=[True, True, True, False])
    b = ol[(ol.runs == 0) & ol.status.str.contains("twigs_reviewed")]
    st = utc_stamp()
    pa, pb = os.path.join(TMP, f"{st}_twig_run_not_twigs_reviewed.tsv"), os.path.join(TMP, f"{st}_twigs_reviewed_never_run.tsv")
    a[cols].to_csv(pa, sep="\t", index=False)
    b[cols].to_csv(pb, sep="\t", index=False)
    print(f"\nsubject of a run, status not twigs_reviewed: {len(a)} (own decisions >= 10: {int((a.own >= 10).sum())}, 5-9: {int(a.own.between(5, 9).sum())}, 1-4: {int((a.own < 5).sum())}) -> {pa}")
    print(f"status twigs_reviewed, never the subject of a run: {len(b)} -> {pb}")
    for x in b.itertuples():
        print(f"    {x.root_today}: {x.decisions} decisions")


def main():
    if sys.argv[1] == "--seatable":
        return seatable(sys.argv[2])
    book = sys.argv[1]
    wb = openpyxl.load_workbook(book)
    rows = []
    ws = wb["TwigSub"]
    for r in ws.iter_rows(min_row=4, values_only=True):
        a, b = s(r[0]), s(r[1]) if len(r) > 1 else ""
        if ID.fullmatch(a) or ID.fullmatch(b):
            rows.append(dict(tab="TwigSub", root=b if ID.fullmatch(b) else a, listed_as=a, status=s(r[2]) if len(r) > 2 else "", proofreader=""))
    for x in scan_book(wb):
        v = x["values"]
        st = s(v.get("status"))
        r0 = s(v.get("root_id_curr")) or s(v.get("root_id_orig"))
        if ID.fullmatch(r0) and "twigs_reviewed" in st.lower():
            rows.append(dict(tab=x["tab"], root=r0, listed_as="", status=st, proofreader=s(v.get("proofreader"))))
    R = pd.DataFrame(rows)
    c = cave_client()
    D = c.materialize.query_table("twig_capture_decisions", limit=500000)
    D["created"] = pd.to_datetime(D.created, utc=True)
    time.sleep(5)
    roots = sorted({int(r) for r in R.root})
    ok = dict(zip(roots, np.asarray(c.chunkedgraph.is_latest_roots(roots)).astype(bool)))
    now, stale = {}, [r for r in roots if not ok[r]]
    for r in roots:
        now[r] = (r,) if ok[r] else None
    for r in stale[:MAX_STALE]:
        time.sleep(15)
        now[r] = tuple(int(x) for x in np.atleast_1d(c.chunkedgraph.get_latest_roots(r)))
    time.sleep(15)
    stat = decision_stats(c, D)
    out = []
    for x in R.itertuples():
        k = now[int(x.root)]
        if k is None:
            out.append(dict(record="root changed, not looked up", decisions=0, accepted=0, rejected=0, unsure=0, first="", last=""))
            continue
        hit = stat.reindex([i for i in k if i in stat.index])
        if len(hit):
            # run = the cell was the subject of at least one run; otherwise its rows are strays of neighbors' runs
            out.append(dict(record="twig capture run" if hit.runs.fillna(0).sum() > 0 else "decisions from other cells' runs only", decisions=int(hit.decisions.sum()), accepted=int(hit.accepted.sum()), rejected=int(hit.rejected.sum()),
                            unsure=int(hit.unsure.sum()), first=hit["first"].min(), last=hit["last"].max()))
        else:
            out.append(dict(record="no twig capture record", decisions=0, accepted=0, rejected=0, unsure=0, first="", last=""))
    R = pd.concat([R, pd.DataFrame(out)], axis=1)
    path = fig(f"{utc_stamp()}_twig_record.tsv")
    R.to_csv(path, sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(f"decisions {len(D):,} on {D.cell.nunique():,} cells, {D.created.min():%Y-%m-%d} to {D.created.max():%Y-%m-%d %H:%M} UTC; sheet roots changed since the backup {len(stale)}")
    T = R[R.tab == "TwigSub"].drop_duplicates("root")
    print(f"\nTwigSub list: {len(T)} cells; by status and record:")
    print(pd.crosstab(T.status.replace("", "(blank)"), T.record, margins=True).to_string())
    run = T[T.record == "twig capture run"]
    print(f"  cells with a record: decisions per cell median {run.decisions.median():.0f} (accepted {run.accepted.median():.0f}); last decision day: "
          + ", ".join(f"{d} {n}" for d, n in run["last"].value_counts().sort_index().tail(8).items()))
    V = R[R.tab != "TwigSub"].drop_duplicates(["tab", "root"])
    print(f"\ncells with status twigs_reviewed on the other tabs: {len(V)}; by tab and record:")
    print(pd.crosstab(V.tab, V.record, margins=True).to_string())
    no = V[V.record != "twig capture run"]
    print(f"  twigs_reviewed without a run on record ({len(no)}): by proofreader {no.proofreader.replace('', '(blank)').value_counts().to_dict()}")
    for x in no.itertuples():
        print(f"    {x.tab} {x.root}: {x.record}, {x.decisions} decisions")
    cand = T[(T.record == "twig capture run") & ~T.status.str.contains("twigs_reviewed")]
    print(f"\nTwigSub cells with a run on record whose status is not twigs_reviewed ({len(cand)}):")
    for x in cand.itertuples():
        print(f"    {x.root}: status {x.status or '(blank)'}; {x.decisions} decisions ({x.accepted} accepted), {x.first} to {x.last}")
    print("written", path)


if __name__ == "__main__":
    main()
