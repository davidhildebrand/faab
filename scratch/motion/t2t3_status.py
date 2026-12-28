"""Are the T2 / T3 candidates (tmp/t2t3_home.tsv, roots of checkpoint v585) tracked or proofread already?
 today's root   through the synapse ids of the v585 optic-lobe scan in the newest local checkpoint (majority root); no CAVE
 SeaTable       newest snapshot in figures/sheets: status, labels (matched on root_now)
 sheet          every tab of the newest workbook: tab, block, status (matched on root_id_curr)
-> tmp/t2t3_status.tsv"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from faab import synsnap  # noqa: E402
from faab.config import REPO, TMP  # noqa: E402,F401

T = pd.read_csv(os.path.join(TMP, "t2t3_home_v3.tsv"), sep="\t", dtype={"root": "int64"})
cand = set(int(x) for x in T.root)
print(f"candidates {len(T)}: {T.what.value_counts().to_dict()}")

scan = os.path.join(REPO, "figures/t4t5/20261208d205634tUTC_ol_roi_scan_syn.parquet")
S = pq.read_table(scan, columns=["id", "pre_root", "post_root"]).to_pandas()
pre = S[S.pre_root.isin(cand)][["id", "pre_root"]].rename(columns={"pre_root": "old"})
post = S[S.post_root.isin(cand)][["id", "post_root"]].rename(columns={"post_root": "old"})
del S
snap = synsnap.Snapshot(log=print)
tag = snap.at("latest")
H = snap.load(tag)
print("checkpoint", tag, flush=True)
A = H["pre"]
parts = []
for side, df in (("pre", pre), ("post", post)):
    ids = np.sort(df.id.to_numpy(np.int64))
    m = np.isin(A["id"], ids)
    now = pd.DataFrame({"id": A["id"][m], "now": A[f"{side}_root"][m]})
    parts.append(df.merge(now, on="id"))  # inner merge keeps the 18-digit ids as integers
M = pd.concat(parts)
g = M.groupby(["old", "now"]).size().rename("n").reset_index()
tot = g.groupby("old").n.sum()
top = g.sort_values("n", ascending=False).drop_duplicates("old").set_index("old")
T["root_now"] = T.root.map(top.now).astype("Int64")
T["now_share"] = (T.root.map(top.n) / T.root.map(tot)).round(3)
T["n_syn_scan"] = T.root.map(tot)
T["changed"] = T.root_now != T.root
print(f"today's root found for {int(T.root_now.notna().sum())}; changed since v585 {int(T.changed.sum())}; "
      f"majority share < 0.9 for {int((T.now_share < 0.9).sum())}")
dup = T[T.root_now.duplicated(keep=False) & T.root_now.notna()]
print(f"candidates that now share a root with another candidate: {len(dup)}")

# ---- SeaTable
f = sorted(glob.glob(os.path.join(REPO, "figures/sheets/*_seatable_aedes_main.tsv")))[-1]
ST = pd.read_csv(f, sep="\t", dtype=str).fillna("")
ST = ST[ST.root_now.str.fullmatch(r"\d{15,20}") | ST.root_id.str.fullmatch(r"\d{15,20}")].copy()
ST["key"] = np.where(ST.root_now.str.fullmatch(r"\d{15,20}"), ST.root_now, ST.root_id)
st = ST.drop_duplicates("key").set_index("key")
key = T.root_now.astype(str)
old = T.root.astype(str)
hit = np.where(key.isin(st.index), key, np.where(old.isin(st.index), old, ""))
T["in_seatable"] = hit != ""
for c in ("status", "superclass", "class", "subclass", "subsubclass", "type", "notes", "has_soma"):
    T[f"st_{c}"] = [st.at[h, c] if h else "" for h in hit]
print(f"\nSeaTable ({os.path.basename(f)}): {int(T.in_seatable.sum())} of {len(T)} candidates have a row")
print("  status:", T[T.in_seatable].st_status.replace("", "(blank)").value_counts().to_dict())
lab = T[T.in_seatable].apply(lambda r: next((r[f"st_{c}"] for c in ("type", "subsubclass", "subclass", "class") if r[f"st_{c}"]), "(no label)"), axis=1)
print("  label:", lab.value_counts().to_dict())
print("  by kind:", T[T.in_seatable].what.value_counts().to_dict())

# ---- the sheet, every tab
wb = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(TMP, "*_patched_full.xlsx")))[-1]
x = pd.ExcelFile(wb)
on = {}
for tab in x.sheet_names:
    P = x.parse(tab, header=None, dtype=str).fillna("")
    hdr, n = None, 0
    for _, r in P.iterrows():
        row = r.tolist()
        if "root_id_curr" in row or ("root_id" in row and "status" in row):
            hdr = row
            continue
        if hdr is None:
            continue
        rc = hdr.index("root_id_curr") if "root_id_curr" in hdr else hdr.index("root_id")
        v = str(row[rc])
        if not re.fullmatch(r"\d{15,20}", v):
            continue
        n += 1
        stat = row[hdr.index("status")] if "status" in hdr else ""
        ann = next((row[hdr.index(c)] for c in ("annotation", "type", "cell_type") if c in hdr), "")
        on.setdefault(int(v), []).append((tab, str(row[0]), stat, ann))
    print(f"  tab {tab}: {n} rows with a root" + ("" if hdr else "  (no header row found)"))
def sheet(r):
    k = int(r.root_now) if pd.notna(r.root_now) else int(r.root)
    return on.get(k) or on.get(int(r.root)) or []


rows = [sheet(r) for r in T.itertuples()]
T["on_sheet"] = ["; ".join(sorted({f"{t} {b}".strip() for t, b, _, _ in v})) for v in rows]
T["sheet_status"] = ["; ".join(sorted({s for _, _, s, _ in v if s})) for v in rows]
T["sheet_annotation"] = ["; ".join(sorted({a for _, _, _, a in v if a})) for v in rows]
print(f"\nsheet ({os.path.basename(wb)}): {int((T.on_sheet != '').sum())} candidates are on a tab")
print("  where:", T[T.on_sheet != ""].on_sheet.value_counts().to_dict())
print("  status:", T[T.on_sheet != ""].sheet_status.replace("", "(blank)").value_counts().to_dict())

done = {"adequate", "proofread", "secondpass", "twigs_reviewed"}
T["status_any"] = [s or t for s, t in zip(T.st_status, T.sheet_status)]
T["proofread_any"] = [any(w.strip().lower() in done for w in re.split(r"[;,]", f"{a};{b}")) for a, b in zip(T.st_status, T.sheet_status)]
T["tracked"] = T.in_seatable | (T.on_sheet != "")
print(f"\ntracked anywhere {int(T.tracked.sum())} of {len(T)}; adequate / proofread {int(T.proofread_any.sum())}")
T.to_csv(os.path.join(TMP, "t2t3_status_v3.tsv"), sep="\t", index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_colwidth", 60)
show = ["root_now", "what", "dist_cols", "n_strong_main", "n_strong_t4t5_1", "changed", "st_status", "st_class", "st_subclass", "st_type",
        "on_sheet", "sheet_status", "sheet_annotation"]
print("\nTRACKED CANDIDATES:")
print(T[T.tracked].sort_values("dist_cols")[show].round(1).to_string(index=False))
sel = T[(T.dist_cols <= 3) | (T.n_strong_main >= 1)]
print(f"\nTHE SHORT LIST (within 3 columns or wired to the main pathway): {len(sel)}; tracked {int(sel.tracked.sum())}; "
      f"adequate / proofread {int(sel.proofread_any.sum())}; changed since v585 {int(sel.changed.sum())}")
print(sel.sort_values("dist_cols")[show].round(1).to_string(index=False))
for name, q in (("all candidates", T), ("short list", sel)):
    print(f"\n{name}: edited since v585 (root changed) {int(q.changed.sum())} of {len(q)}; by kind "
          f"{q.groupby('what').changed.agg(['sum', 'size']).to_dict('index')}")
