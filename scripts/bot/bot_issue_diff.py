"""Bot issues before vs after an update, matched by (check, cell): bot_issue_diff.py BEFORE.tsv AFTER.tsv"""
import sys
import pandas as pd

b = pd.read_csv(sys.argv[1], sep="\t", dtype=str).fillna("")
a = pd.read_csv(sys.argv[2], sep="\t", dtype=str).fillna("")
kb = set(zip(b.check, b.cell))
ka = set(zip(a.check, a.cell))
for name, keys, df in (("GONE after the update", kb - ka, b), ("NEW after the update", ka - kb, a)):
    print(f"== {name}: {len(keys)}")
    for _, r in df[[k in keys for k in zip(df.check, df.cell)]].sort_values(["check", "cell"]).iterrows():
        print(f"  {r.check}\t{r.tab}\t{r.who}\t{r.text[:150]}")
same = kb & ka
changed = []
for k in sorted(same):
    tb = sorted(b[(b.check == k[0]) & (b.cell == k[1])].text)
    ta = sorted(a[(a.check == k[0]) & (a.cell == k[1])].text)
    if tb != ta:
        changed.append((k, tb, ta))
print(f"== same issue, different text: {len(changed)}")
for k, tb, ta in changed:
    print(f"  {k[0]} {k[1]}\n     before: {' | '.join(t[:120] for t in tb)}\n     after:  {' | '.join(t[:120] for t in ta)}")
