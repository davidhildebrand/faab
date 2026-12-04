"""Rank CAVE users by estimated proofreading hours per week (David 2026-11-12, the method first used for Anish, user
10919; moved here from tmp 2026-12-04). Network-free: reads a user_activity_ops.py ops table and a cave_user_names.csv.
Sessions = runs of edits less than GAP minutes apart, a session = last - first edit + 2 min (edit time only, a lower
bound: looking without editing is not counted). Mean per week = total hours / weeks from the person's first ISO week
through the week the data ends (zero weeks included). Accounts with the same name are one person (MERGE adds known name
variants). Also: hours per active week and per week over the last 4 weeks.
Writes <stamp>_user_rank.tsv next to a stamped <stamp>_user_activity_ops.csv (else user_rank.tsv in the same folder).
Usage: user_rank.py OPS.csv NAMES.csv END_UTC [GAP_MIN]"""
import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)  # numpy 'generic' timedelta unit, one line per person

ops = pd.read_csv(sys.argv[1], usecols=["user", "timestamp"])
names = pd.read_csv(sys.argv[2]).set_index("user")["name"]
end = pd.Timestamp(sys.argv[3], tz="UTC")
gap = pd.Timedelta(minutes=float(sys.argv[4]) if len(sys.argv) > 4 else 30)
MERGE = {"Mohd Freezely Mazri": "Mohd Mazri"}

ops["t"] = pd.to_datetime(ops["timestamp"], utc=True, format="ISO8601")
ops["name"] = ops["user"].map(names).fillna(ops["user"].astype(str)).replace(MERGE)
accounts = ops.groupby("name")["user"].agg(lambda u: ", ".join(str(x) for x in sorted(set(u))))
win0 = ops["t"].min()
monday = lambda t: (t - pd.Timedelta(days=t.weekday())).normalize()
end_week = monday(end)
rows = []
for name, g in ops.groupby("name"):
    t = g["t"].sort_values().reset_index(drop=True)
    sid = (t.diff() > gap).cumsum()
    s = t.groupby(sid).agg(["min", "max"])
    s["h"] = ((s["max"] - s["min"]) + pd.Timedelta(minutes=2)).dt.total_seconds() / 3600
    s["week"] = s["min"].map(monday)
    weeks = int((end_week - monday(t.iloc[0])).days // 7) + 1
    recent = s[s["week"] > end_week - pd.Timedelta(days=28)]["h"].sum() / 4
    rows.append(dict(name=name, accounts=accounts[name], h_per_week=s["h"].sum() / weeks, total_h=s["h"].sum(),
                     weeks=weeks, active_weeks=s["week"].nunique(), h_per_active_week=s["h"].sum() / s["week"].nunique(),
                     last4_h_per_week=recent, edits=len(t), sessions=len(s), first=t.iloc[0].date(),
                     last=t.iloc[-1].date(), started_before_window=t.iloc[0] - win0 < pd.Timedelta(days=7)))
R = pd.DataFrame(rows).sort_values("h_per_week", ascending=False).reset_index(drop=True)
R.index += 1
pd.set_option("display.width", 250)
print(f"data {win0:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M} UTC; session gap {gap}")
print(R.round(1).to_string())
src = os.path.basename(sys.argv[1])
out = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])),
                   src.replace("_user_activity_ops.csv", "_user_rank.tsv") if src.endswith("_user_activity_ops.csv")
                   and not src.startswith("user_activity") else "user_rank.tsv")
R.to_csv(out, sep="\t")
print(f"written {out}")
