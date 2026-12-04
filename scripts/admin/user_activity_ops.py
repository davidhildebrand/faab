"""Per-user proofreading activity from CAVE with the default READ-ONLY (view) key (David 2026-11-12).

Why not user_activity_report.py: its call, chunkedgraph user_operations, is gated by the dataset permission
'admin_view' on the server (PyChunkedGraph routes.py: @auth_requires_permission("admin_view")); neither the view key
nor the edit (read-write) key has it -> 403. operation_details only needs 'view' and returns, per edit operation, the
user id, timestamp and the edges added (merge) or removed (split). Operation ids come from one counter per dataset,
so every operation in a time window is found by reading the id range in batches.

LIGHT ON THE SERVER (David 2026-12-04: "query CAVE lightly ... We don't want to provoke bans/ratelimits"): one request
at a time, --pause (5) s apart; every id is asked for once, ever (the cache tmp/<run>_ops_raw.parquet + _ops_scanned.txt
keeps what was read and which ids were asked); server trouble (5xx, dropped connection) -> wait 5 minutes, one more try,
then save and stop (rerun later with --resume RUN, never right away).
  1. the newest operation id: with a cache, read forward from the last id asked until a batch holds no operation
     (these reads are kept, nothing is read twice); without one, get_delta_roots(last 2 days) -> a changed root's
     change log -> its operation ids, then read forward the same way;
  2. the first id at or after START: from the cache when it reaches back past START, else a binary search (timestamps
     rise with the id) over the ids below the cache;
  3. operation_details for every id START..newest not asked for yet, BATCH ids per call.
Report per user (names from the newest figures/misc/*_cave_user_names.csv, written by cave_user_names.py with David's
key; the view key may not read user information): merges, splits, other ops (undo / redo), active days, work sessions
(consecutive ops less than --gap minutes apart; a session = last - first op + 2 min) and the estimated hours; per user
per ISO week. CAVE logs edits only, not viewing or navigation, so hours are a LOWER bound of time spent and say nothing
about review-only work.
Writes figures/misc/<stamp>_user_activity_ops.csv (one row per operation), _user_activity_users.csv, _weeks.csv.
Usage: user_activity_ops.py [--months 4] [--gap 30] [--batch 400] [--pause 5] [--resume RUN] [--cache NAME --out-dir DIR]
       [--names CSV]   (--cache + --out-dir: the daily faab-ol-bot run, reading only the ids since the last run)"""
import argparse
import bisect
import datetime as dt
import glob
import os
import time

import pandas as pd
import requests

from faab.clients.cave import client as cave_client, throttle
from faab.config import TMP, fig
from faab.partners.sheet import utc_stamp

UTC = dt.timezone.utc
COLS = ["op", "user", "timestamp", "kind"]


class ServerTrouble(Exception):
    pass


def coverage(ranges):
    """id ranges (a, b) merged into sorted, non-touching [a, b] lists"""
    m = []
    for x, y in sorted(ranges):
        if m and x <= m[-1][1] + 1:
            m[-1][1] = max(m[-1][1], y)
        else:
            m.append([x, y])
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--months", type=int, default=4)
    ap.add_argument("--gap", type=float, default=30.0, help="minutes between ops that start a new session")
    ap.add_argument("--batch", type=int, default=400)
    ap.add_argument("--pause", type=float, default=5.0, help="seconds between CAVE requests (a bulk, non-urgent scan: "
                                                             "gentler than the usual 2 s)")
    ap.add_argument("--resume", help="run stamp of an earlier run whose cache to continue")
    ap.add_argument("--cache", help="a fixed name for the operation cache, so every run reads only the new ids "
                                    "(faab-ol-bot: daily runs, 2026-11-21)")
    ap.add_argument("--out-dir", help="write user_activity_ops.csv / _users.csv / _weeks.csv (and the cache) here, "
                                      "replacing the previous ones, instead of stamped files in figures/misc")
    ap.add_argument("--names", help="cave_user_names.csv to use (default: the newest figures/misc/*_cave_user_names.csv)")
    a = ap.parse_args()
    run = a.cache or a.resume or utc_stamp()
    raw_path = os.path.join(a.out_dir or TMP, f"{run}_ops_raw.parquet")
    seen_path = raw_path.replace("_ops_raw.parquet", "_ops_scanned.txt")
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
    end = dt.datetime.now(UTC)
    start = (pd.Timestamp(end) - pd.DateOffset(months=a.months)).to_pydatetime()
    S = pd.Timestamp(start)

    # the cache: operations read before, and the id ranges asked for ('a-b' per line; ~30% of ids hold no operation,
    # so the operations found can't tell which ids were asked)
    have = pd.read_parquet(raw_path) if os.path.exists(raw_path) else pd.DataFrame(columns=COLS)
    rows = have.to_dict("records")
    scanned = [tuple(map(int, ln.split("-"))) for ln in open(seen_path)] if os.path.exists(seen_path) else []
    if not scanned and len(have):  # a run from before the ranges file: everything from its first to its newest op
        scanned = [(int(have.op.min()), int(have.op.max()))]
    newest = [int(have.op.max()) if len(have) else 0]
    have_ts = pd.to_datetime(have.timestamp, utc=True, format="ISO8601") if len(have) else pd.Series(dtype=object)

    def save():
        top = newest[0]  # ids above the newest operation seen may go to future edits: not 'asked' yet
        cov = coverage([(x, min(y, top)) for x, y in scanned if x <= top])
        pd.DataFrame(rows, columns=COLS).to_parquet(raw_path)
        open(seen_path, "w").write("".join(f"{x}-{y}\n" for x, y in cov))

    last = [time.time()]
    n_calls = [0]

    def call(f, *args, **kw):
        """one request, >= --pause s after the previous one; server trouble: wait 5 minutes, one more try, then stop"""
        for attempt in (1, 2):
            last[0] = throttle(last[0], a.pause)
            n_calls[0] += 1
            try:
                return f(*args, **kw)
            except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as ex:
                code = getattr(getattr(ex, "response", None), "status_code", None)
                if isinstance(ex, requests.HTTPError) and code not in (500, 502, 503, 504):
                    raise
                what = code or type(ex).__name__
                if attempt == 2:
                    raise ServerTrouble(what)
                print(f"  server trouble ({what}); one more try in 5 minutes", flush=True)
                time.sleep(300)

    def ts(v):
        t = pd.Timestamp(v["timestamp"])
        return t.tz_localize(UTC) if t.tzinfo is None else t

    def read(ids):
        """operation_details for these ids: the operations found join rows, the ids count as asked"""
        ids = [int(i) for i in ids]
        d = {int(k): v for k, v in (call(cg.get_operation_details, ids) or {}).items()}
        for k, v in d.items():
            kind = "merge" if v.get("added_edges") else "split" if v.get("removed_edges") else "other"
            rows.append(dict(op=k, user=int(v.get("user", -1)), timestamp=str(ts(v)), kind=kind))
        scanned.append((ids[0], ids[-1]))
        if d:
            newest[0] = max(newest[0], max(d))
        return d

    def nearest(i, tries=3):
        """the first existing operation at or after id i (ids can have gaps), or None; one batch per try"""
        for j0 in range(i, i + tries * a.batch, a.batch):
            d = read(range(j0, j0 + a.batch))
            if d:
                k = min(d)
                return k, d[k]
        return None

    try:
        try:
            c = cave_client()  # default key = the view-only account
            cg = c.chunkedgraph  # (one request: the server version)
            n_calls[0] += 1
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as ex:
            raise ServerTrouble(getattr(getattr(ex, "response", None), "status_code", None) or type(ex).__name__)

        # 1. newest operation id
        if scanned:
            b = max(y for _, y in scanned) + 1
        else:
            _, new = call(cg.get_delta_roots, end - dt.timedelta(days=2), end)
            if not len(new):
                raise SystemExit("no edits in the last 2 days: cannot anchor the operation ids")
            ops = []
            for r in new[:: max(1, len(new) // 5)][:5]:
                ops += list(call(cg.get_change_log, int(r)).get("operations_ids") or [])
            newest[0] = max(newest[0], max(ops))
            b = max(ops) + 1
        while read(range(b, b + a.batch)):
            b += a.batch
        hi = newest[0]
        print(f"newest operation id {hi}", flush=True)

        # 2. first id at or after START
        before = have.op[(have_ts < S).values] if len(have) else []
        if len(before):  # the cache reaches back past START
            lo_id = int(max(before)) + 1
        else:  # binary search over the ids below the cache (or all ids)
            lo_id, hi_id = 1, int(have.op.min()) if len(have) else hi
            first = nearest(1)
            if first and ts(first[1]) >= S:
                lo_id = first[0]
            else:
                while hi_id - lo_id > 50:
                    mid = (lo_id + hi_id) // 2
                    n = nearest(mid)
                    if n is None or n[0] > hi_id:
                        hi_id = mid
                        continue
                    if ts(n[1]) < S:
                        lo_id = n[0] + 1
                    else:
                        hi_id = n[0]

        # 3. every id in the window not asked for yet
        cov = coverage(scanned)
        starts = [x for x, _ in cov]

        def asked(i):
            k = bisect.bisect_right(starts, i) - 1
            return k >= 0 and cov[k][1] >= i

        todo = [ids for ids in ([i for i in range(b0, min(b0 + a.batch, hi + 1)) if not asked(i)]
                                for b0 in range(lo_id, hi + 1, a.batch)) if ids]
        print(f"window {start:%Y-%m-%d %H:%M} .. {end:%Y-%m-%d %H:%M} UTC: operation ids {lo_id} .. {hi}; "
              f"{len(todo)} calls of up to {a.batch} ids still to make, {a.pause:g} s apart", flush=True)
        t0 = time.time()
        for bi, ids in enumerate(todo):
            read(ids)
            if bi % 25 == 24 or bi == len(todo) - 1:
                save()
                print(f"  {bi + 1}/{len(todo)} calls, {len(rows)} operations ({(time.time() - t0) / 60:.1f} min)", flush=True)
    except ServerTrouble as ex:
        raise SystemExit(f"CAVE server trouble ({ex}), twice 5 minutes apart: stopped after {n_calls[0]} requests; what "
                         f"was read is saved. Rerun later (not right away) with --resume {run}") from None
    finally:
        save()
    print(f"{n_calls[0]} CAVE requests in this run", flush=True)
    d = pd.DataFrame(rows, columns=COLS).drop_duplicates("op")
    d["timestamp"] = pd.to_datetime(d.timestamp, utc=True, format="ISO8601")  # with and without fractional seconds
    d = d[(d.timestamp >= S) & (d.timestamp <= pd.Timestamp(end))].sort_values(["user", "timestamp"])

    # 4. names (from cave_user_names.py, run by David with his key) and the report
    known = [a.names] if a.names else sorted(glob.glob(fig("*_cave_user_names.csv")))
    names = dict(zip(*pd.read_csv(known[-1])[["user", "name"]].T.values)) if known else {}
    unnamed = sorted(int(x) for x in d.user.unique() if x > 0 and x not in names)
    if unnamed:
        print(f"(no name for {len(unnamed)} user ids {unnamed} in {os.path.basename(known[-1]) if known else 'no names file'}: "
              f"David runs cave_user_names.py with his edit key)")
    d["name"] = d.user.map(names).fillna("")
    gap = pd.Timedelta(minutes=a.gap)
    d["session"] = (d.groupby("user").timestamp.diff() > gap).groupby(d.user).cumsum()
    ses = d.groupby(["user", "session"]).timestamp.agg(["min", "max", "size"])
    ses["hours"] = ((ses["max"] - ses["min"]) + pd.Timedelta(minutes=2)).dt.total_seconds() / 3600
    per = d.groupby(["user", "name"]).agg(ops=("op", "size"), merges=("kind", lambda k: int((k == "merge").sum())),
                                          splits=("kind", lambda k: int((k == "split").sum())),
                                          other=("kind", lambda k: int((k == "other").sum())),
                                          active_days=("timestamp", lambda t: t.dt.date.nunique()),
                                          first=("timestamp", "min"), last=("timestamp", "max")).reset_index()
    per["sessions"] = per.user.map(ses.groupby("user").size())
    per["est_hours"] = per.user.map(ses.groupby("user").hours.sum()).round(1)
    per = per.sort_values("ops", ascending=False)
    d["week"] = d.timestamp.dt.strftime("%G-W%V")
    wk = d.groupby(["user", "name", "week"]).size().rename("ops").reset_index()
    wk = wk.merge((ses.reset_index().assign(week=lambda t: t["min"].dt.strftime("%G-W%V"))
                   .groupby(["user", "week"]).hours.sum().round(1).rename("est_hours").reset_index()), on=["user", "week"], how="left")
    stamp = utc_stamp()
    out = (lambda k: os.path.join(a.out_dir, f"user_activity_{k}.csv")) if a.out_dir else \
        (lambda k: fig(f"{stamp}_user_activity_{k}.csv"))
    d.drop(columns=["session"]).to_csv(out("ops"), index=False)
    per.to_csv(out("users"), index=False)
    wk.to_csv(out("weeks"), index=False)
    print(f"\n{len(d)} operations by {d.user.nunique()} users, {start:%Y-%m-%d} .. {end:%Y-%m-%d} "
          f"(sessions split at gaps > {a.gap:g} min; hours = edit time only, a lower bound):")
    print(per.drop(columns=["first", "last"]).to_string(index=False))
    print(f"written {out('users')} (+ _ops.csv, _weeks.csv)")


if __name__ == "__main__":
    main()
