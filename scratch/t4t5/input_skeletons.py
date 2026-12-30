"""L2 skeletons of the T4 / T5 input cells of a run's big groups, for the skeleton-shape (NBLAST) comparison
(David 2026-12-30: "Yes, fetch the skeletons and run the NBLAST comparison").

usage:  input_skeletons.py RUN [--groups g01,g02,...] [--limit N]

Reads figures/motion/RUN/input_types_groups.tsv, fetches the skeleton of every cell of the named groups whose root is
still current and that the cache figures/motion/RUN/input_skels.pkl does not hold. Light on CAVE (the rule): batches
of 40 roots, 5 s apart, one thread; on an error wait 5 minutes, one retry, then stop. Read-only. Rerun to continue.
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from fafbseg import flywire

from faab.clients.cave import DATASTACK, client as cave_client, throttle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "motion"))
from common import run_dir  # noqa: E402

GROUPS = ["g01", "g02", "g03", "g05", "g12", "g14"]
GAP, BATCH = 5.0, 40


def main():
    d = run_dir(sys.argv[1])
    groups = sys.argv[sys.argv.index("--groups") + 1].split(",") if "--groups" in sys.argv else GROUPS
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    G = pd.read_csv(os.path.join(d, "input_types_groups.tsv"), sep="\t")
    roots = [str(r) for r in G.cell[G.group.isin(groups)]]
    path = os.path.join(d, "input_skels.pkl")
    sk = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    c = cave_client()
    throttle(0.0)
    ok = np.asarray(c.chunkedgraph.is_latest_roots([int(r) for r in roots])).astype(bool)
    t = time.time()
    stale = [r for r, g in zip(roots, ok) if not g]
    todo = [r for r, g in zip(roots, ok) if g and sk.get(r) is None][:limit]
    print(f"groups {groups}: {len(roots)} cells; current roots {int(ok.sum())}, edited since the run {len(stale)} "
          f"(left out); cached {sum(1 for r in roots if sk.get(r) is not None)}; to fetch {len(todo)}", flush=True)
    t0 = time.time()
    for b in range(0, len(todo), BATCH):
        part = todo[b:b + BATCH]
        t = throttle(t, GAP)
        try:
            got = flywire.get_l2_skeleton([int(r) for r in part], dataset=DATASTACK, max_threads=1, omit_failures=True,
                                          progress=False)
        except Exception as e:
            print(f"  batch at {b} failed: {str(e)[:120]}; waiting 5 min, one retry", flush=True)
            time.sleep(300)
            try:
                got = flywire.get_l2_skeleton([int(r) for r in part], dataset=DATASTACK, max_threads=1,
                                              omit_failures=True, progress=False)
            except Exception as e2:
                print(f"  retry failed ({str(e2)[:120]}): stopping; {b} of {len(todo)} done", flush=True)
                break
        for s_ in got:
            sk[str(s_.id)] = s_
        t = time.time()
        pickle.dump(sk, open(path, "wb"))
        if (b // BATCH) % 5 == 4 or b + BATCH >= len(todo):
            print(f"  skeletons {min(b + BATCH, len(todo))}/{len(todo)} at {time.time() - t0:.0f} s", flush=True)
    have = sum(1 for r in roots if sk.get(r) is not None)
    print(f"cells with a skeleton now: {have} of {len(roots)}; cache {path} holds {len(sk)}", flush=True)


if __name__ == "__main__":
    main()
