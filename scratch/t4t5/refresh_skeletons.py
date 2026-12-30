"""Fresh L2 skeletons for the T4T5s census (David 2026-12-29: "Let's refresh the inputs and cell set"): every row's
current root (root_id_curr of BOOK's T4T5s tab; stale ones resolved to their largest current piece is NOT done here,
the sheet update keeps root_id_curr current) that the cache figures/t4t5/t4t5_tab_skels.pkl does not hold is fetched
(batches of 40 roots, 5 s apart, one thread; on an error 5 minutes, one retry, then stop: the CAVE rule) and added to
the cache, which t4t5_layers_dendrites.py reads. Read-only. Usage: refresh_skeletons.py BOOK.xlsx [--limit N]"""
import os
import pickle
import sys
import time

import numpy as np
from fafbseg import flywire

from faab.clients.cave import DATASTACK, client as cave_client, throttle
from faab.config import fig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t4t5_layers_dendrites import cells_of  # noqa: E402

SKELS, GAP = fig("t4t5_tab_skels.pkl"), 5.0
book = sys.argv[1]
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
C = cells_of(book)
roots = [r for r in C.root if r.isdigit()]
sk = pickle.load(open(SKELS, "rb")) if os.path.exists(SKELS) else {}
c = cave_client()
t = throttle(0.0)
ok = np.asarray(c.chunkedgraph.is_latest_roots([int(r) for r in roots])).astype(bool)
t = time.time()
stale = [r for r, g in zip(roots, ok) if not g]
todo = [r for r, g in zip(roots, ok) if g and sk.get(r) is None][:limit]
print(f"census rows {len(roots)}; current roots {int(ok.sum())}, edited since the sheet's ids were written {len(stale)} (left out); "
      f"skeletons cached {sum(1 for r in roots if sk.get(r) is not None)}; to fetch {len(todo)}", flush=True)
t0 = time.time()
for b in range(0, len(todo), 40):
    part = todo[b:b + 40]
    t = throttle(t, GAP)
    try:
        got = flywire.get_l2_skeleton([int(r) for r in part], dataset=DATASTACK, max_threads=1, omit_failures=True, progress=False)
    except Exception as e:
        print(f"  batch at {b} failed: {str(e)[:120]}; waiting 5 min, one retry", flush=True)
        time.sleep(300)
        try:
            got = flywire.get_l2_skeleton([int(r) for r in part], dataset=DATASTACK, max_threads=1, omit_failures=True, progress=False)
        except Exception as e2:
            print(f"  retry failed ({str(e2)[:120]}): stopping; {b} of {len(todo)} done", flush=True)
            break
    for s_ in got:
        sk[str(s_.id)] = s_
    t = time.time()
    pickle.dump(sk, open(SKELS, "wb"))
    if (b // 40) % 5 == 4 or b + 40 >= len(todo):
        print(f"  skeletons {min(b + 40, len(todo))}/{len(todo)} at {time.time() - t0:.0f} s", flush=True)
have = sum(1 for r in roots if sk.get(r) is not None)
print(f"census cells with a skeleton now: {have} of {len(roots)}; cache {SKELS} holds {len(sk)}", flush=True)
