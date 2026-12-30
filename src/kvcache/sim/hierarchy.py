"""Two-tier cache: HBM (L0) above a second tier (L1), both LRU, per-request counters.

Every access is an L0 hit, an L1 hit (fetched over the tier's link) or a miss (the block
is recomputed); a missed or fetched block is installed in L0. The hierarchy is inclusive
(paper Sec. V; what vLLM's CPU offload tier does): L1 is updated on every access and keeps
a copy of what it promoted to L0. The reachable capacity is therefore max(C0, C1), not
C0 + C1, and LRU's inclusion property makes the combined hit rate equal single-tier LRU
at that capacity.

Counters are what Eq. (1) prices: hit1 (blocks fetched from L1), miss (blocks recomputed)
and req_touch1 (requests that fetch at least one block from L1, each paying L1's latency
once).
"""
from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class TierCounters:
    cap0_blocks: int
    cap1_blocks: int
    n_requests: int
    n: int
    hit0: int
    hit1: int
    miss: int
    req_touch1: int

    @property
    def hitrate(self):
        return (self.hit0 + self.hit1) / self.n


def simulate(stream, cap0_blocks, cap1_blocks):
    keys, req = stream.keys.tolist(), stream.req.tolist()
    l0, l1 = OrderedDict(), OrderedDict()
    c0, c1 = cap0_blocks, cap1_blocks
    hit0 = hit1 = miss = touch = 0
    cur, touched = -1, False
    for b, r in zip(keys, req):
        if r != cur:
            touch += touched
            cur, touched = r, False
        if b in l0:
            hit0 += 1
            l0.move_to_end(b)
            if b in l1:
                l1.move_to_end(b)
            continue
        if b in l1:
            hit1 += 1
            touched = True
        else:
            miss += 1
        l0[b] = None
        if len(l0) > c0:
            l0.popitem(last=False)
        if c1:
            l1[b] = None
            l1.move_to_end(b)
            if len(l1) > c1:
                l1.popitem(last=False)
    touch += touched
    return TierCounters(c0, c1, len(stream.trace.requests), len(keys), hit0, hit1, miss, touch)
