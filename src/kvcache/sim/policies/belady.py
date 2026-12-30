"""Belady's optimum (MIN; Belady 1966): evict the block whose next access lies furthest
in the future. For a demand-filled single-level cache it gives the highest hit rate any
policy reaches at a given capacity, so (paper Sec. II)

  capacity misses at C = misses of Belady at C - compulsory misses
  policy misses at C   = misses of a policy at C - misses of Belady at C

Offline: prepare() reads the whole stream. Lazy max-heap keyed by next use, O(n log n).
"""
import heapq

import numpy as np

from kvcache.sim.policies.base import Policy, register


def next_use(keys):
    """nxt[i] = index of the next access to keys[i], or len(keys) if there is none."""
    keys = np.asarray(keys)
    n = len(keys)
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    nxt = np.full(n, n, dtype=np.int64)
    same = sk[1:] == sk[:-1]
    nxt[order[:-1][same]] = order[1:][same]
    return nxt


@register
class Belady(Policy):
    name = "belady"

    def __init__(self, capacity_blocks):
        super().__init__(capacity_blocks)
        self.nxt = None
        self.cur = {}             # resident block -> its current next-use index
        self.heap = []            # (-next use, block); stale entries skipped on pop

    def prepare(self, stream):
        self.nxt = next_use(stream.keys).tolist()

    def access(self, a):
        b, nu, cur, heap = a.key, self.nxt[a.i], self.cur, self.heap
        if b in cur:
            cur[b] = nu
            heapq.heappush(heap, (-nu, b))
            return True
        if len(cur) >= self.capacity:
            while heap:
                negnu, v = heapq.heappop(heap)
                if cur.get(v) == -negnu:
                    del cur[v]
                    break
        cur[b] = nu
        heapq.heappush(heap, (-nu, b))
        return False

    def occupancy(self):
        return len(self.cur)
