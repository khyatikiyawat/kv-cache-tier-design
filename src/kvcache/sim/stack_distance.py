"""LRU stack distances (Mattson et al. 1970) and everything derived from them exactly.

The stack distance of an access to block X is the number of distinct other blocks
accessed since the previous access to X; a first access has none (a compulsory miss).
LRU is a stack algorithm, so an LRU cache of C blocks hits exactly the accesses with
distance < C. One pass therefore gives the hit rate at every capacity (paper Sec. II):

  achievable reuse (ceiling)   = reuses / accesses        (hit rate of an unbounded cache)
  LRU hit rate at C blocks     = #(distance < C) / accesses
  LRU capacity for fraction f  = the smallest C with hits(C) >= f x reuses

No histogram binning: quantities are read off the sorted distances.
"""
import math

import numpy as np


def stack_distances(keys):
    """Distance per access (int64), -1 for a compulsory access. O(n log n), Fenwick tree."""
    keys = keys.tolist() if hasattr(keys, "tolist") else list(keys)
    n = len(keys)
    tree = [0] * (n + 1)
    last = {}
    out = [-1] * n
    for i, k in enumerate(keys):
        j = last.get(k)
        if j is not None:
            # live markers strictly after j: prefix(i-1) - prefix(j); marker at j is removed below
            s, x = 0, i
            while x > 0:
                s += tree[x]
                x -= x & -x
            x = j + 1
            while x > 0:
                s -= tree[x]
                x -= x & -x
            out[i] = s
            x = j + 1
            while x <= n:
                tree[x] -= 1
                x += x & -x
        x = i + 1
        while x <= n:
            tree[x] += 1
            x += x & -x
        last[k] = i
    return np.asarray(out, dtype=np.int64)


class LRUProfile:
    """The LRU miss-ratio curve of one stream, from its stack distances."""

    def __init__(self, distances):
        self.n = len(distances)
        self.reuse = np.sort(distances[distances >= 0])

    @property
    def n_reuse(self):
        return len(self.reuse)

    @property
    def ceiling(self):
        """Achievable reuse: the hit rate of an unbounded cache."""
        return self.n_reuse / self.n

    def hits(self, cap_blocks):
        return int(np.searchsorted(self.reuse, cap_blocks, side="left"))

    def hitrate(self, cap_blocks):
        return self.hits(cap_blocks) / self.n

    def capacity_for_fraction(self, frac):
        """Smallest capacity (blocks) at which LRU captures `frac` of the achievable reuse."""
        k = math.ceil(frac * self.n_reuse)
        return 0 if k == 0 else int(self.reuse[k - 1]) + 1
