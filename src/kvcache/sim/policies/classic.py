"""Capacity-bound online policies: LRU, FIFO, LFU and 2Q (paper Sec. III).

All are demand-filled: every missed block is inserted. They differ only in what they
evict (LRU, FIFO, LFU) or, for 2Q, in what they admit to the main cache.
"""
from collections import OrderedDict, deque

from kvcache.sim.policies.base import Policy, register


@register
class LRU(Policy):
    """Evict the least recently used block (the vLLM and LMCache default)."""
    name = "lru"

    def __init__(self, capacity_blocks):
        super().__init__(capacity_blocks)
        self.cache = OrderedDict()

    def access(self, a):
        c = self.cache
        if a.key in c:
            c.move_to_end(a.key)
            return True
        c[a.key] = None
        if len(c) > self.capacity:
            c.popitem(last=False)
        return False

    def occupancy(self):
        return len(self.cache)


@register
class FIFO(Policy):
    """Evict the block inserted earliest; a hit does not change the order."""
    name = "fifo"

    def __init__(self, capacity_blocks):
        super().__init__(capacity_blocks)
        self.cache, self.queue = set(), deque()

    def access(self, a):
        if a.key in self.cache:
            return True
        self.cache.add(a.key)
        self.queue.append(a.key)
        if len(self.queue) > self.capacity:
            self.cache.discard(self.queue.popleft())
        return False

    def occupancy(self):
        return len(self.cache)


@register
class LFU(Policy):
    """Evict the least frequently used block, LRU among equals. O(1) frequency buckets."""
    name = "lfu"

    def __init__(self, capacity_blocks):
        super().__init__(capacity_blocks)
        self.freq = {}
        self.buckets = {}         # frequency -> OrderedDict(block -> None), LRU order
        self.min_freq = 0

    def access(self, a):
        b, freq, buckets = a.key, self.freq, self.buckets
        f = freq.get(b)
        if f is not None:
            bucket = buckets[f]
            del bucket[b]
            if not bucket:
                del buckets[f]
                if self.min_freq == f:
                    self.min_freq = f + 1
            freq[b] = f + 1
            buckets.setdefault(f + 1, OrderedDict())[b] = None
            return True
        if len(freq) >= self.capacity:
            bucket = buckets[self.min_freq]
            victim, _ = bucket.popitem(last=False)
            if not bucket:
                del buckets[self.min_freq]
            del freq[victim]
        freq[b] = 1
        buckets.setdefault(1, OrderedDict())[b] = None
        self.min_freq = 1
        return False

    def occupancy(self):
        return len(self.freq)


@register
class TwoQ(Policy):
    """Simplified 2Q (Johnson and Shasha 1994): a FIFO probation queue A1 holding
    `a1_frac` of the capacity, and an LRU main cache Am. A block enters Am only on its
    second reference, so blocks accessed once never displace Am."""
    name = "twoq"

    def __init__(self, capacity_blocks, a1_frac=0.25):
        super().__init__(capacity_blocks)
        if capacity_blocks < 2:
            raise ValueError("2Q needs a capacity of at least 2 blocks (one per queue)")
        self.a1_cap = max(1, int(capacity_blocks * a1_frac))
        self.am_cap = capacity_blocks - self.a1_cap
        self.a1, self.am = OrderedDict(), OrderedDict()

    def access(self, a):
        b, a1, am = a.key, self.a1, self.am
        if b in am:
            am.move_to_end(b)
            return True
        if b in a1:
            del a1[b]
            am[b] = None
            if len(am) > self.am_cap:
                am.popitem(last=False)
            return True
        a1[b] = None
        if len(a1) > self.a1_cap:
            a1.popitem(last=False)
        return False

    def occupancy(self):
        return len(self.a1) + len(self.am)
