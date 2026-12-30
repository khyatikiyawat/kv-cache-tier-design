"""Session-scoped LFU: evict from the least recently active session, and within that
session the least frequently used block (LRU among equals).

A session that has gone quiet is drained first, and frequency counts stay scoped to their
session instead of keeping dead sessions' prefixes resident. It is the best online policy of
Fig. 1 on the Coding-agent and BL thinking traces.

The scope is (session_id, prefix_epoch): a context compaction starts a new prefix, so the
pre-compaction blocks form a session of their own that has gone quiet and drains first.
Scoped by session_id alone, their high counts would outlive the compaction and evict the
live context (Coding-agent: 0.83 hit rate at the KV budget instead of 0.9875).
Runs only on traces that record sessions.
"""
from collections import OrderedDict

from kvcache.sim.policies.base import Policy, register


class _SessionBlocks:
    """One session's resident blocks with O(1) LFU victim (LRU among equal counts)."""
    __slots__ = ("freq", "buckets", "min_freq")

    def __init__(self):
        self.freq = {}
        self.buckets = {}
        self.min_freq = 0

    def __len__(self):
        return len(self.freq)

    def add(self, b, f):
        self.freq[b] = f
        self.buckets.setdefault(f, OrderedDict())[b] = None
        if self.min_freq not in self.buckets or f < self.min_freq:
            self.min_freq = f

    def remove(self, b):
        f = self.freq.pop(b)
        bucket = self.buckets[f]
        del bucket[b]
        if not bucket:
            del self.buckets[f]
            if self.min_freq == f:
                self.min_freq = min(self.buckets) if self.buckets else 0
        return f

    def victim(self):
        if self.min_freq not in self.buckets:
            self.min_freq = min(self.buckets)
        return next(iter(self.buckets[self.min_freq]))


@register
class SessionLFU(Policy):
    name = "session_lfu"
    needs_sessions = True

    def __init__(self, capacity_blocks):
        super().__init__(capacity_blocks)
        self.sessions = OrderedDict()   # session -> _SessionBlocks, least recently active first
        self.owner = {}                 # block -> session that holds it
        self.size = 0

    def _touch(self, s):
        sb = self.sessions.get(s)
        if sb is None:
            sb = self.sessions[s] = _SessionBlocks()
        self.sessions.move_to_end(s)
        return sb

    def access(self, a):
        b, s, sessions = a.key, (a.req.session_id, a.req.prefix_epoch), self.sessions
        held_by = self.owner.get(b)
        if held_by is not None:
            f = sessions[held_by].remove(b) + 1
            if not len(sessions[held_by]):
                del sessions[held_by]
            self._touch(s).add(b, f)
            self.owner[b] = s
            return True
        if self.size >= self.capacity:
            vs = next(iter(sessions))
            sb = sessions[vs]
            v = sb.victim()
            sb.remove(v)
            if not len(sb):
                del sessions[vs]
            del self.owner[v]
            self.size -= 1
        self._touch(s).add(b, 1)
        self.owner[b] = s
        self.size += 1
        return False

    def occupancy(self):
        return self.size
