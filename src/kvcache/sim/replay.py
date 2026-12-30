"""Replay a stream through one policy: the single-tier, demand-filled cache of Sec. II.

    result = replay.run(policies.make("lfu", capacity_blocks=15018), stream)
    result.hitrate, result.contiguous_hitrate

Hits are counted two ways. `hits` counts every access to a resident block. vLLM reuses
cached blocks only from the start of a prompt up to the first missing block, so
`contiguous_hits` counts only hits before the request's first miss. The replay itself is
the same either way (every block is accessed, so policy state is identical). With prefix
keys (kvcache.traces.stream) LRU hits are always contiguous; FIFO's are not, because it
evicts the start of a prefix before its end.

Every run checks the two facts no policy can violate: hits never exceed the reuses
(achievable reuse is the ceiling), and the cache never holds more than its capacity.
"""
from dataclasses import dataclass

from kvcache.sim.policies import Access


@dataclass
class ReplayResult:
    policy: str
    n: int
    hits: int
    contiguous_hits: int          # hits before each request's first miss (vLLM's rule)

    @property
    def hitrate(self):
        return self.hits / self.n if self.n else 0.0

    @property
    def contiguous_hitrate(self):
        return self.contiguous_hits / self.n if self.n else 0.0


def run(policy, stream):
    """Replay `stream` through `policy`."""
    if policy.needs_sessions and stream.trace.requests[0].session_id is None:
        raise ValueError(f"{policy.name} needs sessions; trace {stream.trace.name} has none")
    policy.prepare(stream)
    keys, req = stream.keys.tolist(), stream.req.tolist()
    requests = stream.trace.requests
    a = Access()
    access = policy.access
    hits = chits = 0
    cur, prefix = -1, True        # prefix: no miss yet in the current request
    for i in range(len(keys)):
        r = req[i]
        if r != cur:
            cur, prefix = r, True
            a.req = requests[r]
        a.key, a.i = keys[i], i
        if access(a):
            hits += 1
            chits += prefix
        else:
            prefix = False
    n_reuse = len(keys) - stream.n_distinct
    assert hits <= n_reuse, (policy.name, hits, n_reuse)
    assert policy.occupancy() <= policy.capacity, (policy.name, policy.capacity)
    return ReplayResult(policy.name, len(keys), hits, chits)
