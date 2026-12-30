"""The block access stream every simulation replays.

Requests are replayed in order and each accesses its prompt's blocks in order, so the
stream is the concatenation of the requests' block lists (paper Sec. II, "Cache
Simulation"). Keys are remapped to dense ints 0..n_distinct-1, so numpy can index by them.

Hashed traces (Mooncake, Bailian): requests in arrival order, observed block hashes.

Prefix keying. A block is keyed by its whole prefix, (key of the preceding block in the
request, observed id), as vLLM hashes a block together with its prefix. A block reached
through a different prefix, or repeated inside one request, is then a different block,
and LRU hits are prefix-contiguous. Where the observed ids are already prefix-chained
(every id always has the same predecessor: Coding-agent, the Mooncake traces, BL coder,
BL thinking) this is a pure relabeling and the stream is identical to keying by id. BL
traceA and traceB publish per-block content hashes (salted SipHash of the block's own 16
tokens, dataset README), which keying by id alone would reuse across different prefixes.

Coding agent: no hashes. A request with a P-token prompt accesses blocks 0..ceil(P/B)-1
of its (session, prefix epoch): the context is append-only between compactions, so block
j of a session's prompt is the same KV at every call. Sessions are replayed one at a time
and their blocks are private, so sessions never share or compete for reuse.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Stream:
    trace: object             # kvcache.traces.schema.Trace
    keys: np.ndarray          # int64, dense block ids in access order
    ts: np.ndarray            # float64, arrival time of the accessing request
    req: np.ndarray           # int32, index into trace.requests of the accessing request

    @property
    def n(self):
        return len(self.keys)

    @property
    def n_distinct(self):
        return len(np.unique(self.keys))

    @property
    def block_tokens(self):
        return self.trace.block_tokens

    def request_bounds(self):
        """(request index, start, end) per request, in stream order."""
        starts = np.flatnonzero(np.r_[True, self.req[1:] != self.req[:-1]])
        ends = np.r_[starts[1:], self.n]
        return self.req[starts], starts, ends

    def session_slices(self):
        """[(session_id, start, end)] for contiguous runs of one session (coding agent)."""
        reqs = self.trace.requests
        out, sid0, s0 = [], None, 0
        _, starts, ends = self.request_bounds()
        for r, a, b in zip(self.req[starts], starts, ends):
            sid = reqs[r].session_id
            if sid != sid0:
                if sid0 is not None:
                    out.append((sid0, s0, a))
                sid0, s0 = sid, a
        if sid0 is not None:
            out.append((sid0, s0, self.n))
        return out


def _order(trace):
    """Request indices in replay order, and each request's raw block keys."""
    reqs = trace.requests
    if reqs[0].block_ids is not None:
        return list(range(len(reqs))), (r.block_ids for r in reqs)
    sessions = {}                 # session -> epoch -> request indices, in first-seen order
    for i, r in enumerate(reqs):
        sessions.setdefault(r.session_id, {}).setdefault(r.prefix_epoch, []).append(i)
    order = []
    for epochs in sessions.values():
        for idx in epochs.values():
            order.extend(sorted(idx, key=lambda i: reqs[i].turn))
    b = trace.block_tokens

    def keys():
        for i in order:
            r = reqs[i]
            nb = max(1, math.ceil(r.input_tokens / b))
            yield [(r.session_id, r.prefix_epoch, j) for j in range(nb)]
    return order, keys()


def build(trace):
    order, block_lists = _order(trace)
    ids, keys, req = {}, [], []
    for i, blocks in zip(order, block_lists):
        prev = -1                                  # prefix keying (module docstring)
        for k in blocks:
            prev = ids.setdefault((prev, k), len(ids))
            keys.append(prev)
        req.extend([i] * len(blocks))
    req = np.asarray(req, dtype=np.int32)
    arrival = np.array([r.arrival_s for r in trace.requests], dtype=np.float64)
    return Stream(trace, np.asarray(keys, dtype=np.int64), arrival[req], req)
