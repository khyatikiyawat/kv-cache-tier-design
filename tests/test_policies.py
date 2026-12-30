import random

import pytest

from kvcache.sim import policies, replay
from kvcache.sim.stack_distance import LRUProfile, stack_distances
from tests.conftest import make_stream, zipf_keys


def hits(name, cap, keys, sessions=None):
    """Hits of one policy on a stream of one-block requests."""
    return replay.run(policies.make(name, capacity_blocks=cap),
                      make_stream([[k] for k in keys], sessions=sessions)).hits


def test_eviction_order_by_hand():
    # 3 is inserted into a full cache of {1, 2}, after 1 was reused; then 1 is accessed again.
    keys = [1, 2, 1, 3, 1]
    assert hits("lru", 2, keys) == 2             # evicts 2, the least recent
    assert hits("fifo", 2, keys) == 1            # evicts 1, the first inserted
    # 1 is the most frequent and 3 the most recent when 4 arrives.
    keys = [1, 1, 2, 3, 4, 1]
    assert hits("lfu", 3, keys) == 2             # evicts 2 and keeps 1
    assert hits("lru", 3, keys) == 1             # evicts 1


def test_2q_keeps_single_use_blocks_out_of_the_main_cache():
    # 1 is promoted on its second reference; five single-use blocks then pass through probation.
    keys = [1, 1, 2, 3, 4, 5, 6, 1]
    assert hits("twoq", 4, keys) == 2
    assert hits("lru", 4, keys) == 1
    with pytest.raises(ValueError):
        policies.make("twoq", capacity_blocks=1)


def test_session_lfu_drains_the_quiet_session():
    # Session a is hot but quiet when b fills the cache, so a's block goes first.
    keys, sessions = [1, 1, 1, 2, 3, 2], ["a", "a", "a", "b", "b", "b"]
    assert hits("session_lfu", 2, keys, sessions) == 3
    assert hits("lfu", 2, keys) == 2             # frequency alone keeps 1 and evicts 2


def test_stack_distance_equals_lru_replay(zipf_stream):
    prof = LRUProfile(stack_distances(zipf_stream.keys))
    assert prof.n_reuse == 6000 - zipf_stream.n_distinct
    for cap in (1, 2, 7, 58, 300, 2000):
        assert prof.hits(cap) == replay.run(policies.make("lru", capacity_blocks=cap), zipf_stream).hits


def test_capacity_for_fraction(zipf_stream):
    prof = LRUProfile(stack_distances(zipf_stream.keys))
    for f in (0.1, 0.5, 0.9, 1.0):
        c = prof.capacity_for_fraction(f)
        assert prof.hits(c) >= f * prof.n_reuse > prof.hits(c - 1)


def test_belady_bounds_every_policy(zipf_stream):
    for cap in (3, 30, 300):
        best = replay.run(policies.make("belady", capacity_blocks=cap), zipf_stream).hits
        for name in ("lru", "fifo", "lfu", "twoq", "session_lfu"):
            assert replay.run(policies.make(name, capacity_blocks=cap), zipf_stream).hits <= best


def _optimal_hits(keys, cap):
    """Exhaustive search over every eviction choice: the true optimum on a tiny stream."""
    best = 0

    def go(i, cache, hits):
        nonlocal best
        if hits + (len(keys) - i) <= best:
            return
        if i == len(keys):
            best = max(best, hits)
            return
        k = keys[i]
        if k in cache:
            go(i + 1, cache, hits + 1)
        elif len(cache) < cap:
            go(i + 1, cache | {k}, hits)
        else:
            for v in cache:
                go(i + 1, (cache - {v}) | {k}, hits)
    go(0, frozenset(), 0)
    return best


def test_belady_is_optimal_on_small_streams():
    rng = random.Random(3)
    for _ in range(20):
        keys = [rng.randrange(6) for _ in range(14)]
        s = make_stream([[k] for k in keys])
        for cap in (1, 2, 3):
            assert replay.run(policies.make("belady", capacity_blocks=cap), s).hits == \
                _optimal_hits(keys, cap)


@pytest.mark.parametrize("name", ["lru", "fifo", "lfu", "belady", "session_lfu"])
def test_reaches_ceiling_when_everything_fits(zipf_stream, name):
    r = replay.run(policies.make(name, capacity_blocks=zipf_stream.n_distinct), zipf_stream)
    assert r.hits == zipf_stream.n - zipf_stream.n_distinct


def test_session_policy_needs_sessions():
    s = make_stream([[1], [1]])
    with pytest.raises(ValueError):
        replay.run(policies.make("session_lfu", capacity_blocks=1), s)


def test_stream_derives_coding_agent_blocks():
    from kvcache.traces.schema import Request, Trace
    from kvcache.traces.stream import build
    reqs = [Request("a1", 0, 1000, 1, None, "a", 1), Request("b1", 0, 600, 1, None, "b", 1),
            Request("a2", 5, 1100, 1, None, "a", 2, prefix_epoch=0),
            Request("a3", 9, 300, 1, None, "a", 3, prefix_epoch=1)]
    s = build(Trace("t", "t", "coding_agent", 512, "per_session", reqs))
    # session a, epoch 0: 2 then 3 blocks; epoch 1 (after compaction): 1 new block; then b: 2 blocks
    assert s.req.tolist() == [0, 0, 2, 2, 2, 3, 1, 1]
    assert s.keys.tolist() == [0, 1, 0, 1, 2, 3, 4, 5]
    assert [x[0] for x in s.session_slices()] == ["a", "b"]


def test_contiguous_hits_follow_vllms_rule():
    """FIFO can hit a block after missing the block before it; vLLM cannot use that hit.
    Capacity 3: request 5 misses block 1 (evicting 7) and then hits block 2."""
    s = make_stream([[1], [7], [1, 2], [8], [1, 2]])
    fifo = replay.run(policies.make("fifo", capacity_blocks=3), s)
    assert (fifo.hits, fifo.contiguous_hits) == (2, 1)
    lru = replay.run(policies.make("lru", capacity_blocks=3), s)
    assert lru.hits == lru.contiguous_hits


def test_lru_hits_are_contiguous_on_prefix_keys():
    keys = zipf_keys()
    s = make_stream([keys[i:i + 5] for i in range(0, 600, 3)])     # overlapping prompts
    for cap in (4, 16, 64):
        r = replay.run(policies.make("lru", capacity_blocks=cap), s)
        assert r.hits == r.contiguous_hits
        for name in ("fifo", "lfu", "twoq", "belady"):
            q = replay.run(policies.make(name, capacity_blocks=cap), s)
            assert q.contiguous_hits <= q.hits
