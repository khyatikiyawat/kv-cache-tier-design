import random

import numpy as np
import pytest

from kvcache import config, footprint, io, ttft
from kvcache.sim import hierarchy
from kvcache.sim.stack_distance import LRUProfile, stack_distances
from tests.conftest import make_stream


@pytest.fixture(scope="module")
def mh():
    return io.model_and_hardware()


@pytest.fixture
def multi_block_stream():
    rng = random.Random(11)
    reqs = [[rng.randrange(400) for _ in range(rng.randrange(1, 12))] for _ in range(800)]
    return make_stream(reqs)


@pytest.mark.parametrize("c0, c1", [(10, 0), (10, 10), (10, 50), (50, 10), (37, 200)])
def test_union_hit_rate_is_lru_at_reachable_capacity(multi_block_stream, c0, c1):
    prof = LRUProfile(stack_distances(multi_block_stream.keys))
    c = hierarchy.simulate(multi_block_stream, c0, c1)
    assert c.hit0 == prof.hits(c0)                    # HBM is plain LRU of C0
    assert c.hit0 + c.hit1 == prof.hits(max(c0, c1))  # inclusive: the larger tier sets the reach
    assert c.hit0 + c.hit1 + c.miss == c.n
    assert c.req_touch1 <= c.n_requests


def test_eq1_by_hand(mh):
    """2 requests of 16-token blocks: 100 HBM hits (free), 50 fetched by 1 request, 70 recomputed."""
    model, hw = mh
    c = hierarchy.TierCounters(1000, 5000, n_requests=2, n=220, hit0=100, hit1=50, miss=70, req_touch1=1)
    fetch = 50 * 16 * 196_608 / 55e9 + 2.1e-6
    recompute = 70 * 16 / 14_000
    assert ttft.mean_ttft_s(c, model, hw, 16) == pytest.approx((fetch + recompute) / 2)


def test_break_even_column_is_flat(multi_block_stream, mh):
    """At the break-even bandwidth a fetched block costs exactly a recompute, so a tier of
    any size changes TTFT only by its per-request latency."""
    model, hw = mh
    be = config.break_even_bw_gbs(model, hw)
    base = hierarchy.simulate(multi_block_stream, 10, 0)
    for c1 in (20, 100, 400):
        c = hierarchy.simulate(multi_block_stream, 10, c1)
        diff = ttft.mean_ttft_s(c, model, hw, 16, bw_gbs=be) - ttft.mean_ttft_s(base, model, hw, 16, bw_gbs=be)
        assert diff == pytest.approx(c.req_touch1 * hw.tier.lat_s / c.n_requests, rel=1e-9)


def test_per_doubling():
    assert ttft.per_doubling([(100, 90, 2)]) == pytest.approx(0.9)
    assert ttft.per_doubling([(100, 81, 4)]) == pytest.approx(0.9)          # x4 is two doublings
    cells = {(1, 1): 100, (2, 1): 90, (1, 2): 99, (2, 2): 89.1}
    s = ttft.pooled_slopes(cells, [1, 2], [1, 2])
    assert s["cap_pct_per_doubling"] == pytest.approx(10, abs=0.05)
    assert s["bw_pct_per_doubling"] == pytest.approx(1, abs=0.01)


def _brute_live(keys, ts, tau):
    """Peak number of blocks whose next access is within tau, by direct sweep over time."""
    events = []
    for i, k in enumerate(keys):
        nxt = next((j for j in range(i + 1, len(keys)) if keys[j] == k), None)
        if nxt is not None and ts[nxt] - ts[i] <= tau:
            events.append((ts[i], ts[nxt]))
    points = sorted({t for e in events for t in e})
    return max((sum(1 for a, b in events if a <= p < b) for p in points), default=0), len(events)


def test_footprint_matches_brute_force():
    rng = random.Random(5)
    keys = np.array([rng.randrange(15) for _ in range(120)])
    ts = np.cumsum([rng.choice([0, 1, 2, 5]) for _ in range(120)]).astype(float)
    g = footprint.gaps_to_next(keys, ts)
    for tau in (0.0, 3.0, 10.0, 40.0, np.inf):
        assert footprint.live(ts, g, tau) == _brute_live(keys.tolist(), ts.tolist(), tau)
