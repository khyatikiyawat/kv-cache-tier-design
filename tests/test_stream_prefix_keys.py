"""Prefix keying in kvcache.traces.stream.build: a block is its whole prefix, as in vLLM."""
import numpy as np

from tests.conftest import make_stream
from kvcache.sim.stack_distance import LRUProfile, stack_distances


def dense_by_id(block_lists):
    """Keys that ignore the prefix (one dense id per observed id), for comparison."""
    ids = {}
    return np.array([ids.setdefault(k, len(ids)) for b in block_lists for k in b])


def test_chained_ids_give_the_same_stream():
    lists = [[1, 2, 3], [1, 2, 4], [1, 2, 3, 5], [6], [1, 2]]
    assert np.array_equal(make_stream(lists).keys, dense_by_id(lists))


def test_same_id_after_a_different_prefix_is_a_different_block():
    s = make_stream([[1, 2, 3], [7, 2, 3]])
    assert len(np.unique(s.keys)) == 6            # 2 and 3 after 7 are new blocks
    assert LRUProfile(stack_distances(s.keys)).n_reuse == 0


def test_repeat_inside_a_request_is_not_a_reuse():
    s = make_stream([[1, 2, 1]])
    assert len(np.unique(s.keys)) == 3


def test_lru_hits_are_prefix_contiguous():
    # content ids that would give a hit after a miss when keyed by id alone
    lists = [[1, 2, 3], [9, 8, 7, 6], [5, 2, 3]]
    s = make_stream(lists)
    d = stack_distances(s.keys)
    for r0 in np.flatnonzero(np.r_[True, s.req[1:] != s.req[:-1]]):
        r1 = r0 + np.sum(s.req == s.req[r0])
        dd = np.where(d[r0:r1] < 0, np.iinfo(np.int64).max, d[r0:r1])
        assert np.all(np.diff(dd) >= 0)           # distances never fall along a request
