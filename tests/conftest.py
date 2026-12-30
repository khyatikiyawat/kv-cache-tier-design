"""Synthetic traces for the unit tests: seconds to run, no real trace needed."""
import numpy as np
import pytest

from kvcache.traces.schema import Request, Trace
from kvcache.traces.stream import build


def make_stream(block_lists, times=None, sessions=None, block_tokens=16, clock="global"):
    times = times if times is not None else list(range(len(block_lists)))
    sessions = sessions if sessions is not None else [None] * len(block_lists)
    reqs = [Request(request_id=str(i), arrival_s=float(t), input_tokens=len(b) * block_tokens,
                    output_tokens=1, block_ids=list(b), session_id=s)
            for i, (b, t, s) in enumerate(zip(block_lists, times, sessions))]
    return build(Trace("synthetic", "synthetic", "test", block_tokens, clock, reqs))


def zipf_keys(n=6000, seed=7, modulo=1500):
    """A skewed stream: a few hot blocks and many accessed once."""
    return (np.random.default_rng(seed).zipf(1.3, n) % modulo).tolist()


@pytest.fixture
def zipf_stream():
    keys = zipf_keys()
    sessions = [f"s{i // 150}" for i in range(len(keys))]
    # one block per request, so each access carries its own session id
    return make_stream([[k] for k in keys], sessions=sessions)
