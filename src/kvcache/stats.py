"""Trace-shape columns of Table I: requests, sessions, turns, tokens, span, block reuse skew.

Medians are linear-interpolated percentiles. Span is the wall-clock extent of the trace;
on a per-session clock (the coding agent) it is the median over sessions with more than
one call.
"""
from collections import Counter

import numpy as np


def shape(stream):
    reqs = stream.trace.requests
    prompt = np.array([r.input_tokens for r in reqs])
    output = np.array([r.output_tokens for r in reqs])
    row = dict(trace=stream.trace.name, label=stream.trace.label,
               block_tokens=stream.block_tokens, requests=len(reqs),
               prompt_med=float(np.median(prompt)), prompt_max=int(prompt.max()),
               output_med=float(np.median(output)), output_max=int(output.max()))
    if reqs[0].session_id is not None:
        turns = np.array(list(Counter(r.session_id for r in reqs).values()))
        row.update(sessions=len(turns), turns_med=float(np.median(turns)), turns_max=int(turns.max()))
    else:
        row.update(sessions=None, turns_med=None, turns_max=None)
    if stream.trace.clock == "global":
        arr = np.array([r.arrival_s for r in reqs])
        row["span_s"] = float(arr.max() - arr.min())
    else:
        spans = [stream.ts[a:b].max() - stream.ts[a:b].min() for _, a, b in stream.session_slices()]
        row["span_s"] = float(np.median([s for s in spans if s > 0]))
    counts = np.bincount(stream.keys)
    once = int((counts == 1).sum())
    row.update(accesses=stream.n, distinct_blocks=len(counts),
               blocks_once_frac=once / len(counts),     # share of distinct blocks accessed once
               accesses_once_frac=once / stream.n)      # share of accesses that land on them
    return row
