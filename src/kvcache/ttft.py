"""The analytical TTFT model, Eq. (1) of the paper, and the statistics read off it.

    TTFT = sum_k ( n_k * B / BW_k + L_k ) + n_rc * T / R_prefill              (1)

n_k blocks of a request come from tier k below HBM, each B bytes at bandwidth BW_k, plus
the tier's latency L_k once per request that touches it; n_rc blocks of T tokens are
recomputed at the prefill rate. HBM hits cost nothing. Requests are served one at a time
(no queueing), with no software cost and no cost of writing blocks into the tier.

A tier lowers TTFT only if BW > B/T * R_prefill, the break-even bandwidth
(kvcache.config.break_even_bw_gbs).
"""
import math

from kvcache import config, units


def mean_ttft_s(counters, model, hw, block_tokens, bw_gbs=None, lat_s=None):
    """Mean Eq. (1) TTFT per request, seconds, from kvcache.sim.hierarchy counters."""
    bw = hw.tier.bw_gbs if bw_gbs is None else bw_gbs
    lat = hw.tier.lat_s if lat_s is None else lat_s
    fetch = counters.hit1 * block_tokens * model.kv_bytes_per_token / units.gbs_to_bytes_per_s(bw)
    recompute = counters.miss * block_tokens / config.prefill_tok_s(model, hw)
    return (fetch + counters.req_touch1 * lat + recompute) / counters.n_requests


def per_doubling(pairs):
    """Geometric-mean TTFT ratio per doubling of an axis, pooled over steps of unequal size.

    pairs: (TTFT at the low end, TTFT at the high end, the step's factor).
    Returns exp(sum ln(T_hi / T_lo) / sum log2(factor)); 100 * (1 - result) is the % drop."""
    num = sum(math.log(hi / lo) for lo, hi, _ in pairs)
    den = sum(math.log2(f) for _, _, f in pairs)
    return math.exp(num / den)


def pooled_slopes(cells, caps, bws):
    """% TTFT drop per doubling of capacity and of bandwidth over a grid (paper Sec. V).

    cells: {(tier_gib, bw_gbs): ttft}. Pass only capacities with a tier (no HBM-only row)
    and only bandwidths above the break-even, whose column is flat by construction."""
    cap_pairs = [(cells[(a, bw)], cells[(b, bw)], b / a) for bw in bws for a, b in zip(caps, caps[1:])]
    bw_pairs = [(cells[(g, a)], cells[(g, b)], b / a) for g in caps for a, b in zip(bws, bws[1:])]
    cap = 100 * (1 - per_doubling(cap_pairs))
    bw = 100 * (1 - per_doubling(bw_pairs))
    return dict(cap_pct_per_doubling=cap, bw_pct_per_doubling=bw, ratio=cap / bw)
