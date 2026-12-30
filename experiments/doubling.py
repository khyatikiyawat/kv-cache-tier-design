"""Sec. V: % TTFT drop per doubling of tier capacity and of tier bandwidth, per trace.

Each trace is swept on its own ladder: second-tier capacity from the KV budget, doubling,
up to the trace's LRU full-capture capacity (Table I's 100 % column), the last rung being
that capacity itself (it replaces the previous rung if within 1.25x of it). The first rung
adds no reach over HBM alone, because the hierarchy is inclusive. Bandwidths at or below the
break-even are left out: there a hit costs as much as a miss, so capacity cannot matter.

The per-doubling figure of an axis pools every step on it, at every value of the other
axis: g = exp(sum ln(T_hi / T_lo) / sum log2 factor), reported as 100 (1 - g) % (kvcache.ttft).
The steps telescope, so g is the geometric mean of the end-to-end TTFT ratios, each to the
power 1 / (number of doublings), as Sec. V defines it. `ratio` is capacity over bandwidth,
and the last row of doubling.csv is its geometric mean over the traces run.

    python experiments/doubling.py [--traces a,b] [--jobs 8]
    -> results/doubling_cells.csv, results/doubling.csv
"""
import math
import sys

from kvcache import config, io, ttft, units
from kvcache.sim import hierarchy
from kvcache.sim.stack_distance import LRUProfile


def ladder(full_capture_gib, budget_gib):
    caps, g = [], float(budget_gib)
    while g < full_capture_gib:
        caps.append(g)
        g *= 2
    if not caps:
        return []
    if full_capture_gib / caps[-1] < 1.25:
        caps[-1] = full_capture_gib
    else:
        caps.append(full_capture_gib)
    return caps


def full_capture_gib(name):
    """The capacity at which LRU captures all achievable reuse (Table I, 100 %)."""
    model, _ = io.model_and_hardware()
    blocks = LRUProfile(io.stack_distances(name)).capacity_for_fraction(1.0)
    return units.blocks_to_gib(blocks, io.trace_specs()[name]["block_tokens"], model.kv_bytes_per_token)


def rung(item):
    name, tier_gib = item
    model, hw = io.model_and_hardware()
    s = io.load_stream(name)
    b, bpt = s.block_tokens, model.kv_bytes_per_token
    c = hierarchy.simulate(s, units.gib_to_blocks(config.kv_budget_gib(model, hw), b, bpt),
                           units.gib_to_blocks(tier_gib, b, bpt))
    print(f"{name:16s} tier {tier_gib:>9.1f} GiB  hit {c.hitrate:.4f}", flush=True)
    return c


if __name__ == "__main__":
    args = io.cli(__doc__)
    cfg = io.paper()["doubling"]
    model, hw = io.model_and_hardware()
    names = [n for n in args.traces if n not in cfg["skip"]]
    if not names:
        print("skip doubling: the chosen traces fit the KV budget and need no second tier")
        sys.exit()
    full = dict(zip(names, io.parallel_map(full_capture_gib, names, args.jobs)))
    ladders = {n: ladder(full[n], config.kv_budget_gib(model, hw)) for n in names}
    items = [(n, g) for n in names for g in ladders[n]]
    counters = dict(zip(items, io.parallel_map(rung, items, args.jobs)))
    cells, summary = [], []
    for n in names:
        b = io.trace_specs()[n]["block_tokens"]
        grid = {}
        for g in ladders[n]:
            c = counters[(n, g)]
            for bw in cfg["bw_gbs"]:
                grid[(g, bw)] = 1e3 * ttft.mean_ttft_s(c, model, hw, b, bw_gbs=bw)
                cells.append(dict(trace=n, tier_gib=g, bw_gbs=bw, ttft_ms=grid[(g, bw)], hitrate=c.hitrate))
        s = ttft.pooled_slopes(grid, ladders[n], cfg["bw_gbs"])
        summary.append(dict(trace=n, full_capture_gib=full[n], rungs=len(ladders[n]),
                            doublings=math.log2(ladders[n][-1] / ladders[n][0]), **s))
    gm = math.exp(sum(math.log(r["ratio"]) for r in summary) / len(summary))
    io.write_csv(args.results / "doubling_cells.csv", cells)
    io.write_csv(args.results / "doubling.csv", summary + [dict(trace="geomean", ratio=gm)])
