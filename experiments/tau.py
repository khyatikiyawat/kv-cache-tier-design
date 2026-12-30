"""Sec. IV, "What each tier must hold": the tau-footprint and the share of reuses it serves
for each horizon tau. With tau = inf it is the reuse footprint of Table I.

The footprint counts live blocks only, those that will be reused within tau. It is an
oracle lower bound, not the size at which LRU serves the same reuses: LRU also retains dead
blocks, and the capacity it needs is in Table I. On a per-session clock (the coding agent)
the footprint is the median over sessions.

    python experiments/tau.py [--traces a,b] [--jobs 8]   -> results/tau.csv
"""
from kvcache import footprint, io, units


def horizons(name):
    model, _ = io.model_and_hardware()
    s = io.load_stream(name)
    g = lambda blocks: units.blocks_to_gib(blocks, s.block_tokens, model.kv_bytes_per_token)  # noqa: E731
    out = []
    for tau in io.paper()["tau"]["horizons_s"]:
        fp = footprint.tau_footprint(s, tau)
        out.append(dict(trace=name, tau_s=tau, footprint_gib=g(fp["peak_blocks"]),
                        footprint_max_gib=g(fp["peak_blocks_max"]), share_of_reuses=fp["share"]))
    return out


if __name__ == "__main__":
    args = io.cli(__doc__)
    io.write_csv(args.results / "tau.csv",
                 [r for rs in io.parallel_map(horizons, args.traces, args.jobs) for r in rs])
