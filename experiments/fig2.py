"""Fig. 2: LRU hit-ratio curves, normalised to each trace's achievable reuse.

The capacity grid is in tokens (2^k tokens, plus the KV budget), so it does not depend on
the model; the GiB column follows from the model's KV bytes per token.

    python experiments/fig2.py [--traces a,b] [--jobs 8]   -> results/fig2_mrc.csv
"""
from kvcache import config, io, units
from kvcache.sim.stack_distance import LRUProfile


def grid():
    cfg = io.paper()["fig2"]
    model, hw = io.model_and_hardware()
    toks = [2 ** k for k in range(cfg["log2_tokens_min"], cfg["log2_tokens_max"] + 1)]
    return sorted(toks + [config.kv_budget_tokens(model, hw)])


def rows(name):
    model, _ = io.model_and_hardware()
    b = io.trace_specs()[name]["block_tokens"]
    prof = LRUProfile(io.stack_distances(name))
    out = []
    for tok in grid():
        h = prof.hitrate(units.tokens_to_blocks(tok, b))
        out.append(dict(trace=name, cap_tokens=tok,
                        cap_gib=units.tokens_to_gib(tok, model.kv_bytes_per_token),
                        lru_hitrate=h, frac_of_ceiling=h / prof.ceiling))
    return out


if __name__ == "__main__":
    args = io.cli(__doc__)
    io.write_csv(args.results / "fig2_mrc.csv",
                 [r for rs in io.parallel_map(rows, args.traces, args.jobs) for r in rs])
