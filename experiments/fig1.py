"""Fig. 1 and Sec. III: hit rate at the KV budget under LRU, online policies and Belady,
against the achievable reuse; and FIFO against LRU at every capacity.

Online hit rates follow vLLM's prefix-contiguous rule (kvcache.sim.replay: only hits before
a request's first miss count). LRU, read off stack distances, is contiguous by construction
on prefix-keyed streams. Belady is its per-block hit rate, an upper bound on the
prefix-contiguous hit rate of any policy (Sec. II).

  policy misses   = Belady - LRU           (what a better policy could recover)
  capacity misses = ceiling - Belady       (what only more capacity recovers)
  best online     = the best of configs/paper.toml [fig1].best_online. Session-scoped LFU
                    (session_lfu) runs only on traces with sessions. best_online_policy names
                    the winner.

    python experiments/fig1.py [--traces a,b] [--jobs 8]
    -> results/fig1_hit_at_budget.csv, results/fig1_fifo_vs_lru.csv
"""
from kvcache import config, io, units
from kvcache.sim import policies, replay
from kvcache.sim.stack_distance import LRUProfile


def at_budget(name):
    cfg = io.paper()["fig1"]
    model, hw = io.model_and_hardware()
    s = io.load_stream(name)
    cap = units.tokens_to_blocks(config.kv_budget_tokens(model, hw), s.block_tokens)
    prof = LRUProfile(io.stack_distances(name))
    has_sessions = s.trace.requests[0].session_id is not None
    r = dict(trace=name, cap_gib=config.kv_budget_gib(model, hw), cap_blocks=cap, ceiling=prof.ceiling)
    for p in cfg["policies"]:
        if p == "lru":
            r[p] = prof.hitrate(cap)                # stack distances: identical to a replay
        elif policies.REGISTRY[p].needs_sessions and not has_sessions:
            r[p] = None
        else:
            res = replay.run(policies.make(p, capacity_blocks=cap), s)
            r[p] = res.hitrate if p == "belady" else res.contiguous_hitrate
        print(f"{name:16s} {p:12s} {r[p] if r[p] is None else round(r[p], 4)}", flush=True)
    best = max((p for p in cfg["best_online"] if r[p] is not None), key=lambda p: r[p])
    r.update(best_online=r[best], best_online_policy=best,
             policy_misses_pp=100 * (r["belady"] - r["lru"]),
             capacity_misses_pp=100 * (r["ceiling"] - r["belady"]))
    return r


def fifo_sweep(name):
    lo, hi, step = io.paper()["fig1"]["fifo_sweep_log2_tokens"]
    model, hw = io.model_and_hardware()
    s = io.load_stream(name)
    prof = LRUProfile(io.stack_distances(name))
    out = []
    for tok in sorted([2 ** k for k in range(lo, hi + 1, step)] + [config.kv_budget_tokens(model, hw)]):
        cap = units.tokens_to_blocks(tok, s.block_tokens)
        fifo = replay.run(policies.make("fifo", capacity_blocks=cap), s)
        out.append(dict(trace=name, cap_tokens=tok, cap_gib=units.tokens_to_gib(tok, model.kv_bytes_per_token),
                        lru=prof.hitrate(cap), fifo=fifo.contiguous_hitrate))
    return out


def task(item):
    kind, name = item
    return at_budget(name) if kind == "budget" else fifo_sweep(name)


if __name__ == "__main__":
    args = io.cli(__doc__)
    res = io.parallel_map(task, [(k, n) for k in ("budget", "fifo") for n in args.traces], args.jobs)
    n = len(args.traces)
    io.write_csv(args.results / "fig1_hit_at_budget.csv", res[:n])
    io.write_csv(args.results / "fig1_fifo_vs_lru.csv", [r for rs in res[n:] for r in rs])
