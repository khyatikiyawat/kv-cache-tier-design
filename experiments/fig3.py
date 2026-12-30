"""Fig. 3: mean TTFT on BL coder with the KV budget in HBM plus an inclusive second tier,
over the tier's capacity and bandwidth (paper Sec. V).

The cache is replayed once per tier capacity; bandwidth only prices the counters with
Eq. (1). The 2.75 GB/s column is the break-even bandwidth, where a tier of any capacity
leaves TTFT unchanged.

    python experiments/fig3.py [--traces bl_coder] [--jobs 6]   -> results/fig3.csv
"""
import sys

from kvcache import config, io, ttft, units
from kvcache.sim import hierarchy


def cell_counters(tier_gib):
    cfg = io.paper()["fig3"]
    model, hw = io.model_and_hardware()
    s = io.load_stream(cfg["trace"])
    b, bpt = s.block_tokens, model.kv_bytes_per_token
    c = hierarchy.simulate(s, units.gib_to_blocks(config.kv_budget_gib(model, hw), b, bpt),
                           units.gib_to_blocks(tier_gib, b, bpt))
    print(f"tier {tier_gib:>6} GiB  hit {c.hitrate:.4f}  requests using the tier {c.req_touch1:,}", flush=True)
    return c


if __name__ == "__main__":
    args = io.cli(__doc__)
    cfg = io.paper()["fig3"]
    if cfg["trace"] not in args.traces:
        print(f"skip fig3: it replays {cfg['trace']}, which --traces leaves out")
        sys.exit()
    model, hw = io.model_and_hardware()
    b = io.trace_specs()[cfg["trace"]]["block_tokens"]
    rows = []
    for g, c in zip(cfg["tier_gib"], io.parallel_map(cell_counters, cfg["tier_gib"], args.jobs)):
        for bw in cfg["bw_gbs"]:
            rows.append(dict(trace=cfg["trace"], tier_gib=g, bw_gbs=bw,
                             ttft_ms=1e3 * ttft.mean_ttft_s(c, model, hw, b, bw_gbs=bw),
                             n_requests=c.n_requests, hit0=c.hit0, hit1=c.hit1, miss=c.miss,
                             req_touch1=c.req_touch1))
    io.write_csv(args.results / "fig3.csv", rows)
