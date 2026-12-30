"""Table I: trace shape, achievable reuse, blocks accessed once, the LRU capacity that
captures 50/90/100 % of the achievable reuse, and the reuse footprint.

    python experiments/table1.py [--traces a,b] [--jobs 8]
    -> results/table1.csv  (unrounded: GiB, seconds, fractions)
       results/table1.md   (rounded, laid out as in the paper)
"""
import math

from kvcache import footprint, io, stats, units
from kvcache.sim.stack_distance import LRUProfile


def row(name):
    model, _ = io.model_and_hardware()
    bpt = model.kv_bytes_per_token
    s = io.load_stream(name)
    b = s.block_tokens
    r = stats.shape(s)
    prof = LRUProfile(io.stack_distances(name))
    r["achievable_reuse"] = prof.ceiling
    for f in io.paper()["table1"]["fractions_of_ceiling"]:
        r[f"lru_cap{round(f * 100)}_gib"] = units.blocks_to_gib(prof.capacity_for_fraction(f), b, bpt)
    fp = footprint.tau_footprint(s, math.inf)
    r["footprint_gib"] = units.blocks_to_gib(fp["peak_blocks"], b, bpt)
    r["footprint_max_gib"] = units.blocks_to_gib(fp["peak_blocks_max"], b, bpt)
    print(f"{name:16s} ceiling {prof.ceiling:.4f}  LRU 100% {r['lru_cap100_gib']:9.1f} GiB  "
          f"footprint {r['footprint_gib']:7.1f} GiB", flush=True)
    return r


def markdown(rows):
    head = ("| trace | T | requests | sessions | turns med (max) | prompt med (max) | output med (max) "
            "| span | achievable reuse | blocks accessed once | LRU 50 % | LRU 90 % | LRU 100 % | footprint |")
    out = [head, "|" + "---|" * 14]
    for r in rows:
        sess = units.fmt_count(r["sessions"]) if r["sessions"] else "--"
        turns = f"{r['turns_med']:.0f} ({units.fmt_count(r['turns_max'])})" if r["turns_med"] else "--"
        span = units.fmt_span(r["span_s"]) + (" (median per session)" if r["trace"] == "coding_agent" else "")
        out.append(
            f"| {r['label']} | {r['block_tokens']:.0f} | {units.fmt_count(r['requests'])} | {sess} | {turns} "
            f"| {units.fmt_count(r['prompt_med'])} ({units.fmt_count(r['prompt_max'])}) "
            f"| {units.fmt_count(r['output_med'])} ({units.fmt_count(r['output_max'])}) | {span} "
            f"| {r['achievable_reuse'] * 100:.1f} % | {r['blocks_once_frac'] * 100:.0f} % "
            f"| {units.fmt_cap(r['lru_cap50_gib'])} | {units.fmt_cap(r['lru_cap90_gib'])} "
            f"| {units.fmt_cap(r['lru_cap100_gib'])} | {units.fmt_cap(r['footprint_gib'])} |")
    return "\n".join(out) + f"\n\n{units.DISCLAIMER}\n"


if __name__ == "__main__":
    args = io.cli(__doc__)
    rows = io.parallel_map(row, args.traces, args.jobs)
    io.write_csv(args.results / "table1.csv", rows)
    with io.atomic(args.results / "table1.md") as tmp:
        tmp.write_text(markdown(rows))
