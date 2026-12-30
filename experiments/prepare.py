"""Parse every trace into its access stream and compute its LRU stack distances, once.

Both are cached under data/cache/ and reused by every experiment.

    python experiments/prepare.py [--traces a,b] [--jobs 8]
"""
import time

from kvcache import io


def prepare(name):
    t = time.time()
    s = io.load_stream(name)
    d = io.stack_distances(name)
    print(f"{name:16s} {len(s.trace.requests):>8,} requests {s.n:>12,} accesses "
          f"{(d >= 0).sum() / s.n:.4f} achievable  [{time.time() - t:.0f}s]", flush=True)


if __name__ == "__main__":
    args = io.cli(__doc__)
    io.parallel_map(prepare, args.traces, args.jobs)
