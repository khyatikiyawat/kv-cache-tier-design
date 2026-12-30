"""Repository paths, config loading, cached streams, CSV helpers and output locations.

Parsing the larger JSON traces takes a minute and stack distances several, so both are
cached under data/cache/ (gitignored) and rebuilt when the raw trace is newer. A file lock
per trace lets parallel experiments share one build.
"""
import csv
import fcntl
import os
import pickle
import tomllib
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from kvcache import config
from kvcache.sim import stack_distance
from kvcache.traces import ADAPTERS
from kvcache.traces.schema import Trace
from kvcache.traces.stream import Stream, build

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"


def load_toml(path):
    with open(ROOT / path, "rb") as f:
        return tomllib.load(f)


def trace_specs():
    """{name: spec} from configs/traces.toml, in Table I order."""
    return load_toml("configs/traces.toml")


def paper():
    return load_toml("configs/paper.toml")


def model_and_hardware(cfg=None):
    cfg = cfg or paper()
    return (config.load_model(ROOT / cfg["model"]), config.load_hardware(ROOT / cfg["hardware"]))


def _raw_mtime(path):
    if path.is_file():
        return path.stat().st_mtime
    return max(p.stat().st_mtime for p in path.rglob("*.jsonl"))


@contextmanager
def _lock(name):
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / f"{name}.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)       # released when the file closes
        yield


@contextmanager
def atomic(path):
    """Yield a temporary path beside `path` and rename it into place on success, so a
    reader never sees a partial file and a failed run leaves the old one intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_stream(name):
    """The access stream of one trace. Requests come back without block_ids (the stream has them)."""
    with _lock(name):
        return _load_stream(name)


def _load_stream(name):
    spec = trace_specs()[name]
    raw = RAW / spec["path"]
    if not raw.exists():
        raise SystemExit(f"{raw.relative_to(ROOT)} is missing: run `make traces` first")
    requests, arrays = CACHE / f"{name}.pkl", CACHE / f"{name}.npz"     # arrays written last
    if requests.exists() and arrays.exists() and arrays.stat().st_mtime > _raw_mtime(raw):
        with open(requests, "rb") as f:
            trace = pickle.load(f)
        a = np.load(arrays)
        return Stream(trace, a["keys"], a["ts"], a["req"])
    reqs = ADAPTERS[spec["family"]](str(raw))
    trace = Trace(name, spec["label"], spec["family"], spec["block_tokens"], spec["clock"], reqs)
    s = build(trace)
    for r in reqs:
        r.block_ids = None
    with atomic(requests) as tmp, open(tmp, "wb") as f:
        pickle.dump(trace, f)
    with atomic(arrays) as tmp:
        np.savez(tmp, keys=s.keys, ts=s.ts, req=s.req)
    return s


def stack_distances(name):
    """Cached LRU stack distances of one trace's stream (kvcache.sim.stack_distance)."""
    path = CACHE / f"{name}.sd.npy"
    with _lock(name):
        s = _load_stream(name)
        if path.exists() and path.stat().st_mtime >= (CACHE / f"{name}.npz").stat().st_mtime:
            return np.load(path)
        d = stack_distance.stack_distances(s.keys)
        with atomic(path) as tmp:
            np.save(tmp, d)
        return d


def parallel_map(fn, items, jobs=1):
    """[fn(x) for x in items], in a process pool when jobs > 1; results in input order."""
    if jobs <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    from multiprocessing import get_context
    with get_context("fork").Pool(min(jobs, len(items))) as pool:
        return pool.map(fn, items, chunksize=1)


def cli(doc):
    """Common arguments: --traces (default: all) and --jobs. Returns traces in Table I order
    and the directories to write to.

    A run on a subset of the traces writes to partial/<trace+trace>/ instead of results/ and
    figures/, so it can neither overwrite the full set nor mix with it."""
    import argparse
    every = list(trace_specs())
    p = argparse.ArgumentParser(description=doc.strip().splitlines()[0])
    p.add_argument("--traces", default=",".join(every), help="comma-separated trace names")
    p.add_argument("--jobs", type=int, default=1, help="worker processes")
    a = p.parse_args()
    chosen = set(a.traces.split(","))
    if chosen - set(every):
        p.error(f"unknown traces {sorted(chosen - set(every))}; choose from {every}")
    a.traces = [n for n in every if n in chosen]
    out = ROOT if a.traces == every else ROOT / "partial" / "+".join(a.traces)
    a.results, a.figures = out / "results", out / "figures"
    return a


def write_csv(path, rows):
    with atomic(path) as tmp, open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))
