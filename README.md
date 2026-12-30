# Trace-Driven Analysis for KV Cache Tier Design

Khyati Kiyawat, Gongjin Sun, Caroline Kahn, and Kevin Skadron.
Accepted at IEEE Computer Architecture Letters.

LLM servers keep the KV cache of earlier requests so that later requests can skip recomputing the
context they share. These caches outgrow GPU memory and spill into a slower tier such as host DRAM,
CXL memory or flash. This paper asks what that tier needs more: capacity or bandwidth. It replays 8
public serving traces, 7 of which reuse more KV than fits in GPU memory. On those 7, doubling the
tier's capacity lowers time to first token (TTFT) 4.0-6.2x more than doubling its bandwidth, and
LRU eviction needs 3-77x the capacity of an oracle to capture all the reuse.

This repository has the trace-driven cache simulator, the analytical TTFT model and the scripts
behind Table I, Figures 1-3 and Sections III-V. The paper's validation against vLLM on H100
hardware is not included.

## Setup

Python 3.11 or newer, `make`, `bash`, `curl` and `tar`. Tested on Linux with Python 3.12.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
make test            # synthetic streams, offline, seconds
make plots           # redraw the figures from the included CSVs, offline
```

To recompute everything from the raw traces:

```bash
make traces          # download the 8 traces (about 330 MB) and check their sha256
make all JOBS=8      # JOBS = worker processes
```

Parsed traces and stack distances are cached in `data/cache/`, and `make clean` removes them.
Lower `JOBS` if memory is short: the largest trace, BL coder, has 15.5 million block accesses,
and each worker loads its own copy of the trace it replays.

## What reproduces what

| Paper | Command | Output |
|---|---|---|
| Table I | `make table1` | `results/table1.csv` (unrounded), `results/table1.md` |
| Fig. 1, Sec. III | `make fig1` | `results/fig1_hit_at_budget.csv`, `results/fig1_fifo_vs_lru.csv`, `figures/fig1.pdf` |
| Fig. 2 | `make fig2` | `results/fig2_mrc.csv`, `figures/fig2.pdf` |
| Sec. IV | `make tau` | `results/tau.csv` |
| Fig. 3 | `make fig3` | `results/fig3.csv`, `figures/fig3.pdf` |
| Sec. V, 7 traces | `make doubling` | `results/doubling.csv`, `results/doubling_cells.csv` |

`make plots` redraws all three figures from `results/` without touching the traces.

`make fig2 TRACES=bl_thinking,mc_synthetic` runs some of the traces (names in
`configs/traces.toml`) and writes to `partial/bl_thinking+mc_synthetic/`, so a partial run never
changes `results/` or `figures/`. Fig. 3 uses BL coder alone and is skipped when `TRACES` leaves
it out.

### Fig. 1: the "best online" bar

The bar is the best of LFU (`lfu`), session-scoped LFU (`session_lfu`) and 2Q (`twoq`) on each
trace. Session-scoped LFU evicts the least frequently used block of the least recently active
session. It gives the bar on Coding-agent and BL thinking, where plain LFU does much worse (hit
rates of 0.02 and 0.04). `fig1_hit_at_budget.csv` lists every policy, and its `best_online_policy`
column names the one plotted. `session_lfu` is blank for the three Mooncake traces, which record no sessions.

## Traces

The traces are not redistributed here. `make traces` downloads them from their public sources, at
pinned commits and without an account, and checks them against `data/MANIFEST`.

| Traces | Source | License at the source |
|---|---|---|
| BL coder, BL thinking, BL traceA, BL traceB | [Qwen-Bailian anonymous dataset](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon), Alibaba Cloud | Apache-2.0 |
| MC conversation, MC synthetic, MC toolagent | [Mooncake](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release), FAST '25 release | Apache-2.0 |
| Coding-agent (80 Claude Code sessions) | [CacheWise coding traces](https://github.com/cachewise-project/cachewise-coding-traces) | none stated; ask its authors before reusing the data |

## Assumptions

- **Units.** Capacity is binary and bandwidth is decimal. As in the paper, "44 GB" is 44 x 2^30 B
  and "192 KB" is 192 x 2^10 B, while "55 GB/s" is 55 x 10^9 B/s. CSV columns say `gib` and `gbs`.
- **Model and hardware.** Qwen2.5-14B-Instruct-1M in BF16 on one 80 GB H100. A token's KV takes
  2 x 2 B x 48 layers x 8 KV heads x 128 = 192 KB. Weights (28 GB) and activations (8 GB) leave a
  44 GB KV budget. Prefill runs at 14,000 tokens/s: 989 TFLOP/s of dense BF16 compute at 40%
  utilization and 2 FLOPs per parameter per token. This omits attention's quadratic cost.
- **Blocks.** 512 tokens for Mooncake and Coding-agent, 16 for Bailian. A block is identified by
  its own hash and its whole prefix, as in vLLM. The Coding-agent trace has no hashes, so its
  blocks follow from the growth of each session's prompt. Its sessions are replayed one at a time
  and share nothing.
- **Cache.** Every accessed block is inserted. Only hits before a request's first miss count.
  LRU is computed exactly at every capacity from stack distances. Belady's optimum is its
  per-block hit rate, an upper bound on the prefix-contiguous one.
- **tau-footprint.** The peak size of the live blocks, those that will be reused within tau. LRU
  also retains dead blocks, so it needs more than this.
- **TTFT, Eq. (1).** Blocks from the second tier pay bytes / bandwidth, plus the tier's latency
  once per request. Recomputed blocks pay tokens / prefill rate. HBM hits are free. Requests run
  one at a time, without queueing, software overhead or write cost. The second tier is inclusive
  and managed by LRU.
- **Capacity against bandwidth, Sec. V.** Each trace is swept over tier capacities that double
  from 44 GB up to the capacity at which LRU captures all achievable reuse, and over 12, 25, 55,
  450 and 900 GB/s, all above the 2.75 GB/s break-even bandwidth. The reduction per doubling is
  100 (1 - g), where g is the geometric mean over the sweep of the TTFT ratio per doubling.
  Coding-agent fits in the KV budget and is left out.

Hardware, model and sweep settings are in `configs/`. All unit conversions are in
`src/kvcache/units.py`.

## Layout

```
configs/       model, hardware, traces, sweep settings
experiments/   one script per result, plus plot.py
src/kvcache/   trace adapters, cache simulator, footprint, TTFT model
tests/         unit tests on synthetic streams
results/       generated CSVs and table1.md
figures/       generated PDFs
```

## License and citation

The code is under the MIT license ([LICENSE](LICENSE)). The traces remain under the terms of their
sources.

```bibtex
@article{kiyawat-kv-tier-design,
  title   = {Trace-Driven Analysis for {KV} Cache Tier Design},
  author  = {Kiyawat, Khyati and Sun, Gongjin and Kahn, Caroline and Skadron, Kevin},
  journal = {IEEE Computer Architecture Letters},
  note    = {Accepted, to appear}
}
```
