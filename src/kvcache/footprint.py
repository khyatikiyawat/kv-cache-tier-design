"""Reuse footprint and the horizon tau (paper Sec. II, "Reuse footprint and the horizon").

A block's reuse time is the wall-clock gap from one access to its next. For a horizon
tau, a block is live from an access until its next access if that next access arrives
within tau. The tau-footprint is the peak number of blocks live at once: the capacity an
oracle needs to serve every reuse within tau, storing each block only while it is live.
With tau unbounded it is the reuse footprint, the minimum capacity at which any policy
captures all achievable reuse. LRU needs more than the tau-footprint because it also
retains dead blocks, those past their last access or not reused within tau.

Traces with a per-session clock (the coding agent) are measured per session and
summarised by the median and maximum over sessions; reuse shares are pooled.
"""
import numpy as np


def gaps_to_next(keys, ts):
    """Seconds from each access to the next access of the same block; inf if none."""
    order = np.argsort(keys, kind="stable")
    sk, st = keys[order], ts[order]
    same = sk[1:] == sk[:-1]
    g = np.full(len(keys), np.inf)
    g[order[:-1]] = np.where(same, st[1:] - st[:-1], np.inf)
    return g


def live(ts, gaps, tau_s):
    """(peak blocks live at once, reuses within tau). Intervals (t, t + gap] with gap <= tau."""
    m = np.isfinite(gaps) & (gaps <= tau_s)
    k = int(m.sum())
    if k == 0:
        return 0, 0
    s = ts[m]
    t = np.concatenate([s, s + gaps[m]])
    d = np.concatenate([np.ones(k, np.int32), -np.ones(k, np.int32)])
    o = np.lexsort((d, t))               # by time; at a tie the end (-1) first
    return int(np.cumsum(d[o]).max()), k


def tau_footprint(stream, tau_s):
    """dict(peak_blocks, peak_blocks_max, reuses_within, n_reuse, share).

    peak_blocks is the footprint (median over sessions on a per-session clock)."""
    if stream.trace.clock == "global":
        g = gaps_to_next(stream.keys, stream.ts)
        peak, cnt = live(stream.ts, g, tau_s)
        n_reuse = int(np.isfinite(g).sum())
        return dict(peak_blocks=peak, peak_blocks_max=peak, reuses_within=cnt, n_reuse=n_reuse,
                    share=cnt / n_reuse)
    peaks, cnt_tot, reuse_tot = [], 0, 0
    for _, a, b in stream.session_slices():
        keys, ts = stream.keys[a:b], stream.ts[a:b]
        g = gaps_to_next(keys, ts)
        n_reuse = int(np.isfinite(g).sum())
        if n_reuse == 0 or ts.max() <= ts.min():
            continue
        peak, cnt = live(ts, g, tau_s)
        peaks.append(peak)
        cnt_tot += cnt
        reuse_tot += n_reuse
    return dict(peak_blocks=float(np.percentile(peaks, 50)), peak_blocks_max=max(peaks),
                reuses_within=cnt_tot, n_reuse=reuse_tot, share=cnt_tot / reuse_tot)
