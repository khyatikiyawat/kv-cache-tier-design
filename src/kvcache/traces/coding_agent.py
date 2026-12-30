"""Coding-agent trace (CacheWise; github.com/cachewise-project/cachewise-coding-traces).

80 Claude Code sessions, one transcript JSONL per session under project_*/session_*.jsonl.
One Request per LLM API call (distinct requestId): Claude Code writes several assistant
entries for one call (text, then tool_use) that share requestId and usage counters.

  prompt length = input_tokens + cache_creation_input_tokens + cache_read_input_tokens
  a `compact_boundary` system entry starts a new prefix epoch (the client compacted)
  API-error placeholders (model "<synthetic>") are dropped

The trace has no block hashes and no global clock: blocks are derived downstream from
the growth of each session's prompt (kvcache.traces.stream), and arrival_s is seconds
since the session's first call.
"""
import datetime as dt
import glob
import json
import os

from kvcache.traces.schema import Request


def _ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def _load_session(path, sid):
    epoch, calls = 0, {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("type") == "system" and d.get("subtype") == "compact_boundary":
                epoch += 1
                continue
            if d.get("type") != "assistant":
                continue
            m = d.get("message") or {}
            if m.get("model") == "<synthetic>" or d.get("isApiErrorMessage"):
                continue
            u = m.get("usage") or {}
            it, cc, cr = (u.get(k) for k in ("input_tokens", "cache_creation_input_tokens",
                                             "cache_read_input_tokens"))
            if it is None or cc is None or cr is None:
                continue
            rid = d.get("requestId") or f"mid:{m.get('id')}:{d.get('uuid')}"
            c = calls.get(rid)
            if c is None:
                calls[rid] = dict(prompt=it + cc + cr, out=u.get("output_tokens") or 0,
                                  ts=_ts(d["timestamp"]), epoch=epoch)
            else:
                c["out"] = max(c["out"], u.get("output_tokens") or 0)
    if not calls:
        return []
    t0 = min(c["ts"] for c in calls.values())
    return [Request(request_id=f"{sid}:{i}",
                    arrival_s=(c["ts"] - t0).total_seconds(),
                    input_tokens=c["prompt"],
                    output_tokens=c["out"],
                    block_ids=None,
                    session_id=sid,
                    turn=i + 1,
                    prefix_epoch=c["epoch"])
            for i, c in enumerate(calls.values())]


def load(root):
    out = []
    for path in sorted(glob.glob(os.path.join(root, "project_*", "session_*.jsonl"))):
        if os.path.getsize(path) == 0:
            continue
        sid = (f"{os.path.basename(os.path.dirname(path))}/"
               f"{os.path.splitext(os.path.basename(path))[0]}")
        out.extend(_load_session(path, sid))
    return out
