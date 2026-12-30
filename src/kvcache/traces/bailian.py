"""Qwen-Bailian traces (Alibaba Cloud, github.com/alibaba-edu/qwen-bailian-usagetraces-anon).

One JSON object per line:
  chat_id, parent_chat_id (-1 for a root), timestamp (s from window start),
  input_length, output_length, type, turn, hash_ids (16-token blocks; a salted hash of the
  block's own tokens per the dataset README: prefix-chained in practice on coder and thinking,
  not on traceA and traceB, so kvcache.traces.stream keys each block by its whole prefix).
Sessions are rebuilt by following parent_chat_id to the root.
"""
import json

from kvcache.traces.schema import Request


def _roots(parent):
    """chat_id -> root chat_id, iteratively with memoisation."""
    root = {}
    for start in parent:
        path, cur = [], start
        while True:
            if cur in root:
                r = root[cur]
                break
            p = parent.get(cur, -1)
            if p == -1 or p not in parent:
                r = cur
                break
            path.append(cur)
            cur = p
        for node in path:
            root[node] = r
        root[start] = r
    return root


def load(path):
    with open(path) as f:
        raw = [json.loads(line) for line in f if line.strip()]
    root = _roots({d["chat_id"]: d["parent_chat_id"] for d in raw})
    return [Request(request_id=str(d["chat_id"]),
                    arrival_s=float(d["timestamp"]),
                    input_tokens=int(d["input_length"]),
                    output_tokens=int(d["output_length"]),
                    block_ids=d["hash_ids"],
                    session_id=f"s{root[d['chat_id']]}",
                    turn=int(d["turn"]))
            for d in raw]
