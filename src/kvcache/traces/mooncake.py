"""Mooncake traces (github.com/kvcache-ai/Mooncake, FAST'25).

One JSON object per line: timestamp (ms from trace start), input_length, output_length,
hash_ids (512-token blocks). No session, turn or type fields exist.
"""
import json

from kvcache.traces.schema import Request


def load(path):
    with open(path) as f:
        raw = [json.loads(line) for line in f if line.strip()]
    return [Request(request_id=str(i),
                    arrival_s=d["timestamp"] / 1000.0,
                    input_tokens=int(d["input_length"]),
                    output_tokens=int(d["output_length"]),
                    block_ids=d["hash_ids"])
            for i, d in enumerate(raw)]
