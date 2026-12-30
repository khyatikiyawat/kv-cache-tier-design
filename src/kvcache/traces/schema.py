"""One normalised LLM request, the unit every trace adapter emits.

Fields a trace family cannot supply stay None; nothing is invented.
"""
from dataclasses import dataclass


@dataclass(slots=True)
class Request:
    request_id: str
    arrival_s: float            # seconds; on the trace's global clock, or since session start
    input_tokens: int           # true prompt length
    output_tokens: int
    block_ids: list | None      # observed block hashes; None: derived from prompt growth
    session_id: str | None = None
    turn: int | None = None     # 1-based position in the session
    prefix_epoch: int = 0       # bumps when the client compacts its context (coding agent)


@dataclass
class Trace:
    name: str                   # key in configs/traces.toml
    label: str                  # as printed in the paper
    family: str
    block_tokens: int
    clock: str                  # "global" | "per_session"
    requests: list
