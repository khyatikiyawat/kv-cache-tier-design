"""Trace adapters. Each family module exposes load(path) -> list[Request]."""
from kvcache.traces import bailian, coding_agent, mooncake

ADAPTERS = {"bailian": bailian.load, "mooncake": mooncake.load, "coding_agent": coding_agent.load}
