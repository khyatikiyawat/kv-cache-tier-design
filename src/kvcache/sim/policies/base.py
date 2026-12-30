"""The policy interface every cache policy implements, and the registry experiments use.

A policy sees one block access at a time and answers hit or miss; on a miss it inserts
the block and decides what to evict.

  prepare(stream)            once before the replay; oracles read the future here (Belady)
  access(a) -> bool          per access; must update the policy's own state
  occupancy()                resident blocks now

The replay reuses ONE Access object for the whole stream (it is updated in place, which
keeps a 15 M-access replay fast); copy any field you need to keep.
"""


class Access:
    __slots__ = ("key", "i", "req")

    def __init__(self):
        self.key = self.i = self.req = None
        # key: dense block id; i: index in the stream; req: the Request (session_id, ...)


class Policy:
    name = None
    needs_sessions = False    # True: only runs on traces that record sessions

    def __init__(self, capacity_blocks):
        self.capacity = capacity_blocks

    def prepare(self, stream):
        pass

    def access(self, a):
        raise NotImplementedError

    def occupancy(self):
        raise NotImplementedError


REGISTRY = {}


def register(cls):
    REGISTRY[cls.name] = cls
    return cls


def make(name, **kwargs):
    try:
        return REGISTRY[name](**kwargs)
    except KeyError:
        raise KeyError(f"unknown policy {name!r}; registered: {sorted(REGISTRY)}") from None
