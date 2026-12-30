"""Cache policies. Importing this package registers every policy by name."""
from kvcache.sim.policies import belady, classic, session_lfu  # noqa: F401  (registers)
from kvcache.sim.policies.base import REGISTRY, Access, Policy, make, register  # noqa: F401
