"""Model and hardware configuration: everything the analysis knows about bytes and time.

Hit rates, stack distances and footprints are computed in blocks and tokens and need
neither config. A ModelConfig turns tokens into bytes (KV bytes per token); a
HardwareConfig turns bytes into seconds (prefill rate, tier bandwidth and latency) and
fixes the KV budget. Paper Sec. II, "Baseline Model and Hardware".
"""
import tomllib
from dataclasses import dataclass

from kvcache import units


@dataclass(frozen=True)
class ModelConfig:
    name: str
    params_b: float           # parameters, billions
    layers: int
    kv_heads: int
    head_dim: int
    dtype_bytes: int
    weights_gib: float

    @property
    def kv_bytes_per_token(self):
        """2 (K and V) x dtype x layers x KV heads x head dim."""
        return 2 * self.dtype_bytes * self.layers * self.kv_heads * self.head_dim


@dataclass(frozen=True)
class Tier:
    name: str
    bw_gbs: float             # effective bandwidth to the GPU, GB/s
    lat_s: float              # end-to-end latency, charged once per request that uses the tier


@dataclass(frozen=True)
class HardwareConfig:
    name: str
    hbm_gib: float
    activations_gib: float
    peak_tflops: float
    mfu: float
    tier: Tier
    prefill_tok_s: float | None = None   # overrides the roofline when set


def load_model(path):
    with open(path, "rb") as f:
        return ModelConfig(**tomllib.load(f))


def load_hardware(path):
    with open(path, "rb") as f:
        d = tomllib.load(f)
    return HardwareConfig(tier=Tier(**d.pop("tier")), **d)


def kv_budget_gib(model, hw):
    """HBM left for the KV cache after weights and activations."""
    kv = hw.hbm_gib - model.weights_gib - hw.activations_gib
    if kv <= 0:
        raise ValueError(f"{model.name} does not fit on {hw.name} ({kv:.1f} GiB left)")
    return kv


def kv_budget_tokens(model, hw):
    return units.gib_to_tokens(kv_budget_gib(model, hw), model.kv_bytes_per_token)


def roofline_prefill_tok_s(model, hw):
    """Linear-layer roofline: peak FLOP/s x MFU / (2 FLOPs per parameter per token)."""
    return hw.peak_tflops * 1e12 * hw.mfu / (2 * model.params_b * 1e9)


def prefill_tok_s(model, hw):
    return hw.prefill_tok_s if hw.prefill_tok_s is not None else roofline_prefill_tok_s(model, hw)


def break_even_bw_gbs(model, hw):
    """Bandwidth at which fetching a block takes as long as recomputing it: B/T x R_prefill.
    Independent of block size, since B/T is the KV bytes per token."""
    return units.bytes_per_s_to_gbs(model.kv_bytes_per_token * prefill_tok_s(model, hw))
