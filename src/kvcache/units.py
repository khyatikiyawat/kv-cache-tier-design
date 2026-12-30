"""Units: the one place bytes, tokens, GiB and GB/s are converted.

Convention (paper and repo alike):
  capacity   binary  -- GiB = 2**30 B, TiB = 2**40 B. The paper prints these as "GB"/"TB".
  bandwidth  decimal -- GB/s = 10**9 B/s.
So the 44 GB KV budget is 44 GiB = 240,298 tokens at 192 KiB/token, and the break-even
bandwidth 196,608 B/token x 14,000 token/s is 2.75 GB/s (= 2.56 GiB/s).

Cache simulations count blocks; tokens = blocks x block_tokens; bytes = tokens x KV bytes
per token, which only a ModelConfig knows. No other module divides by 1024**3 or 1e9.
"""
GIB = 2 ** 30
TIB = 2 ** 40
GB = 10 ** 9                      # for bandwidth only

DISCLAIMER = ("Capacities are binary (1 GB = 2^30 B, 1 TB = 2^40 B), as in the paper; "
              "bandwidths are decimal (1 GB/s = 10^9 B/s).")


def gib_to_tokens(gib, bytes_per_token):
    """Whole tokens that fit in `gib` GiB of KV cache."""
    return int(gib * GIB // bytes_per_token)


def tokens_to_gib(tokens, bytes_per_token):
    return tokens * bytes_per_token / GIB


def blocks_to_gib(blocks, block_tokens, bytes_per_token):
    return blocks * block_tokens * bytes_per_token / GIB


def tokens_to_blocks(tokens, block_tokens):
    """A cache of `tokens` tokens holds floor(tokens / block_tokens) whole blocks; 0 stays 0."""
    return 0 if tokens <= 0 else max(1, int(tokens // block_tokens))


def gib_to_blocks(gib, block_tokens, bytes_per_token):
    return tokens_to_blocks(gib_to_tokens(gib, bytes_per_token), block_tokens)


def gbs_to_bytes_per_s(gbs):
    return gbs * GB


def bytes_per_s_to_gbs(bps):
    return bps / GB


def fmt_cap(gib):
    """Capacity as the paper prints it: "GB" below 1000 GiB, else "TB" (2 s.f., 1 decimal from 10 TiB)."""
    if gib < 1000:
        return f"{gib:.0f} GB"
    tib = gib / 1024
    return f"{tib:.2g} TB" if gib < 10240 else f"{tib:.1f} TB"


def fmt_count(x):
    """Counts as Table I prints them: 11.5 k, 172.8 k, 893."""
    return f"{x / 1000:.1f} k" if x >= 1000 else f"{x:.0f}"


def fmt_span(seconds):
    return f"{seconds / 3600:.1f} h" if seconds >= 5400 else f"{seconds / 60:.0f} min"
