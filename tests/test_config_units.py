import pytest

from kvcache import config, io, units


@pytest.fixture(scope="module")
def mh():
    return io.model_and_hardware()


def test_baseline_numbers(mh):
    model, hw = mh
    assert model.kv_bytes_per_token == 196_608                       # 192 KiB/token
    assert config.kv_budget_gib(model, hw) == 44.0
    assert config.kv_budget_tokens(model, hw) == 240_298
    assert config.prefill_tok_s(model, hw) == 14_000
    assert round(config.roofline_prefill_tok_s(model, hw)) == 14_129
    assert config.break_even_bw_gbs(model, hw) == pytest.approx(2.752512)


def test_unit_round_trips():
    bpt = 196_608
    assert units.gib_to_tokens(44, bpt) == 240_298
    assert units.tokens_to_gib(240_298, bpt) == pytest.approx(44, abs=1e-3)
    assert units.gib_to_blocks(44, 16, bpt) == 15_018
    assert units.tokens_to_blocks(0, 16) == 0
    assert bpt * 14_000 / units.GB == pytest.approx(2.75, abs=0.005)    # GB/s
    assert bpt * 14_000 / units.GIB == pytest.approx(2.56, abs=0.005)   # GiB/s


@pytest.mark.parametrize("gib, text", [(19.03, "19 GB"), (762.8, "763 GB"), (1013, "0.99 TB"),
                                       (2969.6, "2.9 TB"), (14933, "14.6 TB"), (1184.7, "1.2 TB")])
def test_fmt_cap_matches_table1(gib, text):
    assert units.fmt_cap(gib) == text
