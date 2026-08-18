"""
Tests for SeaDropReader's decision logic (Phase 4)
Run with: python -m pytest tests/test_seadrop_state.py -s

`evaluate_drop` is deliberately pure — no RPC, no wall clock — so the logic that
decides whether to spend real money is fully testable without a node.
"""

import pytest

from scripts.seadrop_state import (
    PublicDrop,
    SeaDropReader,
    SEADROP_ADDRESS,
    ZERO_ADDRESS,
    evaluate_drop,
)

NOW = 1_800_000_000
GWEI = 10 ** 9
ETH = 10 ** 18


def _drop(**kw):
    """A live public drop: 0.01 ETH, open now, 5 per wallet."""
    defaults = dict(
        mint_price=ETH // 100,
        start_time=NOW - 60,
        end_time=NOW + 3600,
        max_total_mintable_by_wallet=5,
        fee_bps=500,
        restrict_fee_recipients=True,
    )
    defaults.update(kw)
    return PublicDrop(**defaults)


# ============================================================
# Struct decoding
# ============================================================

def test_public_drop_from_tuple_field_order():
    """Field order must match SeaDropStructs.sol exactly — getting startTime and
    endTime the wrong way round would make a live drop look expired."""
    raw = (10_000_000_000_000_000, 1_700_000_000, 1_700_003_600, 5, 500, True)
    drop = PublicDrop.from_tuple(raw)

    assert drop.mint_price == 10_000_000_000_000_000
    assert drop.start_time == 1_700_000_000
    assert drop.end_time == 1_700_003_600
    assert drop.max_total_mintable_by_wallet == 5
    assert drop.fee_bps == 500
    assert drop.restrict_fee_recipients is True


def test_unconfigured_drop_detected():
    assert _drop().is_configured is True
    assert PublicDrop(0, 0, 0, 0, 0, False).is_configured is False


# ============================================================
# Timing
# ============================================================

def test_before_start_returns_wait_with_exact_delta():
    result = evaluate_drop(_drop(start_time=NOW + 900), quantity=1, now=NOW)

    assert result.action == "wait"
    assert result.ok is False
    assert result.seconds_until_start == 900


def test_after_end_aborts():
    result = evaluate_drop(_drop(end_time=NOW - 1), quantity=1, now=NOW)
    assert result.action == "abort"
    assert "ended" in result.reason


def test_unconfigured_drop_aborts():
    result = evaluate_drop(PublicDrop(0, 0, 0, 0, 0, False), quantity=1, now=NOW)
    assert result.action == "abort"
    assert "no public drop" in result.reason


# ============================================================
# Payment — the whole point of reading mintPrice on-chain
# ============================================================

def test_value_is_exactly_price_times_quantity():
    """SeaDrop._checkCorrectPayment demands msg.value == quantity * mintPrice
    exactly; the fee comes out of that, never on top."""
    result = evaluate_drop(_drop(mint_price=ETH // 100), quantity=3, now=NOW)

    assert result.action == "mint"
    assert result.quantity == 3
    assert result.value_wei == 3 * (ETH // 100)


def test_free_mint_has_zero_value():
    result = evaluate_drop(_drop(mint_price=0), quantity=2, now=NOW)
    assert result.action == "mint"
    assert result.value_wei == 0


# ============================================================
# Per-wallet allowance
# ============================================================

def test_exhausted_wallet_allowance_aborts():
    result = evaluate_drop(
        _drop(max_total_mintable_by_wallet=2), quantity=1, minted_by_wallet=2, now=NOW
    )
    assert result.action == "abort"
    assert "already minted" in result.reason


def test_quantity_clamped_to_remaining_allowance():
    """Firing 5 when only 2 are left guarantees a revert; mint the 2."""
    result = evaluate_drop(
        _drop(max_total_mintable_by_wallet=5, mint_price=ETH // 100),
        quantity=5, minted_by_wallet=3, now=NOW,
    )
    assert result.action == "mint"
    assert result.quantity == 2
    assert result.value_wei == 2 * (ETH // 100)      # value follows the clamp


def test_clamp_can_be_disabled():
    result = evaluate_drop(
        _drop(max_total_mintable_by_wallet=5), quantity=5, minted_by_wallet=3,
        now=NOW, clamp_quantity=False,
    )
    assert result.action == "abort"


# ============================================================
# Supply
# ============================================================

def test_sold_out_aborts():
    result = evaluate_drop(
        _drop(), quantity=1, total_supply=100, max_supply=100, now=NOW
    )
    assert result.action == "abort"
    assert result.reason == "sold out"
    assert result.remaining_supply == 0


def test_quantity_clamped_to_remaining_supply():
    result = evaluate_drop(
        _drop(mint_price=ETH // 100), quantity=5,
        total_supply=98, max_supply=100, now=NOW,
    )
    assert result.action == "mint"
    assert result.quantity == 2
    assert result.value_wei == 2 * (ETH // 100)
    assert result.remaining_supply == 2


def test_missing_mint_stats_does_not_block():
    """A non-standard token without getMintStats should still be mintable."""
    result = evaluate_drop(_drop(), quantity=1, total_supply=None, max_supply=None, now=NOW)
    assert result.action == "mint"
    assert result.remaining_supply is None


def test_zero_quantity_rejected():
    assert evaluate_drop(_drop(), quantity=0, now=NOW).action == "abort"
    assert evaluate_drop(_drop(), quantity=-1, now=NOW).action == "abort"


# ============================================================
# Reader config
# ============================================================

def test_canonical_seadrop_address_is_checksummed_constant():
    assert SEADROP_ADDRESS == "0x00005EA00Ac477B1030CE78506496e8C2dE24bf5"
    assert ZERO_ADDRESS == "0x" + "0" * 40


def test_reader_accepts_overridden_addresses():
    reader = SeaDropReader(seadrop_address="0x" + "a" * 40, fee_recipient="0x" + "b" * 40)
    assert reader.seadrop_address == "0x" + "a" * 40
    assert reader.fee_recipient == "0x" + "b" * 40


def test_preflight_result_is_json_shaped():
    import json
    result = evaluate_drop(_drop(), quantity=1, now=NOW)
    encoded = json.dumps(result.to_dict())
    assert "mint_price" in encoded


# ============================================================
# mint_public() orchestration — the `to` address matters
# ============================================================

def _skill_with_stubbed_reader(drops_by_wallet):
    """Build a SeaDropMintSkill without touching env, RPCs or real keys."""
    from unittest.mock import MagicMock
    from scripts.seadrop_skill import SeaDropMintSkill

    skill = SeaDropMintSkill.__new__(SeaDropMintSkill)   # skip __init__
    skill.seadrop = SeaDropReader()
    skill.rpc_manager = MagicMock()
    skill.wallet_manager = MagicMock()
    skill.wallet_manager.get_wallet_count.return_value = len(drops_by_wallet)
    skill.wallet_manager.get_account.side_effect = (
        lambda i: MagicMock(address="0x" + f"{i:040x}")
    )

    # stub the two on-chain reads
    import time as _t
    real_now = int(_t.time())
    skill.seadrop.read_public_drop = lambda w3, nft: PublicDrop(
        mint_price=ETH // 100, start_time=real_now - 60, end_time=real_now + 3600,
        max_total_mintable_by_wallet=5, fee_bps=500, restrict_fee_recipients=True,
    )
    skill.seadrop.read_mint_stats = (
        lambda w3, nft, minter: (drops_by_wallet[int(minter, 16)], 10, 1000)
    )
    skill.seadrop.build_mint_public_calldata = (
        lambda w3, nft, qty, minter=None: f"0xCALLDATA_q{qty}"
    )
    skill.seadrop.fee_recipient_is_allowed = lambda w3, nft: True

    captured = {}
    skill.start_mint_session = lambda **kw: captured.update(kw) or {"session_success": True}
    return skill, captured


def test_mint_public_targets_seadrop_not_the_token():
    """mintPublic must be sent TO the SeaDrop contract. Sending it to the token
    instead is a classic footgun that produces bare empty reverts."""
    skill, captured = _skill_with_stubbed_reader({0: 0})
    token = "0x" + "c" * 40

    skill.mint_public("base", token, quantity=2)

    assert captured["contract_address"] == SEADROP_ADDRESS
    assert captured["contract_address"] != token
    assert captured["wallet_overrides"][0]["contract_address"] == SEADROP_ADDRESS


def test_mint_public_gives_each_wallet_its_own_quantity_and_value():
    """Wallet 0 is fresh (5 allowed), wallet 1 already minted 4 (1 left).
    A single shared quantity would make wallet 1 revert."""
    skill, captured = _skill_with_stubbed_reader({0: 0, 1: 4})

    skill.mint_public("base", "0x" + "c" * 40, quantity=5)

    ov = captured["wallet_overrides"]
    assert ov[0]["value"] == 5 * (ETH // 100)
    assert ov[1]["value"] == 1 * (ETH // 100)
    assert ov[0]["calldata"] == "0xCALLDATA_q5"
    assert ov[1]["calldata"] == "0xCALLDATA_q1"


def test_mint_public_drops_wallets_that_cannot_mint():
    """A wallet at its limit is excluded rather than sent to revert."""
    skill, captured = _skill_with_stubbed_reader({0: 0, 1: 5})

    skill.mint_public("base", "0x" + "c" * 40, quantity=1)

    assert captured["wallet_indices"] == [0]
    assert 1 not in captured["wallet_overrides"]


def test_mint_public_aborts_when_no_wallet_can_mint():
    skill, captured = _skill_with_stubbed_reader({0: 5, 1: 5})

    result = skill.mint_public("base", "0x" + "c" * 40, quantity=1)

    assert result["aborted_by_preflight"] is True
    assert result["session_success"] is False
    assert captured == {}          # start_mint_session never reached


# ============================================================
# Gas limit resolution — required for any pre-start submit
# ============================================================

def test_static_gas_limit_scales_with_quantity():
    reader = SeaDropReader()
    one = reader.static_gas_limit(1)
    three = reader.static_gas_limit(3)

    assert one == 300_000
    assert three > one
    assert reader.static_gas_limit(0) == one     # never below the base


def test_resolve_gas_limit_falls_back_when_estimate_reverts():
    """Before the stage opens, eth_estimateGas reverts with NotActive. Without a
    static fallback nothing can ever be broadcast early — which defeats the
    entire point of submitting ahead of startTime."""
    from unittest.mock import MagicMock
    from web3.exceptions import ContractLogicError

    reader = SeaDropReader()
    reader.build_mint_public_calldata = lambda w3, nft, qty, minter=None: "0xCALLDATA"
    w3 = MagicMock()
    w3.eth.estimate_gas.side_effect = ContractLogicError("NotActive(1, 2, 3)")

    limit, source = reader.resolve_gas_limit(
        w3, "0x" + "c" * 40, "0x" + "1" * 40, quantity=2, value_wei=10 ** 16
    )

    assert source == "static"
    assert limit == reader.static_gas_limit(2)


def test_resolve_gas_limit_prefers_a_real_estimate():
    from unittest.mock import MagicMock

    reader = SeaDropReader()
    reader.build_mint_public_calldata = lambda w3, nft, qty, minter=None: "0xCALLDATA"
    w3 = MagicMock()
    w3.eth.estimate_gas.return_value = 120_000

    limit, source = reader.resolve_gas_limit(
        w3, "0x" + "c" * 40, "0x" + "1" * 40, quantity=1, value_wei=0, buffer=1.25
    )

    assert source == "estimated"
    assert limit == 150_000


def test_mint_public_passes_a_gas_limit_downstream():
    """Regression: leaving gas_limit=None made the pre-start submit impossible,
    because mint() would try to estimate against a stage that isn't active."""
    skill, captured = _skill_with_stubbed_reader({0: 0})
    skill.seadrop.resolve_gas_limit = lambda *a, **kw: (200_000, "static")

    skill.mint_public("base", "0x" + "c" * 40, quantity=1, presign=False)

    assert captured["gas_limit"] is not None
    assert captured["gas_limit"] >= 200_000
