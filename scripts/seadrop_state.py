#!/usr/bin/env python3
"""
SeaDropReader — on-chain drop state + calldata builder
======================================================
Before this module the bot was blind: `calldata` arrived as an opaque argument
and `value` was whatever the caller guessed, so the only way to learn anything
about the drop was to fire a transaction and read the revert. That is why
IncorrectPayment / NotActive / MintQuantityExceedsMaxSupply were the bot's
primary sources of information.

Reading the drop config first turns those reverts into things that simply never
happen:
  - `value` is computed from the on-chain mintPrice   -> no IncorrectPayment
  - startTime is known                                -> sleep precisely instead
                                                         of polling an RPC
  - remaining supply and per-wallet allowance known   -> don't fire into a
                                                         sold-out drop

ABI verified against ProjectOpenSea/seadrop (SeaDrop.sol, SeaDropStructs.sol,
ERC721SeaDrop.sol). No hardcoded function selectors — they're derived from the
signatures below by web3, so a typo surfaces as an encoding error rather than
a silent wrong-selector revert.
"""

import logging
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Canonical SeaDrop deployment. Same address across the EVM chains OpenSea
# deployed it on (Ethereum, Polygon, ...). Override per chain if you need to.
SEADROP_ADDRESS = "0x00005EA00Ac477B1030CE78506496e8C2dE24bf5"

# OpenSea's fee recipient, used by their own deploy script. When a drop sets
# restrictFeeRecipients=true this must be an allowed recipient, so it is the
# safe default.
OPENSEA_FEE_RECIPIENT = "0x0000a26b00c1F0DF003000390027140000fAa719"

ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"

# Fallback gas limit for mintPublic when the drop hasn't opened yet and
# eth_estimateGas therefore reverts with NotActive.
#
# Over-provisioning here is close to free: the EVM refunds unused gas, so the
# only cost of a generous limit is that `gas_limit * maxFeePerGas` has to be
# affordable up front. Under-provisioning costs you the whole mint via an
# out-of-gas revert. So this is deliberately conservative-high.
DEFAULT_MINT_GAS_LIMIT = 300_000
# ERC721A batch-mints, so each extra token adds far less than the first.
GAS_PER_EXTRA_TOKEN = 40_000

# --- minimal ABI: only what this bot calls -----------------------------------

ISEADROP_ABI: List[Dict[str, Any]] = [
    {
        "name": "mintPublic",
        "type": "function",
        "stateMutability": "payable",
        "inputs": [
            {"name": "nftContract", "type": "address"},
            {"name": "feeRecipient", "type": "address"},
            # address(0) means "mint to the payer"
            {"name": "minterIfNotPayer", "type": "address"},
            {"name": "quantity", "type": "uint256"},
        ],
        "outputs": [],
    },
    {
        "name": "getPublicDrop",
        "type": "function",
        "stateMutability": "view",
        "inputs": [{"name": "nftContract", "type": "address"}],
        "outputs": [
            {
                "name": "",
                "type": "tuple",
                "components": [
                    {"name": "mintPrice", "type": "uint80"},
                    {"name": "startTime", "type": "uint48"},
                    {"name": "endTime", "type": "uint48"},
                    {"name": "maxTotalMintableByWallet", "type": "uint16"},
                    {"name": "feeBps", "type": "uint16"},
                    {"name": "restrictFeeRecipients", "type": "bool"},
                ],
            }
        ],
    },
    {
        "name": "getFeeRecipientIsAllowed",
        "type": "function",
        "stateMutability": "view",
        "inputs": [
            {"name": "nftContract", "type": "address"},
            {"name": "feeRecipient", "type": "address"},
        ],
        "outputs": [{"name": "", "type": "bool"}],
    },
    {
        "name": "getAllowListMerkleRoot",
        "type": "function",
        "stateMutability": "view",
        "inputs": [{"name": "nftContract", "type": "address"}],
        "outputs": [{"name": "", "type": "bytes32"}],
    },
]

# getMintStats lives on the TOKEN, not on SeaDrop.
ISEADROP_TOKEN_ABI: List[Dict[str, Any]] = [
    {
        "name": "getMintStats",
        "type": "function",
        "stateMutability": "view",
        "inputs": [{"name": "minter", "type": "address"}],
        "outputs": [
            {"name": "minterNumMinted", "type": "uint256"},
            {"name": "currentTotalSupply", "type": "uint256"},
            {"name": "maxSupply", "type": "uint256"},
        ],
    },
]


@dataclass
class PublicDrop:
    """Mirrors SeaDropStructs.sol PublicDrop."""

    mint_price: int                      # wei per token
    start_time: int                      # unix seconds
    end_time: int                        # unix seconds
    max_total_mintable_by_wallet: int
    fee_bps: int
    restrict_fee_recipients: bool

    @property
    def is_configured(self) -> bool:
        """SeaDrop's own docs say start/end must be non-zero for a live stage,
        so an all-zero struct means no public drop has been configured."""
        return not (self.start_time == 0 and self.end_time == 0)

    @classmethod
    def from_tuple(cls, values) -> "PublicDrop":
        return cls(
            mint_price=int(values[0]),
            start_time=int(values[1]),
            end_time=int(values[2]),
            max_total_mintable_by_wallet=int(values[3]),
            fee_bps=int(values[4]),
            restrict_fee_recipients=bool(values[5]),
        )


@dataclass
class Preflight:
    """Verdict on whether a mint should be attempted right now."""

    action: str                          # "mint" | "wait" | "abort"
    reason: str
    quantity: int = 0
    value_wei: int = 0
    seconds_until_start: int = 0
    minted_by_wallet: int = 0
    remaining_supply: Optional[int] = None
    drop: Optional[Dict[str, Any]] = None

    @property
    def ok(self) -> bool:
        return self.action == "mint"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_drop(
    drop: PublicDrop,
    quantity: int,
    minted_by_wallet: int = 0,
    total_supply: Optional[int] = None,
    max_supply: Optional[int] = None,
    now: Optional[int] = None,
    clamp_quantity: bool = True,
) -> Preflight:
    """Pure decision function — no RPC, no clock reads beyond `now`.

    Deliberately separated from the I/O below so the logic that decides whether
    to spend money is unit-testable without a node.

    clamp_quantity: when the request exceeds the per-wallet allowance or the
    remaining supply, mint the largest amount that would still succeed rather
    than firing a transaction guaranteed to revert.
    """
    now = int(now if now is not None else time.time())
    drop_dict = asdict(drop)

    def verdict(action: str, reason: str, **kw) -> Preflight:
        return Preflight(
            action=action, reason=reason, minted_by_wallet=minted_by_wallet,
            drop=drop_dict, **kw
        )

    if quantity <= 0:
        return verdict("abort", "quantity must be >= 1")

    if not drop.is_configured:
        return verdict("abort", "no public drop configured for this token")

    if now < drop.start_time:
        return verdict(
            "wait",
            f"public mint opens in {drop.start_time - now}s",
            seconds_until_start=drop.start_time - now,
        )

    if now >= drop.end_time:
        return verdict("abort", "public mint has ended")

    # Per-wallet allowance. 0 is a real configuration meaning "none allowed".
    allowance = drop.max_total_mintable_by_wallet - minted_by_wallet
    if allowance <= 0:
        return verdict(
            "abort",
            f"wallet already minted {minted_by_wallet} of "
            f"{drop.max_total_mintable_by_wallet} allowed",
        )

    effective = quantity
    if effective > allowance:
        if not clamp_quantity:
            return verdict(
                "abort",
                f"requested {quantity} but only {allowance} left for this wallet",
            )
        logger.info(f"Clamping quantity {quantity} -> {allowance} (per-wallet allowance)")
        effective = allowance

    remaining = None
    if total_supply is not None and max_supply is not None:
        remaining = max_supply - total_supply
        if remaining <= 0:
            return verdict("abort", "sold out", remaining_supply=remaining)
        if effective > remaining:
            if not clamp_quantity:
                return verdict(
                    "abort",
                    f"requested {effective} but only {remaining} left in supply",
                    remaining_supply=remaining,
                )
            logger.info(f"Clamping quantity {effective} -> {remaining} (remaining supply)")
            effective = remaining

    # SeaDrop._checkCorrectPayment requires msg.value == quantity * mintPrice
    # exactly. The fee is taken out of this amount, never added on top.
    return verdict(
        "mint",
        "ready",
        quantity=effective,
        value_wei=drop.mint_price * effective,
        remaining_supply=remaining,
    )


def _encode_call(contract, fn_name: str, args: list) -> str:
    """Encode calldata across web3 v6 / v7.

    v7 renamed `encodeABI(fn_name=...)` to `encode_abi(abi_element_identifier=...)`.
    requirements.txt allows web3>=6.20.0, so both are in scope.
    """
    if hasattr(contract, "encode_abi"):
        try:
            return contract.encode_abi(abi_element_identifier=fn_name, args=args)
        except TypeError:
            return contract.encode_abi(fn_name, args=args)
    return contract.encodeABI(fn_name=fn_name, args=args)


class SeaDropReader:
    """Reads drop state and builds mint calldata. One instance per bot."""

    def __init__(
        self,
        seadrop_address: str = SEADROP_ADDRESS,
        fee_recipient: str = OPENSEA_FEE_RECIPIENT,
    ):
        self.seadrop_address = seadrop_address
        self.fee_recipient = fee_recipient
        self.logger = logging.getLogger(__name__)

    # --- raw reads -----------------------------------------------------------

    def _seadrop(self, w3):
        return w3.eth.contract(
            address=w3.to_checksum_address(self.seadrop_address), abi=ISEADROP_ABI
        )

    def _token(self, w3, nft_contract: str):
        return w3.eth.contract(
            address=w3.to_checksum_address(nft_contract), abi=ISEADROP_TOKEN_ABI
        )

    def read_public_drop(self, w3, nft_contract: str) -> PublicDrop:
        raw = self._seadrop(w3).functions.getPublicDrop(
            w3.to_checksum_address(nft_contract)
        ).call()
        return PublicDrop.from_tuple(raw)

    def read_mint_stats(self, w3, nft_contract: str, minter: str) -> Tuple[int, int, int]:
        """(minterNumMinted, currentTotalSupply, maxSupply) from the token."""
        return tuple(
            int(v)
            for v in self._token(w3, nft_contract).functions.getMintStats(
                w3.to_checksum_address(minter)
            ).call()
        )

    def fee_recipient_is_allowed(self, w3, nft_contract: str) -> bool:
        return bool(
            self._seadrop(w3).functions.getFeeRecipientIsAllowed(
                w3.to_checksum_address(nft_contract),
                w3.to_checksum_address(self.fee_recipient),
            ).call()
        )

    # --- calldata ------------------------------------------------------------

    def build_mint_public_calldata(
        self, w3, nft_contract: str, quantity: int, minter: Optional[str] = None
    ) -> str:
        """calldata for ISeaDrop.mintPublic. Send it TO the SeaDrop contract,
        not to the token — that mix-up is a common source of empty reverts.

        minter=None leaves minterIfNotPayer as address(0), i.e. mint to whoever
        pays, which is what you want for a normal multi-wallet run.
        """
        return _encode_call(
            self._seadrop(w3),
            "mintPublic",
            [
                w3.to_checksum_address(nft_contract),
                w3.to_checksum_address(self.fee_recipient),
                w3.to_checksum_address(minter) if minter else ZERO_ADDRESS,
                int(quantity),
            ],
        )

    # --- gas ------------------------------------------------------------------

    @staticmethod
    def static_gas_limit(quantity: int) -> int:
        """Gas limit that does not depend on simulation."""
        return DEFAULT_MINT_GAS_LIMIT + GAS_PER_EXTRA_TOKEN * max(0, int(quantity) - 1)

    def resolve_gas_limit(
        self,
        w3,
        nft_contract: str,
        minter: str,
        quantity: int,
        value_wei: int,
        buffer: float = 1.25,
    ) -> Tuple[int, str]:
        """A gas limit that is usable BEFORE the drop opens.

        This exists because submitting ahead of startTime is impossible with
        dynamic estimation: eth_estimateGas simulates the call, the stage isn't
        active yet, so it reverts with NotActive and no transaction is ever
        broadcast. MintExecutor then spends its whole attempt budget retrying an
        estimate that cannot succeed until the moment the drop is already open —
        which is exactly the moment you wanted to be early for.

        Tries a real estimate first (accurate when the stage is already live),
        and falls back to the static limit otherwise.

        Returns (gas_limit, source) where source is "estimated" or "static".
        """
        try:
            calldata = self.build_mint_public_calldata(w3, nft_contract, quantity)
            estimated = w3.eth.estimate_gas({
                "from": w3.to_checksum_address(minter),
                "to": w3.to_checksum_address(self.seadrop_address),
                "value": int(value_wei),
                "data": calldata,
            })
            return int(estimated * buffer), "estimated"
        except Exception as e:
            fallback = self.static_gas_limit(quantity)
            self.logger.info(
                f"Gas estimate unavailable ({type(e).__name__}: {e}) — this is "
                f"expected before the stage opens. Using static limit {fallback}."
            )
            return fallback, "static"

    # --- the thing you actually call -----------------------------------------

    def preflight(
        self,
        w3,
        nft_contract: str,
        minter: str,
        quantity: int,
        clamp_quantity: bool = True,
        check_fee_recipient: bool = True,
        now: Optional[int] = None,
    ) -> Preflight:
        """Read state, then decide. Two eth_calls (three with the fee check).

        Run this BEFORE the drop opens: it costs nothing, and everything it
        returns is what the hot path would otherwise have to discover by
        burning gas on a reverting transaction.
        """
        drop = self.read_public_drop(w3, nft_contract)

        minted = total = max_supply = None
        try:
            minted, total, max_supply = self.read_mint_stats(w3, nft_contract, minter)
        except Exception as e:
            # Non-standard token, or an RPC hiccup. Supply checks degrade to
            # "unknown" rather than blocking the mint outright.
            self.logger.warning(f"getMintStats unavailable ({e}); skipping supply checks")

        result = evaluate_drop(
            drop,
            quantity=quantity,
            minted_by_wallet=minted or 0,
            total_supply=total,
            max_supply=max_supply,
            clamp_quantity=clamp_quantity,
            # Injectable so callers (and tests) aren't at the mercy of the
            # wall clock when deciding whether to spend money.
            now=now,
        )

        if result.ok and check_fee_recipient and drop.restrict_fee_recipients:
            try:
                if not self.fee_recipient_is_allowed(w3, nft_contract):
                    return Preflight(
                        action="abort",
                        reason=(
                            f"drop restricts fee recipients and {self.fee_recipient} "
                            f"is not allowed — mint would revert with "
                            f"FeeRecipientNotAllowed"
                        ),
                        drop=asdict(drop),
                    )
            except Exception as e:
                self.logger.warning(f"Fee recipient check failed ({e}); proceeding")

        return result
