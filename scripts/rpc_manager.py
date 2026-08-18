#!/usr/bin/env python3
"""
RPCManager v2.2 (Phase 2 Polish) — Multi-RPC with automatic circuit breaker recovery
====================================================================================
Supports Ethereum Mainnet + multiple L2s (Base, Arbitrum, Optimism, etc.).

Features:
- Health check (eth_blockNumber)
- Circuit breaker with cooldown + automatic recovery (fresh timestamps)
- Fully thread-safe (lock-protected state + status)
- from_env() loader for RPC_URL_* (supports comma-separated fallbacks)
- Configurable failure_threshold and recovery_cooldown
- Returns healthy Web3 instance, with intelligent fallback + last resort

Designed for production use in NFT mint bots inside Hermes Agent.
"""

import logging
import os
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from web3 import Web3
from web3.providers.rpc import HTTPProvider

logger = logging.getLogger(__name__)

# BUG#19: known public/free RPCs — warn when used for minting
_PUBLIC_RPC_DOMAINS = {
    "blastapi.io", "mainnet.base.org", "arb1.arbitrum.io/rpc",
    "eth-mainnet.public.blastapi.io", "rpc.ankr.com", "cloudflare-eth.com",
    "eth.llamarpc.com", "polygon-rpc.com", "1rpc.io",
}

# Expected chain IDs for each supported chain (BUG#7)
_CHAIN_IDS = {
    "eth": 1,
    "base": 8453,
    "arbitrum": 42161,
    "optimism": 10,
    "polygon": 137,
    "zksync": 324,
}


@dataclass
class RPCConfig:
    rpc_urls: Dict[str, List[str]] = field(default_factory=dict)  # chain -> [urls]
    failure_threshold: int = 3
    recovery_cooldown: int = 30          # seconds before retrying a failed RPC
    health_check_timeout: int = 5        # short timeout for the quick liveness ping only
    request_timeout: int = 20            # timeout for the actual Web3 instance returned by get_web3()


class RPCManager:
    """
    Manages multiple RPC endpoints with a simple circuit breaker.

    - Tracks failures per RPC
    - After `failure_threshold` consecutive failures, puts RPC into cooldown
    - After `recovery_cooldown` seconds, allows one retry (half-open)
    - On successful retry → circuit closes (healthy again)
    - Thread-safe
    """

    def __init__(self, config: Optional[RPCConfig] = None):
        self.config = config or RPCConfig()
        self.logger = logging.getLogger(__name__)
        self._lock = threading.Lock()
        self._states: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"failure_count": 0, "cooldown_until": 0.0}
        )
        self._last_url: Dict[str, str] = {}  # chain -> most recently handed-out URL
        # BUG#14: cache health-check results to avoid an eth_blockNumber RPC
        # call on every get_web3(). Caches (healthy: bool, timestamp: float).
        self._health_cache: Dict[str, tuple] = {}  # url -> (is_healthy, checked_at)
        self._health_cache_ttl = 10  # seconds before re-checking

        # Default RPCs if none provided
        if not self.config.rpc_urls:
            self.config.rpc_urls = {
                "eth": ["https://eth-mainnet.public.blastapi.io"],
                "base": ["https://mainnet.base.org"],
                "arbitrum": ["https://arb1.arbitrum.io/rpc"],
            }
            self.logger.warning(
                "No RPC URLs configured — falling back to PUBLIC free endpoints. "
                "These are rate-limited and unreliable for minting. Set RPC_URL_* "
                "in .env with paid/dedicated RPCs."
            )

    def _get_provider(self, url: str, timeout: Optional[int] = None) -> HTTPProvider:
        t = timeout if timeout is not None else self.config.request_timeout
        return HTTPProvider(url, request_kwargs={"timeout": t})

    def health_check(self, url: str, chain: Optional[str] = None) -> bool:
        """Quick health check with optional chain ID verification.
        Uses the short health_check_timeout — NOT the timeout used for the
        production Web3 instance returned by get_web3().

        BUG#7: optionally verify that the RPC's chainId matches the expected
        chain. A misconfigured RPC (e.g. pointing an "eth" URL at a Base node)
        would otherwise pass a block_number > 0 check and cause the bot to mint
        on the wrong chain.
        BUG#14: results are cached for self._health_cache_ttl seconds.
        BUG#21: cache reads/writes are now lock-protected — previously unlocked,
        which could interleave with mark_failure()'s cache eviction from another
        thread during parallel multi-wallet mints."""
        now = time.time()
        with self._lock:
            cached = self._health_cache.get(url)
            if cached and (now - cached[1]) < self._health_cache_ttl:
                return cached[0]
        try:
            w3 = Web3(self._get_provider(url, timeout=self.config.health_check_timeout))
            block = w3.eth.block_number
            if block <= 0:
                with self._lock:
                    self._health_cache[url] = (False, now)
                return False
            # BUG#7: verify chain ID if chain name provided
            if chain and chain in _CHAIN_IDS:
                actual_chain_id = w3.eth.chain_id
                expected = _CHAIN_IDS[chain]
                if actual_chain_id != expected:
                    self.logger.error(
                        f"RPC {url} returned chainId {actual_chain_id}, expected {expected} for '{chain}'. "
                        f"This RPC is pointing at the wrong chain!"
                    )
                    with self._lock:
                        self._health_cache[url] = (False, now)
                    return False
            with self._lock:
                self._health_cache[url] = (True, now)
            return True
        except Exception as e:
            self.logger.debug(f"Health check failed for {url}: {e}")
            with self._lock:
                self._health_cache[url] = (False, now)
            return False

    def _record_failure(self, url: str, now: Optional[float] = None):
        """Record a failure from external calls (e.g. mark_failure).
        Always refreshes cooldown when threshold is reached.
        """
        with self._lock:
            state = self._states[url]
            state["failure_count"] += 1
            self.logger.warning(f"RPC {url} failure count: {state['failure_count']}")

            threshold = self.config.failure_threshold
            if state["failure_count"] >= threshold:
                cooldown = self.config.recovery_cooldown
                state["cooldown_until"] = (now or time.time()) + cooldown
                self.logger.warning(
                    f"RPC {url} marked unhealthy. Cooldown started for {cooldown}s"
                )

    def get_web3(self, chain: str = "eth", exclude: Optional[set] = None) -> Web3:
        """
        Get a healthy Web3 instance for the chain using circuit breaker logic.
        Lock is never held during network I/O.
        Uses fresh timestamp on every failure/cooldown decision for accuracy.

        BUG#21: `exclude` lets a caller (RecoveryExecutor's SWITCH_RPC handler)
        actively steer away from a URL that just failed. Without this, a URL
        with failure_count below `threshold` (e.g. failure #1 of 3) is still
        picked first if it passes health_check() — and a still-fresh cached
        "healthy" result from before the failure meant it almost always did,
        so SWITCH_RPC silently returned the SAME url that just failed.
        """
        urls = self.config.rpc_urls.get(chain, [])
        if not urls:
            raise ValueError(f"No RPC configured for chain: {chain}")

        exclude = exclude or set()
        ordered_urls = [u for u in urls if u not in exclude] + [u for u in urls if u in exclude]

        threshold = self.config.failure_threshold
        cooldown = self.config.recovery_cooldown

        for url in ordered_urls:
            # === 1. Read state under lock (very short critical section) ===
            with self._lock:
                state = self._states[url]
                now_check = time.time()
                in_cooldown = (
                    state["failure_count"] >= threshold and now_check < state["cooldown_until"]
                )
                if in_cooldown:
                    self.logger.debug(
                        f"Skipping {url} (in cooldown, {int(state['cooldown_until'] - now_check)}s remaining)"
                    )
                    continue

            # === 2. Perform network I/O OUTSIDE the lock ===
            is_healthy = self.health_check(url, chain=chain)

            # === 3. Update state under lock again (fresh timestamp) ===
            with self._lock:
                state = self._states[url]
                now_update = time.time()

                if is_healthy:
                    # Recovery successful
                    if state["failure_count"] > 0:
                        self.logger.info(f"RPC {url} recovered successfully")
                    state["failure_count"] = 0
                    state["cooldown_until"] = 0.0
                    self.logger.debug(f"Using healthy RPC: {url}")
                    self._last_url[chain] = url
                    return Web3(self._get_provider(url))
                else:
                    # Record failure with fresh time
                    state["failure_count"] += 1
                    self.logger.warning(f"RPC {url} failure count: {state['failure_count']}")

                    if state["failure_count"] >= threshold:
                        # Always refresh cooldown on any failure (including recovery attempts)
                        state["cooldown_until"] = now_update + cooldown
                        self.logger.warning(
                            f"RPC {url} marked unhealthy. Cooldown started for {cooldown}s"
                        )

        # === Improved Fallback (thread-safe + fresh time) ===
        # Try to find an RPC that is not currently in cooldown
        with self._lock:
            now_fb = time.time()
            for url in ordered_urls:
                state = self._states[url]
                if not (state["failure_count"] >= threshold and now_fb < state["cooldown_until"]):
                    self.logger.warning(f"Using fallback RPC: {url}")
                    self._last_url[chain] = url
                    return Web3(self._get_provider(url))

        # Last resort if all are in cooldown
        # BUG#29: was written outside self._lock — the only unlocked
        # _last_url write in this file. Harmless under CPython's GIL for a
        # single dict-item assignment, but inconsistent with the locking
        # discipline everywhere else here; locked for consistency.
        self.logger.error(f"All RPCs for {chain} are in cooldown. Using first as last resort.")
        with self._lock:
            self._last_url[chain] = ordered_urls[0]
        return Web3(self._get_provider(ordered_urls[0]))

    def get_last_url(self, chain: str) -> Optional[str]:
        """URL most recently handed out for this chain by get_web3(), if any.
        Used by callers (e.g. MintExecutor) to report which endpoint a failure
        actually came from, so mark_failure()/SWITCH_RPC recovery target the
        right URL instead of silently no-op'ing."""
        return self._last_url.get(chain)

    def mark_failure(self, url: str):
        """Manually mark a failure (e.g. after a transaction error). Triggers circuit breaker logic.

        BUG#21: also evicts the cached health-check result for this URL. Without
        this, a SWITCH_RPC recovery calling get_web3() immediately afterward
        would see the stale pre-failure "healthy" cache entry, hand back the
        SAME url, and reset failure_count to 0 in the process — defeating the
        circuit breaker for any failure a plain eth_blockNumber probe doesn't
        also trip (e.g. per-method rate limiting on eth_sendRawTransaction)."""
        self._record_failure(url)
        with self._lock:
            self._health_cache.pop(url, None)

    def get_status(self) -> Dict[str, Any]:
        """Return current circuit breaker state for all known RPCs. Thread-safe snapshot."""
        with self._lock:
            now = time.time()
            rpc_status = {}
            for url, state in self._states.items():
                remaining = max(0.0, state["cooldown_until"] - now)
                rpc_status[url] = {
                    "failure_count": state["failure_count"],
                    "in_cooldown": remaining > 0,
                    "cooldown_remaining_sec": round(remaining, 1),
                }
            configured = list(self.config.rpc_urls.keys())
        return {
            "rpc_status": rpc_status,
            "configured_chains": configured,
        }

    @classmethod
    def from_env(cls, failure_threshold: int = 3, recovery_cooldown: int = 30) -> "RPCManager":
        """
        Create RPCManager from environment variables.
        Supports:
          RPC_URL_ETH, RPC_URL_BASE, RPC_URL_ARBITRUM, RPC_URL_OPTIMISM, etc.
        Values can be comma-separated for multiple RPCs per chain (fallback order).
        If no valid RPC_URL_* found, falls back to safe public defaults.
        """
        rpc_urls: Dict[str, List[str]] = {}
        env_map = {
            "eth": "RPC_URL_ETH",
            "base": "RPC_URL_BASE",
            "arbitrum": "RPC_URL_ARBITRUM",
            "optimism": "RPC_URL_OPTIMISM",
            "polygon": "RPC_URL_POLYGON",
            "zksync": "RPC_URL_ZKSYNC",
        }

        for chain, env_key in env_map.items():
            raw = os.getenv(env_key, "")
            if not raw:
                continue
            # BUG#9: warn explicitly if the placeholder is still present so the
            # user knows that chain has no real RPC configured.
            if "YOUR_" in raw.upper():
                logger.warning(
                    f"{env_key} still contains placeholder ('{raw}'). "
                    f"Chain '{chain}' will NOT be available. Edit .env!"
                )
                continue
            urls = [u.strip() for u in raw.split(",") if u.strip()]
            if urls:
                # BUG#19: warn if using known public/free RPC endpoints
                for u in urls:
                    if any(pub in u for pub in _PUBLIC_RPC_DOMAINS):
                        logger.warning(
                            f"Chain '{chain}' uses public RPC '{u}' — "
                            f"rate-limited and unreliable for minting. Use a paid/dedicated RPC."
                        )
                rpc_urls[chain] = urls

        config = RPCConfig(
            rpc_urls=rpc_urls,
            failure_threshold=failure_threshold,
            recovery_cooldown=recovery_cooldown,
        )
        return cls(config)
