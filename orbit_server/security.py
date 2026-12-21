"""Pairing codes, device tokens and the pairing rate limiter."""

from __future__ import annotations

import hashlib
import secrets
import time
from collections import defaultdict, deque

# No 0/O or 1/I, so a code read aloud or typed from a screen is unambiguous.
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
CODE_LENGTH = 8
TOKEN_PREFIX = "orb_"


def new_pairing_code() -> str:
    """40 bits of entropy. Safe only together with the short lifetime, single
    use and the rate limiter."""
    return "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))


def format_pairing_code(code: str) -> str:
    return f"{code[:4]}-{code[4:]}"


def normalize_pairing_code(text: str) -> str:
    return "".join(ch for ch in text.upper() if ch.isalnum())


def new_device_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def hash_secret(value: str) -> str:
    """Tokens are 256 random bits, so a plain SHA-256 is enough: there is
    nothing to brute-force, and lookups by hash stay a single indexed read."""
    return hashlib.sha256(value.encode()).hexdigest()


class RateLimiter:
    """Sliding window of failures per key, in memory (single process)."""

    def __init__(self, max_failures: int, window_seconds: float, clock=time.monotonic):
        self.max_failures = max_failures
        self.window = window_seconds
        self._clock = clock
        self._failures: dict[str, deque[float]] = defaultdict(deque)

    def _prune(self, key: str) -> deque[float]:
        q = self._failures[key]
        cutoff = self._clock() - self.window
        while q and q[0] <= cutoff:
            q.popleft()
        if not q:
            self._failures.pop(key, None)
        return q

    def retry_after(self, key: str) -> int | None:
        """Seconds until the key may try again, or None if it is not blocked."""
        q = self._prune(key)
        if len(q) < self.max_failures:
            return None
        return max(1, int(q[0] + self.window - self._clock()) + 1)

    def record_failure(self, key: str) -> None:
        self._failures[key].append(self._clock())
