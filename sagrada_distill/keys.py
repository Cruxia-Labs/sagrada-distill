"""The DEMO signing key — derived from a public phrase, reproducible by anyone.

Proves tamper-evidence + replayability, never authenticity (key_tier stays
"ephemeral"; no root of trust is claimed). That honesty is stated wherever
the receipts are shown — see docs/RECEIPTS.md.
"""
from __future__ import annotations

import hashlib

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def deterministic_key(seed_phrase: str) -> Ed25519PrivateKey:
    """DEMO KEY — derived from a public phrase, reproducible by anyone."""
    seed32 = hashlib.sha256(seed_phrase.encode("utf-8")).digest()
    return Ed25519PrivateKey.from_private_bytes(seed32)
