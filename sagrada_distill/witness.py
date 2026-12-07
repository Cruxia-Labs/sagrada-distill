"""The witness caller — one HTTPS request to the user's own model, BYOK.

Stdlib only (urllib): the `[witness]` extra needs nothing installed. The key
is read from the environment at call time, sent as the Authorization header
of this one request, and NEVER stored or logged. Temperature 0 and a pinned
seed keep replays as close as the provider allows; the response prose is
hashed (prose_sha256) so an exchange can be cited byte-exactly.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Tuple

OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
MAX_TOKENS = 500
API_SEED = 20260701


def _openrouter(model: str, content: str, key: str, timeout: int = 120) -> Tuple[str, dict]:
    """One call: temp 0, pinned seed, usage capture. Key pass-through only."""
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": MAX_TOKENS, "temperature": 0, "seed": API_SEED}
    req = urllib.request.Request(
        OPENROUTER, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "X-Title": "sagrada-distill", "HTTP-Referer": "https://cruxia.ai"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    if d.get("error"):
        raise RuntimeError(str(d["error"])[:200])
    prose = (d.get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
    usage = d.get("usage") or {}
    return prose, {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens")
                   if usage.get(k) is not None}
