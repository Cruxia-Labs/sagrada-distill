#!/usr/bin/env python3
"""Scrub gate — the two-tier vocabulary check CI runs on every push.

Tier 1 blocks a fixed list of upstream-internal identifiers from EVERY
file in this repo; tier 2 bans research jargon from the public surfaces
(README, docs, CLI help, the render templates, and every module
docstring). The frozen reference verifiers are vendored verbatim from the
published receipt spec and are exempt from tier 2.

The pattern lists ship base64-encoded so this file can never trip its own
gate (decode CFG below to read them). Exit 0 = clean; exit 1 = leaks,
each printed as `file: [tier/label] match`.
"""
import base64
import json
import os
import re
import sys

CFG = json.loads(base64.b64decode('eyJmb3JiaWRkZW4iOiBbWyJpbnRlcm5hbC1wYWNrYWdlIiwgInNhZ3JhZGFfcHJlZmxpZ2h0fHNhZ3JhZGFfcmV2aXNlfHNhZ3JhZGFfdHJhY2tlcnxjaGFpbl9yZWNlaXB0X2NvcmUiXSwgWyJpbnRlcm5hbC1tb2R1bGUiLCAiZGVwb3NpdGlvbnxyZWxpcXVhcnkiXSwgWyJlbmdpbmUtcGF0aCIsICJzY3JpcHRzXFwuZXJ0fHNjcmlwdHMvZXJ0Il0sIFsiaWRlbnRpdHkiLCAibWFyc2hhbGx8QG91dGxvb2t8L1VzZXJzL21vb3NlIl0sIFsidmVudWUiLCAibmV1cmlwc3xwYXBlclxccyo1Il0sIFsicHJvZ3JhbS13b3JkIiwgInBhbGltcHNlc3R8ZmllbGRuYXRpdmV8Y3JlZGVuY2V8cHJlcmVnfGNydWNpYmxlfGh1bW1pbmdbLV8gXXN3aW1taW5nIl0sIFsicHJvZ3JhbS1waHJhc2UiLCAicmVnaXN0ZXJlZFxccysoPzpydW58c2VlZCl8YnVyblxccytiYW5kfGdhdGVcXHMrcmVwb3J0fGZsb29yXFxzK3dhcnxkZW1vW1xcc18tXT9iYXJ8c2hpcFstX11yb3ciXSwgWyJzaG9ydC10b2tlbiIsICIoPzwhW2EtejAtOV0pKD86ZXJ0fHIyYXA/fG9yaWVudCkoPyFbYS16MC05XSkiXV0sICJzdXJmYWNlIjogW1siamFyZ29uIiwgIig/PCFbYS16MC05XSlhZ20oPyFbYS16MC05XSkiXSwgWyJqYXJnb24iLCAiZXBpc3RlbWljIl0sIFsiamFyZ29uIiwgImJlbGllZlxccytyZXZpc2lvbiJdLCBbImphcmdvbiIsICJwcm92ZW5hbmNlIl1dLCAicmVhZG1lIjogW1sicGxhaW4td29yZHMiLCAiZGV0ZXJtaW5pc3RpYyJdXSwgInNob3J0X3Rva2VuX2V4ZW1wdCI6IFsic2FncmFkYV9kaXN0aWxsL2dvbGRlbl92ZWN0b3JzLmpzb24iLCAidGVzdHMvZ29sZGVuL2ZpeHR1cmVfY3J1eC5qc29uIl0sICJzdXJmYWNlX2V4ZW1wdCI6IFsic2FncmFkYV9kaXN0aWxsL2VyMV92ZXJpZnkucHkiLCAic2FncmFkYV9kaXN0aWxsL2VyMV92ZXJpZnkubWpzIiwgInNhZ3JhZGFfZGlzdGlsbC9nb2xkZW5fdmVjdG9ycy5qc29uIl0sICJzdXJmYWNlX2Z1bGxfZmlsZXMiOiBbIlJFQURNRS5tZCIsICJzYWdyYWRhX2Rpc3RpbGwvY2xpLnB5IiwgInNhZ3JhZGFfZGlzdGlsbC9hY3QxLnB5IiwgInNhZ3JhZGFfZGlzdGlsbC9yZXBvcnQucHkiLCAic2FncmFkYV9kaXN0aWxsL2Fzay5weSJdLCAicmVhZG1lX2ZpbGVzIjogWyJSRUFETUUubWQiLCAic2FncmFkYV9kaXN0aWxsL2NsaS5weSJdfQ=='))

_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "dist", "build",
              "results"}
_DOC_RE = re.compile(r"\s*(?:[rRuUbB]{0,2})(\"\"\"|\'\'\')(.*?)\1", re.S)


def _iter_files(root):
    for dirpath, dnames, fnames in os.walk(root):
        dnames[:] = [d for d in sorted(dnames)
                     if d not in _SKIP_DIRS and not d.endswith(".egg-info")]
        for fn in sorted(fnames):
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            try:
                body = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            yield rel, body


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    forb = [(l, re.compile(rx, re.IGNORECASE)) for l, rx in CFG["forbidden"]]
    surf = [(l, re.compile(rx, re.IGNORECASE)) for l, rx in CFG["surface"]]
    readme = [(l, re.compile(rx, re.IGNORECASE)) for l, rx in CFG["readme"]]
    leaks, n_files = [], 0
    for rel, body in _iter_files(root):
        if rel == "scripts/scrub_gate.py":
            n_files += 1
            continue                      # self: patterns live here encoded
        n_files += 1
        for lab, rx in forb:
            if lab == "short-token" and rel in CFG["short_token_exempt"]:
                continue
            for m in rx.finditer(body):
                leaks.append(f"{rel}: [FORBIDDEN/{lab}] {m.group(0)!r}")
        if rel in CFG["surface_exempt"]:
            continue
        surface_text = None
        if rel.endswith(".md") or rel in CFG["surface_full_files"]:
            surface_text = body
        elif rel.endswith(".py") and rel.startswith("sagrada_distill"):
            m = _DOC_RE.match(body)
            surface_text = m.group(2) if m else None
        if surface_text:
            for lab, rx in surf:
                for m in rx.finditer(surface_text):
                    leaks.append(f"{rel}: [SURFACE/{lab}] {m.group(0)!r}")
            if rel in CFG["readme_files"]:
                for lab, rx in readme:
                    for m in rx.finditer(surface_text):
                        leaks.append(f"{rel}: [SURFACE/{lab}] {m.group(0)!r}")
    n_terms = len(forb) + len(surf) + len(readme)
    print(f"scrub gate: {n_files} files x {n_terms} pattern groups")
    if leaks:
        print(f"!!! {len(leaks)} LEAK(S):")
        for leak in leaks:
            print("   ", leak)
        return 1
    print("scrub gate: clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
