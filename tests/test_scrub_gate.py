"""The scrub gate holds on the repo's own tree (the same check CI runs)."""
import subprocess
import sys
from pathlib import Path


def test_scrub_gate_is_clean():
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, str(root / "scripts" / "scrub_gate.py")],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
