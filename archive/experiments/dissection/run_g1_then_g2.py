"""Chain driver: G1 dissection sweep (~2h) then G2 range sweep (~13h), detached-safe.

Both sweeps checkpoint their CSV after every run, so partial progress is always usable.
Log: runs/g1_g2.log (stdout) / runs/g1_g2.err.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

from p4 import sweep_dissect, sweep_g2_range  # noqa: E402


def main() -> None:
    for name, mod in (("G1", sweep_dissect), ("G2", sweep_g2_range)):
        print(f"=== {name} starting ===", flush=True)
        try:
            mod.main()
            print(f"=== {name} done ===", flush=True)
        except Exception:
            traceback.print_exc()
            print(f"=== {name} FAILED — continuing is unsafe, stopping chain ===", flush=True)
            raise


if __name__ == "__main__":
    main()
