"""Manual check (needs network + Alpaca paper keys in .env): print 20 live BTC/USD mids.

    python scripts/check_feed.py

Not part of the test suite.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config, load_alpaca_keys  # noqa: E402
from market_data import MarketData  # noqa: E402


def main(n: int = 20, timeout_s: float = 60.0) -> int:
    key, secret = load_alpaca_keys()
    md = MarketData(Config.symbol)
    md.start(key, secret)
    printed, last, deadline = 0, None, time.monotonic() + timeout_s
    try:
        while printed < n and time.monotonic() < deadline:
            snap = md.snapshot()
            if snap is not None and snap.updated_at != last:
                last = snap.updated_at
                printed += 1
                print(f"{printed:2d}  bid {snap.bid:>12.2f}  ask {snap.ask:>12.2f}  mid {snap.mid:>12.2f}")
            time.sleep(0.2)
    finally:
        md.stop()
    if printed < n:
        print(f"Only {printed} quotes in {timeout_s:.0f}s: check keys and network.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
