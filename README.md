# paper-mm **[Live demo](https://paper-mm-4f7cmmt5dphpnrryyukklx.streamlit.app)**

An inventory-aware market maker for **BTC/USD** built on the Avellaneda-Stoikov (2008) model. It runs
against a seeded offline simulator or against **Alpaca paper trading only**. It includes risk kill
switches, average-cost PnL accounting, SQLite logging, calibration tools, a Streamlit dashboard and
an offline unit-test suite. Every module is small and can be explained on its own; the maths is in pure
functions with no I/O.

> **Paper trading only.** `broker.PAPER = True` is hardcoded and `Broker.from_keys()` refuses to run
> unless the client points at `paper-api.alpaca.markets`. There is no flag to trade real money.

## Architecture

```
                     +-------------+
                     |  config.py  |  frozen dataclass: every parameter + units
                     +------+------+
                            |
   sim mode                 v                         paper mode
+--------------+     +-------------+     +------------------+    Alpaca crypto WebSocket
| simulator.py |---->|   bot.py    |<----|  market_data.py  |<-- (quotes, trades; staleness)
| random walk  |     |  main loop  |     +------------------+
| + fill model |<----|             |---->|    broker.py     |--> Alpaca PAPER REST
+--------------+     +--+---+---+--+     | QuoteManager:    |    (place / cancel / position,
                        |   |   |        | cancel-and-replace|    retries + backoff)
        calibrate.py <--+   |   +------->+------------------+
        (sigma, kappa)      |   |        |     fills.py     |<-- Alpaca trade_updates stream
                            v   v        +------------------+
                     +-----------+ +---------+
                     | quoter.py | | risk.py |   pure maths / pure checks
                     +-----------+ +---------+
                            |
                            v
                     +-----------+      +-----------+      +--------------+
                     |  pnl.py   |----->| store.py  |----->| metrics.py   |  CLI report
                     | avg cost  |      | SQLite    |----->| dashboard.py |  Streamlit
                     +-----------+      +-----------+      +--------------+
```

## Model

With mid `s`, inventory `q` (in lots of `order_qty`), risk aversion `gamma`, volatility `sigma`
(USD per sqrt(second)), horizon `tau = T - t` (seconds) and fill-intensity decay `k` (per USD):

```
reservation price   r     = s - q * gamma * sigma^2 * tau
optimal spread      delta = gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / k)
quotes              bid   = r - delta / 2          ask = r + delta / 2
fill intensity      lambda(d) = A * exp(-k * d)    (d = distance of a quote from the mid)
```

Bids are rounded *down* and asks *up* to the exchange tick, so rounding never tightens the spread.
`tau` is a rolling 60-second horizon (the bot never "ends the day"). `sigma` is a rolling estimate
from the last 120 mid changes. See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for every assumption.

## Risk controls

| Control | Where | Behaviour |
|---|---|---|
| Position limits | `risk.position_ok` | A side is not quoted if a fill would push inventory outside `[min, max]`. Paper mode uses a floor of 0 because Alpaca crypto cannot be shorted. |
| Drawdown kill switch | `risk.KillSwitch` | Stop when equity falls more than `max_drawdown_usd` below its running peak. |
| Stale-data kill switch | `market_data.is_stale` | Stop if the last valid quote is older than `max_data_age_s`. |
| Broker-error kill switch | `risk.KillSwitch` | Stop after `max_broker_errors` consecutive failed broker calls. |
| Clean shutdown | `bot.run_paper` | On any kill, Ctrl+C or SIGTERM: `cancel_all()` before exit. |
| Requote throttle | `broker.should_requote` | Requote only when the mid moves more than `requote_threshold_usd`, quotes are older than `quote_max_age_s`, or inventory changed. |
| Retries | `broker.with_retries` | Exponential backoff on network errors, HTTP 429 and 5xx; 4xx errors fail fast; re-raise after the limit. |

## Setup

Python 3.13 (tested with 3.13.18).

```bash
git clone <your-repo-url> paper-mm && cd paper-mm
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # then paste your Alpaca PAPER keys (paper mode only)
```

## Running

**Offline simulation** (no keys, no network):

```bash
python bot.py --mode sim --steps 5000 --seed 42              # fee-free (isolates the model's edge)
python bot.py --mode sim --steps 5000 --seed 42 --fee-rate 0.0015   # with Alpaca's tier-1 maker fee
python metrics.py                    # report for the latest run
python calibrate.py                  # re-estimate sigma and kappa from the latest run
streamlit run dashboard.py
```

**Live feed check** (needs keys and network): `python scripts/check_feed.py` prints 20 live mids.

**Dry run** (live Alpaca feed, orders are logged but never sent):

```bash
python bot.py --mode paper --dry-run --steps 600
```

**Paper trading** (sends orders to your Alpaca *paper* account):

```bash
python bot.py --mode paper --steps 0          # 0 = run until Ctrl+C or a kill switch
```

All runs log to `paper_mm.db` (git-ignored); each run has its own `run_id`.

## Tests

```bash
pytest -q
```

No test touches the network: Alpaca clients are mocked, and the feed and clock are injected.

## Results (simulated run: 5,000 steps, seed 42)

| Metric | Value |
|---|---|
| Days run | N/A (simulated, 5,000 steps; not live) |
| Quotes posted | 10,000 (bid and ask sides) |
| Fills | 2,064 (buys 1,031, sells 1,033) |
| Fill rate | 20.64% |
| Markout (1 / 10 / 60 steps) | +6.53 / +6.67 / +7.09 USD/BTC (see note below) |
| Gross PnL / fees / net PnL | 13.7492 / 0.0000 / 13.7492 USD (realized 13.7355, unrealized 0.0137) |
| Max drawdown | 0.1280 USD |
| Sharpe | Not reported (steps are not yet real time periods) |
| Mean / max \|inventory\| | 0.0007 BTC / 0.0040 BTC |
| PnL by volatility regime (sigma terciles) | Low (σ 6.66–7.64): +4.19; Mid (σ 7.64–8.15): +4.99; High (σ 8.15–9.49): +4.57 USD |

Markout is positive by construction in the simulator, because simulated fills do not depend on
future price moves. It is not evidence of edge. See Limitations.

## Limitations

- **Simulated vs live fills.** The simulator fills a quote with probability `1 - exp(-A e^{-k d} dt)`,
  or always when the mid trades through it. Those fills are independent of future prices, so the sim
  has **no adverse selection**; its markouts and Sharpe are optimistic by construction. Live fills
  are driven by real (partly informed) order flow.
- **Queue position.** Neither mode models where we sit in the queue at a price level; a live order can
  rest at the touch and never fill.
- **Latency.** The sim acts instantly. Live mode loops every second and requotes by cancel-then-place,
  so for a moment we may have no quote on a side, and a cancel can race a fill.
- **Fees.** Alpaca's tier-1 crypto maker fee is 0.15% of notional. At a BTC price around $90,000
  that is about $135 per BTC per fill, which is several times the model's half-spread with the
  default parameters. With fees on, the strategy is not expected to be profitable; the sim defaults
  to fee-free so the model's edge can be seen separately, and both numbers should be reported.
  Alpaca charges the fee in the asset received (BTC on buys), so the account holds slightly less
  than our books; the bot sizes asks to what it actually holds and reconciles periodically.
- **No shorting.** Alpaca crypto cannot be sold short, so paper mode only quotes the ask when it holds
  BTC. Starting flat, the first quotes are bids only.
- **Sample size.** A few days of 1-second data is a small, autocorrelated sample. Annualizing a
  per-second Sharpe multiplies noise by ~5,600; treat it as a diagnostic, not a performance claim.
- **Calibration.** `k` and `A` are fitted from our own fills, which depend on our own quotes, and
  trade-through fills bias the fit (see METHODOLOGY).

## Repository layout

`config.py` parameters · `quoter.py` A-S maths · `pnl.py` accounting · `metrics.py` metrics + report ·
`simulator.py` offline market · `store.py` SQLite · `risk.py` limits and kill switch ·
`market_data.py` Alpaca feed · `broker.py` Alpaca paper orders · `fills.py` trade-updates ·
`bot.py` main loop · `calibrate.py` sigma and kappa · `dashboard.py` Streamlit · `tests/` · `docs/`
