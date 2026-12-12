# Methodology

This document lists every modelling choice and assumption in paper-mm, why it was made, and what it
costs. Parameter values live in `config.py`; this file explains them.

## 1. Units

| Quantity | Unit | Notes |
|---|---|---|
| time | seconds | sim step `sim_dt = 1 s`; paper loop `loop_interval_s = 1 s` |
| price | USD | |
| inventory (accounting) | BTC | `pnl.py`, `store.py`, risk limits |
| inventory (quoter) | lots | `q = inventory / order_qty`, so `gamma` does not depend on order size |
| sigma | USD / sqrt(s) | arithmetic (price-unit) volatility, as in the model |
| k | 1 / USD | decay of fill intensity with distance from the mid |
| gamma | 1 / (USD · lot) effectively | chosen for the inventory skew it produces (see 3) |

## 2. The model (Avellaneda & Stoikov, 2008)

The mid follows arithmetic Brownian motion, `ds = sigma dW`. Market orders hit a quote at distance `d`
from the mid with Poisson intensity `lambda(d) = A exp(-k d)`. A market maker with exponential (CARA)
utility and risk aversion `gamma` maximizes expected utility of terminal wealth. The approximate
solution is

```
r     = s - q gamma sigma^2 tau                         (reservation / indifference price)
delta = gamma sigma^2 tau + (2/gamma) ln(1 + gamma/k)   (total spread, ask - bid)
bid   = r - delta/2,   ask = r + delta/2
```

Intuition for interviews:
- `r` moves *against* inventory: long -> lower prices -> more likely to sell and less likely to buy.
  The size of the skew grows with risk aversion, variance and time left.
- The spread has an inventory-risk term (`gamma sigma^2 tau`) and an order-flow term
  (`(2/gamma) ln(1 + gamma/k)`). When `gamma -> 0` the second term tends to `2/k`: a risk-neutral
  maker quotes `1/k` either side of the mid.
- Inventory changes the *centre* of the quotes, not the spread width.

### Assumptions and deviations
- **Rolling horizon.** The original model has a terminal time `T`. A 24/7 crypto market has none, so
  `tau` is held constant at `tau_seconds = 60`. This is the common "stationary" practitioner variant;
  it means the skew does not intensify towards a close.
- **Tick rounding.** Exchange prices are discrete. Bids are floored and asks ceiled to the tick
  (`quoter.round_to_tick`), so rounding can only widen the spread.
- **One lot per side.** Each side posts `order_qty = 0.001 BTC`. Size is not optimized.
- **Hard limits on top of the model.** The model penalizes inventory softly; `risk.position_ok`
  adds a hard band (±5 lots in sim; 0 to +5 lots in paper because Alpaca crypto cannot be shorted).

## 3. Parameter choices

| Parameter | Value | Reasoning |
|---|---|---|
| `sim_sigma`, `sigma_default` | 8 USD/sqrt(s) | ~50% annualized vol at $90k: 0.5 x 90,000 / sqrt(31,536,000) ≈ 8.0 |
| `tau_seconds` | 60 | inventory-risk horizon of about one minute, matching the requote cadence |
| `k`, `sim_arrival_k` | 0.1 / USD | intensity halves every ~$7 of distance; gives a model spread of roughly $24 (≈2.6 bp) with the gamma below |
| `gamma` | 0.001 | skews the reservation price by `q x 0.001 x 64 x 60 ≈ $3.84` per lot, so at the 5-lot limit the skew (≈$19) is comparable to the half-spread |
| `sim_arrival_A` | 0.5 / s | a quote at the mid would be hit about every 2 s |
| `order_qty` | 0.001 BTC | ≈$90 notional; above Alpaca's minimum order size |
| `max_drawdown_usd` | 25 | large relative to the expected fee-free PnL path, small relative to an account |
| `max_data_age_s` | 10 | BTC/USD quotes update many times a second; 10 s of silence means a broken feed |
| `requote_threshold_usd` / `quote_max_age_s` | 5 / 30 | requote when the mid moves ~20% of the half-spread, or every 30 s regardless |
| `fee_rate` | 0.0015 | Alpaca tier-1 crypto maker fee (0.15%), per Alpaca's published fee schedule |
| `sim_fee_rate` | 0 | the sim isolates the model's edge; `--fee-rate 0.0015` shows the fee drag |

These are reasoned defaults, not calibrated values. `calibrate.py` re-estimates `sigma` and `k` from
logged data.

## 4. Volatility estimate

`calibrate.estimate_sigma(mids, window, dt)` = sample standard deviation (ddof = 1) of the last `window`
mid changes, divided by `sqrt(dt)`. Result: USD per sqrt(second).

- **Annualization is explicit**: `annualize=True` multiplies by `sqrt(SECONDS_PER_YEAR)`, with
  `SECONDS_PER_YEAR = 365 x 24 x 3600` because crypto trades every day. Divide by the price to get a
  percentage vol comparable to quoted figures.
- The mean change is not removed separately (ddof = 1 std already centres the sample); at 1-second
  horizons drift is negligible.
- In paper mode mids are sampled once per loop (1 s), not on every tick, so microstructure noise
  (bid-ask bounce) inflates `sigma` slightly.
- Until `window + 1` mids exist the bot uses `sigma_default`.

## 5. Fill-intensity calibration

`calibrate.fit_kappa(distances, counts, exposure)` fits `lambda(d) = A exp(-k d)` by ordinary least
squares on `log(lambda) = log(A) - k d`, returning `k`, `A` and the R^2 of the log fit.

`calibrate.intensity_by_distance` builds the inputs from logged quotes: each posted quote is an
observation resting for `dt` seconds; within a distance bucket with fill fraction `p`,
`lambda = -ln(1 - p) / dt` (inverting `P(fill) = 1 - exp(-lambda dt)`; using `p / dt` would be biased
low when `p` is not small).

Known biases:
- Buckets with zero fills are dropped (log 0 is undefined), biasing the tail.
- **Trade-through fills.** In the simulator a quote is also filled whenever the mid moves through it.
  Those fills do not follow `A exp(-k d)`, so a fit on sim data recovers `k` and `A` only
  approximately; the unit test checks exact recovery on data generated purely from the Poisson model.
- Live data is endogenous: we only observe distances we chose to quote at.

## 6. Accounting (`pnl.py`)

Average-cost method. Same-direction fills blend the average cost; opposite-direction fills realize
`(price - avg_cost) x closed` for longs (reversed for shorts); a fill larger than the position flips
the sign and opens the remainder at the fill price. Fees are tracked separately (`realized` is gross,
`net_realized = realized - fees`). `total(mark) = net_realized + inventory x (mark - avg_cost)`.

Live caveat: Alpaca charges crypto fees in the asset received, so a buy of 0.001 BTC credits slightly
less BTC. The tracker books the fee in USD instead (same value at the fill price), so tracked
inventory can be marginally above the account's. The bot sizes sells to the BTC actually held
(`broker.sell_qty`, using `position_qty` from trade updates) and reconciles against
`get_position()` every `reconcile_every` steps, logging any larger drift.

## 7. Metrics (`metrics.py`)

- **Fill rate** = fills / quote sides posted. In sim each side rests one step; in paper a quote rests
  until requoted, so the two are not directly comparable.
- **Markout** at horizon `h` = for buys `mid[t+h] - price`, for sells `price - mid[t+h]`,
  quantity-weighted, in USD per BTC. Positive = earned; **negative = adverse selection**. At `h = 0`
  it equals the half-spread captured.
- **Max drawdown** = largest peak-to-trough fall of the equity curve, reported as a positive number.
- **Sharpe** = mean / sample std of per-period PnL changes x sqrt(periods_per_year). Periods per year
  is a parameter; the report derives it from the median spacing of equity timestamps. PnL changes in
  USD (not returns on capital) are used because a market maker's capital base is ambiguous.
- **Regime split** ranks periods by the rolling sigma in force and cuts them into equal-count terciles,
  reporting PnL per volatility regime.

## 8. Simulator (`simulator.py`)

- Mid: arithmetic random walk, `sigma sqrt(dt) N(0,1)` per step, seeded `numpy` generator.
- Fills: per side, per step, filled if the new mid crosses our price, else with probability
  `1 - exp(-A e^{-k d} dt)`, with `d` measured from the mid at quote time.
- Random draws are taken for both sides every step so the price path does not depend on what we quote.
- Not modelled: queue position, partial fills, latency, our market impact, adverse selection
  (fills are independent of the future mid), fees unless `--fee-rate` is given.

## 9. Live loop (`bot.run_paper`)

1. Start: cancel any open orders, read the position, read the asset's min order size, quantity step
   and price tick from Alpaca, start the market-data and trade-update streams.
2. Each second: stale-data check -> update sigma -> compute quotes -> requote (cancel then place) only
   if the mid moved > threshold, quotes are older than the max age, or inventory changed -> mark
   equity -> drawdown check.
3. Fills arrive on the trade-update thread; a lock serializes them with the main loop. Executions are
   de-duplicated by `execution_id` in case the stream replays events after a reconnect.
4. On a kill switch, Ctrl+C or SIGTERM: `cancel_all()`, write a final equity row, stop streams.

`client_order_id = mm-<run_id>-<step>-<side>` ties every fill back to the quote that produced it.

## 10. What would come next

Fee-aware quoting (widen each side by `fee x mid`), queue-position-aware fills in the sim, an adverse
selection term in the simulator, size optimization, and calibrating `k` from the public trade tape
rather than only our own fills.
