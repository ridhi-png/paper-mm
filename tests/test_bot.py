import sqlite3
from dataclasses import replace

import pytest

from bot import decide_quotes, run_sim
from config import Config
from store import TABLES, read_table


CFG = Config()


def test_decide_quotes_flat_posts_both_sides_on_ticks():
    d = decide_quotes(CFG, 90_000.0, 0.0, 8.0, CFG.min_inventory)
    assert d.bid is not None and d.ask is not None
    assert d.bid < 90_000.0 < d.ask
    assert d.bid == int(d.bid) and d.ask == int(d.ask)   # tick_size 1.0


def test_decide_quotes_drops_buy_side_at_long_limit():
    d = decide_quotes(CFG, 90_000.0, CFG.max_inventory, 8.0, CFG.min_inventory)
    assert d.bid is None and d.ask is not None
    assert d.reservation < 90_000.0


def test_decide_quotes_no_short_floor_blocks_ask_when_flat():
    d = decide_quotes(CFG, 90_000.0, 0.0, 8.0, floor=0.0)
    assert d.ask is None and d.bid is not None


def test_run_sim_writes_every_table(tmp_path):
    cfg = replace(CFG, db_path=str(tmp_path / "sim.db"))
    run_id = run_sim(cfg, steps=300, seed=42)
    con = sqlite3.connect(cfg.db_path)
    for table in TABLES:
        assert len(read_table(con, table, run_id)) > 0, table


def test_run_sim_is_reproducible(tmp_path):
    cfg = replace(CFG, db_path=str(tmp_path / "sim.db"))
    a = run_sim(cfg, steps=200, seed=5)
    b = run_sim(cfg, steps=200, seed=5)
    con = sqlite3.connect(cfg.db_path)
    ea = [r["total"] for r in read_table(con, "equity", a)]
    eb = [r["total"] for r in read_table(con, "equity", b)]
    assert ea == pytest.approx(eb)


def test_run_sim_kill_switch_stops_early(tmp_path):
    cfg = replace(CFG, db_path=str(tmp_path / "sim.db"), sim_fee_rate=0.0015, max_drawdown_usd=1.0)
    run_id = run_sim(cfg, steps=5000, seed=42)
    rows = read_table(sqlite3.connect(cfg.db_path), "equity", run_id)
    assert len(rows) < 5000
    assert rows[-1]["status"].startswith("killed: drawdown")


def test_latest_run_is_the_last_sim_started(tmp_path):
    # Sim rows use simulated timestamps; run ordering must still follow real start order.
    from store import latest_run_id
    cfg = replace(CFG, db_path=str(tmp_path / "sim.db"))
    run_sim(cfg, steps=20, seed=1)
    second = run_sim(cfg, steps=20, seed=2)
    assert latest_run_id(sqlite3.connect(cfg.db_path)) == second
