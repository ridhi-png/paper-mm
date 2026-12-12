from dataclasses import replace

import pandas as pd

from bot import run_sim
from config import Config
from dashboard import kill_status, load_run, load_runs
from store import Store


def test_missing_db_is_empty(tmp_path):
    assert load_runs(str(tmp_path / "nope.db")).empty


def test_load_run_from_sim(tmp_path):
    cfg = replace(Config(), db_path=str(tmp_path / "s.db"))
    run_id = run_sim(cfg, steps=100, seed=1)
    runs = load_runs(cfg.db_path)
    assert runs.run_id.iloc[0] == run_id
    data = load_run(cfg.db_path, run_id)
    assert len(data["book"]) == 100
    assert list(data["book"].columns) == ["mid", "bid", "ask"]
    assert kill_status(data["equity"])[0] == "ok"


def test_book_forward_fills_sparse_quotes(tmp_path):
    path = str(tmp_path / "p.db")
    s = Store(path, "paper", clock=lambda: 0.0)
    for step in range(1, 5):
        s.log_tick(step, 100.0 + step, None)
    s.log_quote(1, 101.0, 101.0, 99.0, None, 0.0, 1.0)   # only quoted at step 1
    s.log_equity(4, 104.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0, "killed: drawdown 3.00 > 2.00")
    s.close()
    data = load_run(path, s.run_id)
    assert data["book"]["bid"].tolist() == [99.0] * 4
    assert data["book"]["ask"].isna().all()
    assert kill_status(data["equity"]) == ("killed", "drawdown 3.00 > 2.00")


def test_kill_status_empty():
    assert kill_status(pd.DataFrame())[0] == "none"
