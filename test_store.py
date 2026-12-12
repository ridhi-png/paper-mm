import sqlite3

import pytest

from store import TABLES, Store, latest_run_id, read_table


@pytest.fixture
def store(tmp_path):
    t = iter(range(1000, 2000))
    s = Store(str(tmp_path / "t.db"), mode="sim", config_repr="cfg", clock=lambda: float(next(t)))
    yield s
    s.close()


def test_schema_creates_all_tables(store):
    names = {r[0] for r in store.con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert set(TABLES) | {"runs"} <= names


def test_round_trip_every_table(store):
    store.log_tick(1, 100.0, 2.0)
    store.log_quote(1, 100.0, 99.9, 99.0, 101.0, 0.0, 2.0)
    store.log_order(1, "cid-1", "new", "sim", "buy", 99.0, 0.001)
    store.log_fill(1, "buy", 99.0, 0.001, 0.0001, 100.0, "cid-1")
    store.log_equity(1, 100.0, 0.001, 99.0, 0.0, 0.0001, 0.001, 0.0009)
    store.commit()
    con = store.con
    run = latest_run_id(con)
    assert run == store.run_id
    for table in TABLES:
        rows = read_table(con, table, run)
        assert len(rows) == 1, table
        assert rows[0]["step"] == 1
    fill = read_table(con, "fills", run)[0]
    assert fill["client_order_id"] == "cid-1" and fill["price"] == 99.0


def test_nullable_sides_round_trip(store):
    store.log_quote(2, 100.0, 100.0, None, 101.0, 0.0, 2.0)
    store.commit()
    row = read_table(store.con, "quotes", store.run_id)[0]
    assert row["bid"] is None and row["ask"] == 101.0


def test_values_are_parameterized_not_interpolated(store):
    evil = "x'); DROP TABLE fills; --"
    store.log_order(1, evil, "new", "sim")
    store.commit()
    assert read_table(store.con, "orders", store.run_id)[0]["client_order_id"] == evil
    assert store.con.execute("SELECT COUNT(*) FROM fills").fetchone()[0] == 0  # table still exists


def test_unknown_table_rejected(store):
    with pytest.raises(ValueError):
        read_table(store.con, "runs; DROP TABLE ticks", store.run_id)


def test_runs_are_isolated(tmp_path):
    path = str(tmp_path / "multi.db")
    a = Store(path, "sim", clock=lambda: 1.0)
    a.log_tick(1, 1.0, None); a.close()
    b = Store(path, "sim", clock=lambda: 2.0)
    b.log_tick(1, 2.0, None); b.log_tick(2, 3.0, None); b.close()
    con = sqlite3.connect(path)
    assert latest_run_id(con) == b.run_id
    assert len(read_table(con, "ticks", b.run_id)) == 2
    assert len(read_table(con, "ticks", a.run_id)) == 1
