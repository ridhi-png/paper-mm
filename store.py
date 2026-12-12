"""SQLite logging of everything the bot sees and does. Parameterized queries only.

Every row carries a run_id so several runs can share one database file; readers
(metrics.py, dashboard.py) default to the most recent run.
"""
from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, started_at REAL NOT NULL, mode TEXT NOT NULL, config TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ticks (
    run_id TEXT NOT NULL, step INTEGER NOT NULL, ts REAL NOT NULL,
    mid REAL NOT NULL, sigma REAL
);
CREATE TABLE IF NOT EXISTS quotes (
    run_id TEXT NOT NULL, step INTEGER NOT NULL, ts REAL NOT NULL,
    mid REAL NOT NULL, reservation REAL NOT NULL, bid REAL, ask REAL,
    inventory REAL NOT NULL, sigma REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    run_id TEXT NOT NULL, step INTEGER NOT NULL, ts REAL NOT NULL,
    client_order_id TEXT NOT NULL, action TEXT NOT NULL,      -- new | cancel
    side TEXT, price REAL, qty REAL, status TEXT NOT NULL        -- sent | dry_run | error | sim
);
CREATE TABLE IF NOT EXISTS fills (
    run_id TEXT NOT NULL, step INTEGER NOT NULL, ts REAL NOT NULL,
    client_order_id TEXT, side TEXT NOT NULL, price REAL NOT NULL, qty REAL NOT NULL,
    fee REAL NOT NULL, mid REAL
);
CREATE TABLE IF NOT EXISTS equity (
    run_id TEXT NOT NULL, step INTEGER NOT NULL, ts REAL NOT NULL,
    mid REAL NOT NULL, inventory REAL NOT NULL, avg_cost REAL NOT NULL,
    realized REAL NOT NULL, fees REAL NOT NULL, unrealized REAL NOT NULL, total REAL NOT NULL,
    status TEXT NOT NULL                                          -- ok | killed: <reason>
);
CREATE INDEX IF NOT EXISTS idx_ticks_run ON ticks(run_id, step);
CREATE INDEX IF NOT EXISTS idx_equity_run ON equity(run_id, step);
"""

TABLES = ("ticks", "quotes", "orders", "fills", "equity")


class Store:
    def __init__(self, path: str, mode: str, config_repr: str = "", clock=time.time):
        # check_same_thread=False: in paper mode fills arrive on the stream thread.
        # A lock serializes writes so the two threads never interleave a statement.
        self.con = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self.con.executescript(SCHEMA)
        self.clock = clock
        self.run_id = uuid.uuid4().hex[:12]
        self.con.execute(
            "INSERT INTO runs (run_id, started_at, mode, config) VALUES (?, ?, ?, ?)",
            # Wall-clock start time, even in sim mode where self.clock is simulated time,
            # so "latest run" really means the run started last.
            (self.run_id, time.time(), mode, config_repr),
        )
        self.con.commit()

    # --- writers --------------------------------------------------------
    def _insert(self, table: str, row: dict[str, Any]) -> None:
        if table not in TABLES:
            raise ValueError(f"unknown table {table!r}")
        row = {"run_id": self.run_id, "ts": self.clock(), **row}
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        # Table and column names come from this module, never from user input;
        # every value goes through a ? placeholder.
        with self._lock:
            self.con.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", tuple(row.values()))

    def log_tick(self, step: int, mid: float, sigma: float | None) -> None:
        self._insert("ticks", {"step": step, "mid": mid, "sigma": sigma})

    def log_quote(self, step: int, mid: float, reservation: float, bid: float | None,
                  ask: float | None, inventory: float, sigma: float) -> None:
        self._insert("quotes", {"step": step, "mid": mid, "reservation": reservation, "bid": bid,
                                "ask": ask, "inventory": inventory, "sigma": sigma})

    def log_order(self, step: int, client_order_id: str, action: str, status: str,
                  side: str | None = None, price: float | None = None, qty: float | None = None) -> None:
        self._insert("orders", {"step": step, "client_order_id": client_order_id, "action": action,
                                "side": side, "price": price, "qty": qty, "status": status})

    def log_fill(self, step: int, side: str, price: float, qty: float, fee: float,
                 mid: float | None, client_order_id: str | None = None) -> None:
        self._insert("fills", {"step": step, "client_order_id": client_order_id, "side": side,
                               "price": price, "qty": qty, "fee": fee, "mid": mid})

    def log_equity(self, step: int, mid: float, inventory: float, avg_cost: float, realized: float,
                   fees: float, unrealized: float, total: float, status: str = "ok") -> None:
        self._insert("equity", {"step": step, "mid": mid, "inventory": inventory, "avg_cost": avg_cost,
                                "realized": realized, "fees": fees, "unrealized": unrealized,
                                "total": total, "status": status})

    def commit(self) -> None:
        with self._lock:
            self.con.commit()

    def close(self) -> None:
        with self._lock:
            self.con.commit()
            self.con.close()


# --- readers (used by metrics.py and dashboard.py) ----------------------
def latest_run_id(con: sqlite3.Connection) -> str | None:
    row = con.execute("SELECT run_id FROM runs ORDER BY started_at DESC, rowid DESC LIMIT 1").fetchone()
    return row[0] if row else None


def read_table(con: sqlite3.Connection, table: str, run_id: str) -> list[sqlite3.Row]:
    if table not in TABLES:
        raise ValueError(f"unknown table {table!r}")
    con.row_factory = sqlite3.Row
    return con.execute(f"SELECT * FROM {table} WHERE run_id = ? ORDER BY step", (run_id,)).fetchall()
