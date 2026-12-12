"""Streamlit dashboard over the bot's SQLite log.

    streamlit run dashboard.py                    # reads paper_mm.db
    streamlit run dashboard.py -- --db other.db

Data loading (load_runs, load_run) is plain pandas so it can be unit-tested;
rendering happens only in render().
"""
from __future__ import annotations

import argparse
import os
import sqlite3

import pandas as pd

# Categorical slots 1-3 of the reference palette, fixed order: mid, bid, ask.
SERIES_COLORS = ["#257de0", "#00b894", "#f47230"]


def load_runs(db_path: str) -> pd.DataFrame:
    if not os.path.exists(db_path):
        return pd.DataFrame()
    with sqlite3.connect(db_path) as con:
        try:
            return pd.read_sql("SELECT run_id, started_at, mode FROM runs ORDER BY started_at DESC, rowid DESC", con)
        except pd.errors.DatabaseError:
            return pd.DataFrame()


def load_run(db_path: str, run_id: str) -> dict[str, pd.DataFrame]:
    """All tables for one run, plus a 'book' frame: mid per tick with the quotes in force."""
    out: dict[str, pd.DataFrame] = {}
    with sqlite3.connect(db_path) as con:
        for table in ("ticks", "quotes", "fills", "equity", "orders"):
            out[table] = pd.read_sql(f"SELECT * FROM {table} WHERE run_id = ? ORDER BY step", con,
                                     params=(run_id,))
    ticks, quotes = out["ticks"], out["quotes"]
    if ticks.empty:
        out["book"] = pd.DataFrame(columns=["mid", "bid", "ask"])
    else:
        # Paper mode logs quotes only when it requotes, so carry them forward to every tick.
        q = quotes[["step", "bid", "ask"]].drop_duplicates("step", keep="last")
        book = ticks[["step", "mid"]].merge(q, on="step", how="left").set_index("step")
        book[["bid", "ask"]] = book[["bid", "ask"]].ffill()
        out["book"] = book
    return out


def kill_status(equity: pd.DataFrame) -> tuple[str, str]:
    """('ok' | 'stopped' | 'killed' | 'none', detail text) from the last equity row."""
    if equity.empty:
        return "none", "no equity rows yet"
    status = str(equity["status"].iloc[-1])
    if status.startswith("killed"):
        return "killed", status.removeprefix("killed: ")
    return ("stopped", "run ended normally") if status == "stopped" else ("ok", "running / completed")


def render(db_path: str) -> None:
    import streamlit as st

    st.set_page_config(page_title="paper-mm dashboard", layout="wide")
    st.title("paper-mm: Avellaneda-Stoikov market maker")

    runs = load_runs(db_path)
    if runs.empty:
        st.info(f"No data in `{db_path}` yet. Run `python bot.py --mode sim --steps 5000 --seed 42` first.")
        return
    labels = [f"{r.run_id} · {r.mode} · {pd.to_datetime(r.started_at, unit='s'):%Y-%m-%d %H:%M} UTC"
              for r in runs.itertuples()]
    choice = st.selectbox("Run", range(len(runs)), format_func=lambda i: labels[i])
    data = load_run(db_path, runs.run_id.iloc[choice])
    eq = data["equity"]
    if eq.empty:
        st.info("This run has no rows yet.")
        return

    state, detail = kill_status(eq)
    if state == "killed":
        st.error(f"Kill switch: TRIPPED ({detail})", icon="🛑")
    else:
        st.success(f"Kill switch: not tripped ({detail})", icon="✅")

    last = eq.iloc[-1]
    c = st.columns(5)
    c[0].metric("Total PnL (USD)", f"{last['total']:.4f}")
    c[1].metric("Fees (USD)", f"{last['fees']:.4f}")
    c[2].metric("Inventory (BTC)", f"{last['inventory']:.4f}")
    c[3].metric("Fills", len(data["fills"]))
    c[4].metric("Steps", int(last["step"]))

    st.subheader("Mid price with our bid and ask (USD)")
    st.line_chart(data["book"][["mid", "bid", "ask"]], color=SERIES_COLORS)

    left, right = st.columns(2)
    with left:
        st.subheader("Inventory (BTC)")
        st.line_chart(eq.set_index("step")[["inventory"]], color=SERIES_COLORS[0])
    with right:
        st.subheader("Equity: total PnL (USD)")
        st.line_chart(eq.set_index("step")[["total"]], color=SERIES_COLORS[0])

    st.subheader("Fills")
    if data["fills"].empty:
        st.caption("No fills in this run.")
    else:
        st.dataframe(data["fills"][["step", "side", "price", "qty", "fee", "mid", "client_order_id"]],
                     hide_index=True, width="stretch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="paper_mm.db")
    args, _ = parser.parse_known_args()
    render(args.db)
