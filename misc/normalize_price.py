#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
normalize_sqlite_for_schema_log10.py
------------------------------------
Versione per SQLite **base-10 (log10)** compatibile con lo schema:
CREATE TABLE dato (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    openR REAL,
    low REAL,
    high REAL,
    dataD DATE,
    volume INTEGER,
    close REAL,
    idTitolo INTEGER,
    FOREIGN KEY (idTitolo) REFERENCES titolo(id)
);
CREATE TABLE titolo (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    acronimo TEXT UNIQUE NOT NULL,
    nome TEXT NOT NULL
);

Calcola i log-return **in base 10** per ciascun titolo (idTitolo), ordinando per dataD.

Formule (base-10):
  open_norm(t)  = log10( openR(t) / close(t-1) )
  close_norm(t) = log10( close(t)  / close(t-1) )
  high_norm(t)  = log10( high(t)   / close(t-1) )
  low_norm(t)   = log10( low(t)    / close(t-1) )

Nota: i nomi colonna restano gli stessi (open_norm, close_norm, ...) ma ora esprimono log10,
non ln. Se hai già popolato 'prezzi_norm' con ln, imposta MODE_REPLACE=True per ricrearla.
"""

import os
import sqlite3
import numpy as np
import pandas as pd

# === CONFIG: percorso del DB e modalità ======================================
DB_PATH       = "./trading.db"   # <-- imposta qui il percorso del file .db
TARGET_TABLE  = "prezzi_norm"
MODE_REPLACE  = True  # True = ricrea la tabella output; False = aggiunge righe (append)
# =============================================================================

SOURCE_TABLE  = "dato"
DATE_COL      = "dataD"
GROUP_COL     = "idTitolo"  # per separare i titoli
OPEN_COL      = "openR"
NEEDED_COLS   = ["id", GROUP_COL, DATE_COL, OPEN_COL, "high", "low", "close"]

DDL_TARGET = f"""
CREATE TABLE {TARGET_TABLE} (
    dato_id    INTEGER PRIMARY KEY,         -- 1:1 con 'dato(id)'
    idTitolo   INTEGER NOT NULL,
    dataD      DATE    NOT NULL,
    open_norm  REAL,
    close_norm REAL,
    high_norm  REAL,
    low_norm   REAL,
    FOREIGN KEY (dato_id)  REFERENCES {SOURCE_TABLE}(id) ON DELETE CASCADE,
    FOREIGN KEY (idTitolo) REFERENCES titolo(id)         ON DELETE CASCADE
);
"""

def ensure_target_table(conn: sqlite3.Connection):
    cur = conn.execute(f"SELECT name FROM sqlite_master WHERE type='table' AND name='{TARGET_TABLE}'")
    exists = cur.fetchone() is not None
    if MODE_REPLACE and exists:
        conn.execute(f"DROP TABLE IF EXISTS {TARGET_TABLE}")
        exists = False
    if not exists:
        conn.execute(DDL_TARGET)
        # indici utili
        conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TARGET_TABLE}_titolo_data ON {TARGET_TABLE}(idTitolo, dataD)")
        conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TARGET_TABLE}_dato_id      ON {TARGET_TABLE}(dato_id)")

def fetch_existing_ids(conn: sqlite3.Connection):
    cur = conn.execute(f"SELECT dato_id FROM {TARGET_TABLE}")
    return {row[0] for row in cur.fetchall()}

def compute_normalized_log10(df: pd.DataFrame) -> pd.DataFrame:
    # tipi e ordinamento
    for c in [OPEN_COL, "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

    df = df.sort_values([GROUP_COL, DATE_COL])

    # lag close per ogni titolo
    df["lag_close"] = df.groupby(GROUP_COL)["close"].shift(1)

    # condizioni per log sicuro
    cond_open  = (df["lag_close"] > 0) & (df[OPEN_COL] > 0)
    cond_close = (df["lag_close"] > 0) & (df["close"]   > 0)
    cond_high  = (df["lag_close"] > 0) & (df["high"]    > 0)
    cond_low   = (df["lag_close"] > 0) & (df["low"]     > 0)

    # log base-10
    df["open_norm"]  = np.where(cond_open,  np.log10(df[OPEN_COL] / df["lag_close"]), np.nan)
    df["close_norm"] = np.where(cond_close, np.log10(df["close"]   / df["lag_close"]), np.nan)
    df["high_norm"]  = np.where(cond_high,  np.log10(df["high"]    / df["lag_close"]), np.nan)
    df["low_norm"]   = np.where(cond_low,   np.log10(df["low"]     / df["lag_close"]), np.nan)

    out = df[["id", GROUP_COL, DATE_COL, "open_norm", "close_norm", "high_norm", "low_norm"]].copy()
    out.rename(columns={"id": "dato_id"}, inplace=True)
    # Data in formato ISO string (YYYY-MM-DD) per coerenza in SQLite
    out[DATE_COL] = out[DATE_COL].dt.strftime("%Y-%m-%d")
    return out

def main():
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"DB non trovato: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        # Carica dati sorgente
        cols_csv = ", ".join(NEEDED_COLS)
        df_src = pd.read_sql_query(f"SELECT {cols_csv} FROM {SOURCE_TABLE}", conn)
        print(f"📦 Righe lette da {SOURCE_TABLE}: {len(df_src):,}")
        if df_src.empty:
            print("⚠️  Nessun dato in tabella sorgente. Fine.")
            return

        # Calcolo (log base-10)
        df_norm = compute_normalized_log10(df_src)
        print(f"🧮 Righe calcolate: {len(df_norm):,}")

        # Assicura tabella target con FK
        ensure_target_table(conn)

        # In modalità APPEND, evita duplicati su dato_id
        if not MODE_REPLACE:
            existing = fetch_existing_ids(conn)
            before = len(df_norm)
            if existing:
                df_norm = df_norm[~df_norm["dato_id"].isin(existing)]
            print(f"➖ Filtrate {before - len(df_norm):,} righe già presenti (append).")

        # Inserimento
        rows = list(df_norm.itertuples(index=False, name=None))
        placeholders = "(?, ?, ?, ?, ?, ?, ?)"
        sql = f"INSERT INTO {TARGET_TABLE} (dato_id, idTitolo, dataD, open_norm, close_norm, high_norm, low_norm) VALUES {placeholders}"
        conn.executemany(sql, rows)
        conn.commit()

        print(f"✅ Inserite {len(rows):,} righe in '{TARGET_TABLE}'.")
        print("ℹ️  Ricorda: questi valori sono log10. Per tornare al rapporto, usa 10**x; per percentuali, (10**x - 1)*100.")
    finally:
        conn.close()

if __name__ == "__main__":
    main()
