#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sqlite3
import pandas as pd
import numpy as np
from datetime import date, timedelta
import yfinance as yf

DDL_YF_RAW = """
CREATE TABLE IF NOT EXISTS prezzi_yf_raw (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    idTitolo INTEGER NOT NULL,
    dataD DATE NOT NULL,
    adj_close REAL NOT NULL,
    UNIQUE(idTitolo, dataD)
);
"""

DDL_YF_NORM = """
CREATE TABLE IF NOT EXISTS prezzi_norm_yf (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    idTitolo INTEGER NOT NULL,
    dataD DATE NOT NULL,
    open_norm REAL,
    close_norm REAL,
    high_norm REAL,
    low_norm REAL,
    UNIQUE(idTitolo, dataD)
);
"""

def _table_exists(conn, name: str) -> bool:
    import pandas as pd
    q = "SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name=?"
    return pd.read_sql_query(q, conn, params=[name]).shape[0] > 0



def _get_tickers_map(conn: sqlite3.Connection) -> dict:
    """Ritorna {acronimo -> idTitolo} e viceversa."""
    df = pd.read_sql_query("SELECT id, acronimo FROM titolo", conn)
    a2i = dict(zip(df["acronimo"], df["id"]))
    i2a = dict(zip(df["id"], df["acronimo"]))
    return a2i, i2a

def _db_last_date_norm(conn, idTitolo: int) -> pd.Timestamp | None:
    q = "SELECT MAX(dataD) AS maxd FROM prezzi_norm WHERE idTitolo=?"
    df = pd.read_sql_query(q, conn, params=[idTitolo], parse_dates=["maxd"])
    return df["maxd"].iloc[0] if not df.empty else None

def _db_last_date_raw(conn, idTitolo: int) -> pd.Timestamp | None:
    # Se hai 'dato.close' nel DB, usalo come “raw”
    q = "SELECT MAX(dataD) AS maxd FROM dato WHERE idTitolo=?"
    try:
        df = pd.read_sql_query(q, conn, params=[idTitolo], parse_dates=["maxd"])
        return df["maxd"].iloc[0] if not df.empty else None
    except Exception:
        return None

def _yf_download_to_db(conn, idTitolo: int, acronimo: str, start: str, end: str):
    """Scarica YF [start,end) e salva in prezzi_yf_raw + prezzi_norm_yf con log10 ratio vs close t-1 (no look-ahead)."""
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute(DDL_YF_RAW)
    conn.execute(DDL_YF_NORM)

    df = yf.download(acronimo, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        return 0

    df = df.sort_index()
    # Raw
    raw = df[["Adj Close", "Open", "High", "Low"]].rename(columns={"Adj Close": "adj_close"})
    raw.index = pd.to_datetime(raw.index).date
    raw = raw.reset_index().rename(columns={"index": "dataD"})
    raw["idTitolo"] = idTitolo

    # Norm: log10 ratio vs adj_close(t-1)
    prev = df["Adj Close"].shift(1)
    norm = pd.DataFrame({
        "open_norm":  np.log10((df["Open"] / prev).replace([0, np.inf, -np.inf], np.nan)),
        "close_norm": np.log10((df["Adj Close"] / prev).replace([0, np.inf, -np.inf], np.nan)),
        "high_norm":  np.log10((df["High"] / prev).replace([0, np.inf, -np.inf], np.nan)),
        "low_norm":   np.log10((df["Low"] / prev).replace([0, np.inf, -np.inf], np.nan)),
    }).dropna()
    norm.index = pd.to_datetime(norm.index).date
    norm = norm.reset_index().rename(columns={"index": "dataD"})
    norm["idTitolo"] = idTitolo

    with conn:
        raw[["idTitolo", "dataD", "adj_close"]].to_sql("prezzi_yf_raw", conn, if_exists="append", index=False)
        norm[["idTitolo","dataD","open_norm","close_norm","high_norm","low_norm"]].to_sql("prezzi_norm_yf", conn, if_exists="append", index=False)
    return len(raw)

def sync_missing_with_yahoo(conn: sqlite3.Connection, start: str, end: str, tickers: list[str] | None = None):
    """
    Riempie i giorni mancanti tra `start` e `end` usando Yahoo Finance.
    - Crea le tabelle prezzi_yf_raw (Adj Close/Close) e prezzi_norm_yf (log10 ratio) se non esistono.
    - Per ogni acronimo in `titolo` (o nella lista `tickers`), scarica solo dal giorno successivo all'ultima data disponibile
      (considerando sia i tuoi dati locali che eventuali dati YF già presenti).
    - Usa 'Adj Close' se disponibile, altrimenti 'Close' (con auto_adjust=True va bene 'Close').

    Parametri:
      conn    : connessione sqlite3 aperta
      start   : 'YYYY-MM-DD' (inclusa)
      end     : 'YYYY-MM-DD' (inclusa)
      tickers : lista opzionale di acronimi da sincronizzare; None = tutti in 'titolo'
    """
    import pandas as pd
    import numpy as np
    from datetime import timedelta
    import yfinance as yf

    # 1) Crea tabelle di destinazione (idempotente)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS prezzi_yf_raw (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      idTitolo INTEGER NOT NULL,
      dataD DATE NOT NULL,
      adj_close REAL NOT NULL,
      UNIQUE(idTitolo, dataD)
    )""")
    conn.execute("""
    CREATE TABLE IF NOT EXISTS prezzi_norm_yf (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      idTitolo INTEGER NOT NULL,
      dataD DATE NOT NULL,
      open_norm  REAL,
      close_norm REAL,
      high_norm  REAL,
      low_norm   REAL,
      UNIQUE(idTitolo, dataD)
    )""")

    # 2) Mappa acronimo <-> idTitolo
    tickers_df = pd.read_sql_query("SELECT id, acronimo FROM titolo", conn)
    if tickers_df.empty:
        print("[YF] Nessun titolo in tabella 'titolo'. Interrompo.")
        return

    acr2id = dict(zip(tickers_df["acronimo"], tickers_df["id"]))
    acr_list = list(acr2id.keys()) if not tickers else [t for t in tickers if t in acr2id]

    start_date = pd.to_datetime(start).date()
    end_date   = pd.to_datetime(end).date()

    def _max_date_for(query: str, idT: int) -> pd.Timestamp | None:
        d = pd.read_sql_query(query, conn, params=[idT], parse_dates=["maxd"])
        return d["maxd"].iloc[0].date() if (not d.empty and pd.notnull(d["maxd"].iloc[0])) else None

    for acr in acr_list:
        idT = acr2id[acr]
        try:
            # 3) Trova l'ultima data disponibile tra locale (prezzi_norm/dato) e YF (prezzi_norm_yf/prezzi_yf_raw)
            last_norm_db = _max_date_for("SELECT MAX(dataD) AS maxd FROM prezzi_norm    WHERE idTitolo=?", idT) \
                           if pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table' AND name='prezzi_norm'", conn).shape[0] else None
            last_raw_db  = _max_date_for("SELECT MAX(dataD) AS maxd FROM dato           WHERE idTitolo=?", idT) \
                           if pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table' AND name='dato'", conn).shape[0] else None
            last_norm_yf = _max_date_for("SELECT MAX(dataD) AS maxd FROM prezzi_norm_yf WHERE idTitolo=?", idT)
            last_raw_yf  = _max_date_for("SELECT MAX(dataD) AS maxd FROM prezzi_yf_raw  WHERE idTitolo=?", idT)

            candidates = [d for d in [last_norm_db, last_raw_db, last_norm_yf, last_raw_yf] if d is not None]
            last_any = max(candidates) if candidates else None

            # 4) Intervallo da scaricare: dal giorno dopo l'ultimo disponibile fino a end (YF è end-exclusive → +1 giorno)
            dl_start = max(start_date, (last_any + timedelta(days=1)) if last_any else start_date)
            dl_end   = end_date + timedelta(days=1)
            if dl_start > end_date:
                # niente da scaricare per questo ticker
                continue

            print(f"[YF] Scarico {acr} {dl_start}→{end_date} …")

            def _dl(acr, start, end, auto_adj):
                return yf.download(
                    acr,
                    start=str(start),
                    end=str(end),
                    auto_adjust=auto_adj,
                    progress=False,
                    group_by="column"  # ← colonne piatte: Open, High, Low, Close, Adj Close, Volume
                )

            # 1° tentativo: auto_adjust=True (preferito)
            df = _dl(acr, dl_start, dl_end, auto_adj=True)

            # Se vuoto o senza colonne utili, 2° tentativo: auto_adjust=False
            if df is None or df.empty:
                print(f"[YF] {acr}: nessun dato con auto_adjust=True. Riprovo con auto_adjust=False.")
                df = _dl(acr, dl_start, dl_end, auto_adj=False)

            if df is None or df.empty:
                print(f"[YF] {acr}: nessun dato scaricato (ticker non valido/nessuna seduta). Salto.")
                continue

            df = df.sort_index()

            # Helper per scegliere la colonna prezzo e le OHLC
            def _pick_price_columns(frame: pd.DataFrame):
                cols = list(frame.columns)
                lower_map = {str(c).lower(): c for c in cols}
                # preferisci 'adj close' se esiste
                if "adj close" in lower_map:
                    price_col = lower_map["adj close"]
                elif "close" in lower_map:
                    price_col = lower_map["close"]
                else:
                    # fallback: qualsiasi colonna che contenga 'close'
                    matches = [c for c in cols if "close" in str(c).lower()]
                    price_col = matches[0] if matches else None
                # OHLC robusti (se non ci sono, ricadi sul price_col)
                def _pick(name):
                    for key in (name, name.capitalize(), name.upper()):
                        if key in frame.columns:
                            return frame[key]
                    # fallback: usa il prezzo
                    return frame[price_col] if price_col in frame.columns else None

                if price_col is None or price_col not in frame.columns:
                    return None, None, None, None, None

                open_s  = _pick("Open")
                high_s  = _pick("High")
                low_s   = _pick("Low")
                close_s = frame[price_col]
                return price_col, open_s, high_s, low_s, close_s

            price_col, open_s, high_s, low_s, close_s = _pick_price_columns(df)

            if price_col is None or close_s is None:
                print(f"[YF] {acr}: nessuna colonna 'Adj Close'/'Close' (colonne viste: {list(df.columns)}). Salto.")
                continue

            # RAW per i trade (usa la colonna scel­ta come 'adj_close')
            raw = close_s.to_frame("adj_close").copy()
            raw.index = pd.to_datetime(raw.index).date
            raw = raw.reset_index().rename(columns={"index": "dataD"})
            raw["idTitolo"] = idT

            # NORM: log10 ratio vs prezzo(t-1); per OHLC usa se disponibili, altrimenti ricadi su 'close_s'
            prev_price = close_s.shift(1)
            import numpy as np
            # se qualche serie OHLC è None, usa close_s
            if open_s is None: open_s = close_s
            if high_s is None: high_s = close_s
            if low_s  is None: low_s  = close_s

            norm = pd.DataFrame({
                "open_norm":  np.log10((open_s  / prev_price).replace([0, np.inf, -np.inf], np.nan)),
                "close_norm": np.log10((close_s / prev_price).replace([0, np.inf, -np.inf], np.nan)),
                "high_norm":  np.log10((high_s  / prev_price).replace([0, np.inf, -np.inf], np.nan)),
                "low_norm":   np.log10((low_s   / prev_price).replace([0, np.inf, -np.inf], np.nan)),
            }).dropna()

            norm.index = pd.to_datetime(norm.index).date
            norm = norm.reset_index().rename(columns={"index": "dataD"})
            norm["idTitolo"] = idT

            with conn:
                raw[["idTitolo", "dataD", "adj_close"]].to_sql("prezzi_yf_raw", conn, if_exists="append", index=False)
                norm[["idTitolo", "dataD", "open_norm", "close_norm", "high_norm", "low_norm"]].to_sql(
                    "prezzi_norm_yf", conn, if_exists="append", index=False
                )

            print(f"[YF] {acr}: inserite {len(raw)} righe RAW e {len(norm)} NORM. (price_col={price_col})")



        except Exception as e:
            # Non bloccare l'intera sync per un ticker problematico
            print(f"[YF] Errore su {acr}: {e}. Continuo con i prossimi.")

def load_combined_prices(conn, start: str, end: str) -> pd.DataFrame:
    import pandas as pd

    # --- NORMALIZZATI: priorità al tuo DB (prezzi_norm), poi YF (prezzi_norm_yf) ---
    norm_db = pd.DataFrame(columns=["idTitolo","acronimo","dataD","close_norm"])
    if _table_exists(conn, "prezzi_norm"):
        q_norm_db = """
            SELECT p.idTitolo, t.acronimo, p.dataD, p.close_norm
            FROM prezzi_norm p
            JOIN titolo t ON t.id = p.idTitolo
            WHERE p.dataD BETWEEN ? AND ?
        """
        norm_db = pd.read_sql_query(q_norm_db, conn, params=[start, end], parse_dates=["dataD"])

    norm_yf = pd.DataFrame(columns=["idTitolo","acronimo","dataD","close_norm"])
    if _table_exists(conn, "prezzi_norm_yf"):
        q_norm_yf = """
            SELECT p.idTitolo, t.acronimo, p.dataD, p.close_norm
            FROM prezzi_norm_yf p
            JOIN titolo t ON t.id = p.idTitolo
            WHERE p.dataD BETWEEN ? AND ?
        """
        norm_yf = pd.read_sql_query(q_norm_yf, conn, params=[start, end], parse_dates=["dataD"])

    frames_norm = [df for df in (norm_db, norm_yf) if not df.empty]
    if frames_norm:
        norm = pd.concat(frames_norm, ignore_index=True).drop_duplicates(
            subset=["idTitolo","dataD"], keep="first"
        )
    else:
        norm = pd.DataFrame(columns=["idTitolo","acronimo","dataD","close_norm"])

    # --- RAW per i trade: priorità al tuo DB (dato.close), poi YF (prezzi_yf_raw) ---
    raw_db = pd.DataFrame(columns=["idTitolo","acronimo","dataD","adj_close"])
    if _table_exists(conn, "dato"):
        q_raw_db = """
            SELECT d.idTitolo, t.acronimo, d.dataD, d.close AS adj_close
            FROM dato d
            JOIN titolo t ON t.id = d.idTitolo
            WHERE d.close IS NOT NULL
              AND d.dataD BETWEEN ? AND ?
        """
        raw_db = pd.read_sql_query(q_raw_db, conn, params=[start, end], parse_dates=["dataD"])

    raw_yf = pd.DataFrame(columns=["idTitolo","acronimo","dataD","adj_close"])
    if _table_exists(conn, "prezzi_yf_raw"):
        q_raw_yf = """
            SELECT p.idTitolo, t.acronimo, p.dataD, p.adj_close
            FROM prezzi_yf_raw p
            JOIN titolo t ON t.id = p.idTitolo
            WHERE p.dataD BETWEEN ? AND ?
        """
        raw_yf = pd.read_sql_query(q_raw_yf, conn, params=[start, end], parse_dates=["dataD"])

    frames_raw = [df for df in (raw_db, raw_yf) if not df.empty]
    if frames_raw:
        raw = pd.concat(frames_raw, ignore_index=True).drop_duplicates(
            subset=["idTitolo","dataD"], keep="first"
        )
    else:
        raw = pd.DataFrame(columns=["idTitolo","acronimo","dataD","adj_close"])

    # --- JOIN finale e pulizia minima ---
    base = norm.merge(raw, on=["idTitolo","acronimo","dataD"], how="inner") \
               .dropna(subset=["close_norm","adj_close"]) \
               .sort_values(["dataD","idTitolo"]).reset_index(drop=True)
    return base
