#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sqlite3
from datetime import datetime
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    from statsmodels.tsa.arima.model import ARIMA
except Exception:
    ARIMA = None


DDL_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS forecast_close_mean (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    idTitolo INTEGER NOT NULL,
    acronimo TEXT NOT NULL,
    metodo TEXT NOT NULL,
    orizzonte INTEGER NOT NULL,
    data_previsione DATE NOT NULL,
    data_target DATE NOT NULL,
    forecast_close_mean REAL NOT NULL,
    model_info TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (idTitolo) REFERENCES titolo(id)
);
"""


def read_prices(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
    SELECT p.idTitolo, t.acronimo, p.dataD, p.close_norm AS close
    FROM prezzi_norm p
    JOIN titolo t ON t.id = p.idTitolo
    WHERE p.close_norm IS NOT NULL
    ORDER BY p.idTitolo, p.dataD
    """
    df = pd.read_sql_query(query, conn, parse_dates=['dataD'])
    return df.dropna(subset=['close'])



def ensure_table(conn: sqlite3.Connection):
    with conn:
        conn.execute(DDL_CREATE_TABLE)


def moving_average_forecast(series: pd.Series, horizon: int, window: int):
    if len(series) < max(2, window):
        level = float(series.mean())
        info = {"method": "MA", "window": window, "fallback": "mean_all"}
    else:
        level = float(series.rolling(window=window).mean().iloc[-1])
        info = {"method": "MA", "window": window}
    preds = np.repeat(level, horizon)
    return preds, info


def best_arima_order(y: pd.Series, candidate_pdq=None, max_trials: int = 15):
    if ARIMA is None:
        return None, None, {"error": "statsmodels non disponibile"}

    if candidate_pdq is None:
        candidate_pdq = [(p, d, q) for p in (0, 1, 2)
                                   for d in (0, 1)
                                   for q in (0, 1, 2)]
    best_aic = np.inf
    best_res = None
    best_order = None
    tried = 0

    for order in candidate_pdq:
        if tried >= max_trials:
            break
        try:
            res = ARIMA(y, order=order, enforce_stationarity=False, enforce_invertibility=False).fit()
            tried += 1
            if np.isfinite(res.aic) and res.aic < best_aic:
                best_aic = res.aic
                best_res = res
                best_order = order
        except Exception:
            continue

    if best_res is not None:
        return best_order, best_res, {"aic": float(best_aic), "tried": tried}
    else:
        return None, None, {"error": "ARIMA fit failed", "tried": tried}


def arima_forecast(series: pd.Series, horizon: int):
    if len(series) < 20:
        return None, {"error": "serie troppo corta per ARIMA", "n": int(len(series))}
    order, res, meta = best_arima_order(series)
    if res is None:
        return None, meta
    preds = res.forecast(steps=horizon).values.astype(float)
    info = {"method": "ARIMA", "order": order, **meta}
    return preds, info


def write_forecasts(conn, df_fc: pd.DataFrame):
    cols = ["idTitolo", "acronimo", "metodo", "orizzonte", "data_previsione",
            "data_target", "forecast_close_mean", "model_info"]
    df_fc = df_fc[cols].copy()
    df_fc["model_info"] = df_fc["model_info"].apply(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else x)
    with conn:
        df_fc.to_sql("forecast_close_mean", conn, if_exists="append", index=False)


def run(db_path: str, horizon: int, ma_window: int, prefer_arima: bool,
        calendar: str = "B", holdout_days: int = 5):
    """
    holdout_days: numero di giorni finali (nel calendario effettivo della serie) da tenere come out-of-sample.
                  La previsione verrà generata SOLO sui primi 'horizon' giorni di holdout, così l'evaluator trova i reali.
    """
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    ensure_table(conn)

    df = read_prices(conn)
    if df.empty:
        print("⚠️ Nessun dato trovato in tabella 'dato'.")
        return

    if holdout_days < horizon:
        print(f"ℹ️ holdout_days ({holdout_days}) < horizon ({horizon}). Imposto holdout_days = {horizon}.")
        holdout_days = horizon

    now_date = pd.Timestamp(datetime.now().date())
    all_rows = []

    for (idTitolo, acronimo), g in df.groupby(["idTitolo", "acronimo"]):
        g = g.sort_values("dataD")

        # Frequenza: Business Days o Giorni naturali
        freq = "B" if calendar == "B" else "D"
        y = g.set_index("dataD")["close"].asfreq(freq)
        # Interpola eventuali buchi (festivi o dati mancanti)
        y = y.interpolate(method="time").ffill().bfill()

        n = len(y.index)
        if n <= holdout_days:
            print(f"⚠️ {acronimo}: dati insufficienti (n={n}) per tenere un holdout di {holdout_days} giorni. Salto.")
            continue

        # Train fino all'inizio dell'holdout
        train_end_idx = n - holdout_days  # esclusivo
        y_train = y.iloc[:train_end_idx]
        holdout_index = y.index[train_end_idx:]  # length = holdout_days

        if len(holdout_index) < horizon:
            print(f"⚠️ {acronimo}: holdout ha solo {len(holdout_index)} giorni, min richiesti {horizon}. Salto.")
            continue

        # Date future da prevedere: i primi 'horizon' giorni dell'holdout
        future_idx = holdout_index[:horizon]

        # 1) Baseline: MA sul train
        ma_preds, ma_info = moving_average_forecast(y_train.dropna(), horizon=horizon, window=ma_window)

        # 2) ARIMA sul train (opzionale)
        arima_preds = None
        arima_info = None
        if prefer_arima:
            arima_preds, arima_info = arima_forecast(y_train.dropna(), horizon=horizon)

        # Scelta modello
        if prefer_arima and arima_preds is not None:
            method = "ARIMA"
            preds = arima_preds
            info = {
                **arima_info,
                "train_start": str(y_train.index.min().date()),
                "train_end": str(y_train.index.max().date()),
                "holdout_start": str(holdout_index.min().date()),
                "holdout_end": str(holdout_index.max().date())
            }
        else:
            method = "MA"
            info = {
                **ma_info,
                "train_start": str(y_train.index.min().date()),
                "train_end": str(y_train.index.max().date()),
                "holdout_start": str(holdout_index.min().date()),
                "holdout_end": str(holdout_index.max().date())
            }
            if prefer_arima and arima_info is not None and "error" in arima_info:
                info["arima_fallback_reason"] = arima_info
            preds = ma_preds

        tmp = pd.DataFrame({
            "idTitolo": idTitolo,
            "acronimo": acronimo,
            "metodo": method,
            "orizzonte": horizon,
            "data_previsione": now_date,
            "data_target": future_idx,
            "forecast_close_mean": preds,
            "model_info": [info] * horizon
        })
        all_rows.append(tmp)

        print(f"✓ {acronimo}: metodo={method}, horizon={horizon}, train_end={y_train.index.max().date()}, "
              f"forecast_range=[{future_idx.min().date()} → {future_idx.max().date()}]")

    if all_rows:
        out = pd.concat(all_rows, ignore_index=True)
        write_forecasts(conn, out)
        print(f"\n✅ Inserite {len(out)} righe in 'forecast_close_mean' (previsioni nell'holdout) nel DB: {db_path}")
    else:
        print("⚠️ Nessuna previsione generata.")

    conn.close()


def main():
    parser = argparse.ArgumentParser(description="Forecast del prezzo 'close' medio per ciascun titolo, con holdout finale per la valutazione.")
    parser.add_argument("--db", default="trading.db", help="Percorso al database SQLite (es. ./miodb.sqlite)")
    parser.add_argument("--horizon", type=int, default=5, help="Orizzonte di previsione (giorni)")
    parser.add_argument("--ma-window", type=int, default=100, help="Finestra della media mobile")
    parser.add_argument("--prefer-arima", action="store_true", default=True, help="Prova ARIMA e usalo se riesce (forzato True)")
    
    parser.add_argument("--calendar", choices=["B", "D"], default="B", help="Calendario: B=business days, D=giorni naturali")
    parser.add_argument("--holdout-days", type=int, default=5, help="Giorni finali da tenere per holdout (>= horizon)")
    args = parser.parse_args()
    args.prefer_arima = True  #

    run(
        db_path=args.db,
        horizon=args.horizon,
        ma_window=args.ma_window,
        prefer_arima=args.prefer_arima,
        calendar=args.calendar,
        holdout_days=args.holdout_days
    )


if __name__ == "__main__":
    main()
