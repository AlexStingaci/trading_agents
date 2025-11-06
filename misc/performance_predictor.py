#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
import json


def read_forecasts(conn):
    """
    Legge le previsioni dalla tabella 'forecast_close_mean'
    """
    query = """
    SELECT idTitolo, acronimo, metodo, orizzonte, data_previsione, data_target,
           forecast_close_mean, model_info
    FROM forecast_close_mean
    ORDER BY idTitolo, data_previsione, data_target
    """
    df = pd.read_sql_query(query, conn, parse_dates=['data_previsione', 'data_target'])
    return df


def read_actuals(conn):
    query = "SELECT idTitolo, dataD, close_norm AS actual_close FROM prezzi_norm WHERE close_norm IS NOT NULL"
    df = pd.read_sql_query(query, conn, parse_dates=['dataD'])
    return df.rename(columns={'dataD': 'data_target'})



def join_forecast_actual(forecasts, actuals):
    """
    Unisce previsioni e dati reali
    """
    df = forecasts.merge(actuals, how="left", on=["idTitolo", "data_target"])
    df = df.dropna(subset=['actual_close'])  # elimina previsioni senza target osservato
    return df


def compute_metrics(df):
    """
    Calcola MAE, RMSE, MAPE per ciascun gruppo (titolo, metodo, orizzonte)
    """
    def _mape(y_true, y_pred):
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    metrics = []

    for (idTitolo, acronimo, metodo, orizzonte), g in df.groupby(["idTitolo", "acronimo", "metodo", "orizzonte"]):
        y_true = g["actual_close"].values
        y_pred = g["forecast_close_mean"].values
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mape = _mape(y_true, y_pred)

        metrics.append({
            "idTitolo": idTitolo,
            "acronimo": acronimo,
            "metodo": metodo,
            "orizzonte": orizzonte,
            "n_samples": len(g),
            "MAE": mae,
            "RMSE": rmse,
            "MAPE": mape
        })

    return pd.DataFrame(metrics)


def save_results(conn, df_metrics):
    """
    Salva i risultati in una nuova tabella forecast_performance
    """
    DDL = """
    CREATE TABLE IF NOT EXISTS forecast_performance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        idTitolo INTEGER,
        acronimo TEXT,
        metodo TEXT,
        orizzonte INTEGER,
        n_samples INTEGER,
        MAE REAL,
        RMSE REAL,
        MAPE REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (idTitolo) REFERENCES titolo(id)
    )
    """
    conn.execute(DDL)
    with conn:
        df_metrics.to_sql("forecast_performance", conn, if_exists="append", index=False)


def run(db_path, save=False, show=True):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")

    forecasts = read_forecasts(conn)
    actuals = read_actuals(conn)
    df = join_forecast_actual(forecasts, actuals)

    if df.empty:
        print("⚠️ Nessuna previsione confrontabile con dati reali.")
        return

    metrics = compute_metrics(df)

    if show:
        print("\n📊 Risultati per titolo / metodo / orizzonte:")
        print(metrics.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

    if save:
        save_results(conn, metrics)
        print(f"\n✅ Salvati {len(metrics)} record in 'forecast_performance'.")

    conn.close()


def main():
    parser = argparse.ArgumentParser(description="Valutazione performance dei forecast dal DB SQLite.")
    parser.add_argument("--db", default="trading.db", help="Percorso al database SQLite")
    parser.add_argument("--save", action="store_true", help="Salva i risultati nel DB (tabella forecast_performance)")
    args = parser.parse_args()

    run(db_path=args.db, save=args.save)


if __name__ == "__main__":
    main()
