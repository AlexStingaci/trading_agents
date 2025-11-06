#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sqlite3
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from data_bridge import load_combined_prices


def build_signals_unified(conn, start: str, end: str, window: int = 100) -> pd.DataFrame:
    """
    Costruisce i segnali usando la STESSA finestra 'window' per SMA e LR.
    """
    return build_signals(conn, start, end, sma_window=window, lr_window=window)

def compute_sma_signal(df: pd.DataFrame, window: int = 100) -> pd.DataFrame:
    """
    SMA su un livello cumulato (somma dei log-return close_norm).
    No look-ahead: la SMA usata a t è calcolata fino a t-1 (via .shift(1)).
    """
    out = df.sort_values(["idTitolo", "dataD"]).copy()
    # Evita NaN a valle
    out = out.dropna(subset=["close_norm"]).copy()

    # Costruisco un "livello" cumulando i log-rendimenti (robusto per segnali relativi)
    out["lvl"] = out.groupby("idTitolo")["close_norm"].cumsum()

    # SMA su lvl e shift al passato per non guardare il futuro
    sma = out.groupby("idTitolo")["lvl"].transform(lambda s: s.rolling(window).mean())
    out[f"sma{window}"] = sma.shift(1)

    # Segnale: livello attuale sotto la SMA (sottovalutato)
    out["lvl_prev"] = out["lvl"]
    out["signal_sma"] = out["lvl_prev"] < out[f"sma{window}"]

    # Gap (più negativo ⇒ più "sconto")
    out["sma_gap"] = (out["lvl_prev"] - out[f"sma{window}"]) / out[f"sma{window}"]

    return out.drop(columns=["lvl"])

def _lr_predict_next(y: np.ndarray) -> float:
    X = np.arange(len(y)).reshape(-1, 1)
    model = LinearRegression().fit(X, y)
    return float(model.predict([[len(y)]])[0])
 # pred per t (successivo)

def compute_lr_signal(df: pd.DataFrame, window: int = 100, min_points: int = 20) -> pd.DataFrame:
    """
    Regressione lineare sul livello cumulato dei log-return (lvl).
    Fit su [t-window, t-1], predice t (no look-ahead).
    Segnale: lvl_t < lr_pred_t  => sotto-trend ⇒ buy.
    """

    if min_points is None:
        min_points = max(20, window // 2)

    out = df.sort_values(["idTitolo", "dataD"]).copy()
    # Evita NaN a monte
    out = out.dropna(subset=["close_norm"]).copy()

    out["lvl"] = out.groupby("idTitolo")["close_norm"].cumsum()
    out["lr_pred"] = np.nan

    for idT, g in out.groupby("idTitolo"):
        lv = g["lvl"].values
        idx = g.index.values
        for i in range(len(g)):
            start = max(0, i - window)
            # finestra che si ferma a t-1
            y = lv[start:i]
            # filtra NaN/Inf per robustezza
            y = y[np.isfinite(y)]
            if len(y) >= min_points:
                out.loc[idx[i], "lr_pred"] = _lr_predict_next(y)

    out["signal_lr"] = out["lvl"] < out["lr_pred"]
    out["lr_gap"] = (out["lvl"] - out["lr_pred"]) / out["lr_pred"]
    return out.drop(columns=["lvl"])


def build_signals(conn: sqlite3.Connection, start: str, end: str, sma_window=100, lr_window=100) -> pd.DataFrame:
    base = load_combined_prices(conn, start, end)
    base = base.dropna(subset=["close_norm","adj_close"]).reset_index(drop=True)

    sma = compute_sma_signal(base, window=sma_window)
    # PASSA min_points=lr_window per allineare il requisito minimo di punti alla finestra
    lr  = compute_lr_signal(base, window=lr_window)  # niente min_points=lr_window


    out = base.merge(
        sma[["idTitolo","dataD",f"sma{sma_window}","signal_sma","sma_gap"]],
        on=["idTitolo","dataD"], how="left"
    ).merge(
        lr[["idTitolo","dataD","lr_pred","signal_lr","lr_gap"]],
        on=["idTitolo","dataD"], how="left"
    )
    return out.sort_values(["dataD","idTitolo"]).reset_index(drop=True)

