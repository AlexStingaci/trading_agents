# trading_agent.py
# ==============================================================
# Backtester multi-combinazione con:
# - compra su ribasso (buy-on-dip) con livelli multipli
# - stop-loss multipli
# - griglia TP
# - sliding window SMA/LR in griglia, con opzione "stessa finestra"
# - rolling windows di 1 anno con CSV detail e avg
# ==============================================================

import argparse
import dataclasses
import datetime
import sqlite3
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# importa la tua build_signals
from predicter import build_signals, build_signals_unified
import os
import hashlib
import pickle
from multiprocessing import get_context



# -----------------------------
# Data structures
# -----------------------------
@dataclass
class Config:
    db_path: str
    start: str
    end: str

    # capitale & costi
    start_cash: float = 10_000.0
    commission: float = 1.0
    min_spend: float = 1_000.0
    min_price: float = 1.0

    # indicator windows (fallback singoli)
    sma_window: int = 100
    lr_window: int = 100

    # flags vari
    confirm_both: bool = False
    auto_sync: bool = False
    tickers: Optional[List[str]] = None

    # griglie principali
    tp_list: List[float] = dataclasses.field(default_factory=lambda: [0.01, 0.02, 0.03])
    stop_loss: float = 0.03
    stop_loss_list: Optional[List[float]] = None  # es. [0, 0.10, 0.20]
    buy_on_dip: Optional[List[float]] = None      # es. [0.05, 0.10, 0.15]; None = usa segnali

    # griglia sliding-window
    sma_windows_list: Optional[List[int]] = None
    lr_windows_list: Optional[List[int]] = None

    # gestione portafoglio extra (se usati altrove)
    alloc_pct: float = 0.2
    max_positions: int = 100

        # realismo esecuzione
    min_holding_days: int = 0     # es. 3 o 5 per limitare turnover
    slippage_bps: float = 0.0     # es. 10 = 0.10% (buy più caro, sell più basso)


    # Config dataclass — AGGIUNGI questo campo
    set_aside_pct_list: Optional[List[float]] = None

    # --- nel dataclass Config ---
    buy_amount_list: Optional[List[float]] = None
    exclusive_per_ticker: bool = False  # nuovo toggle del lock globale



    # debug
    debug: bool = False


@dataclass
class Position:
    idTitolo: int
    acronimo: str
    qty: int
    entry_price: float
    entry_time: datetime.date
    entry_commission: float = 0.0
    tp: float = 0.0
    strategy: str = ""


@dataclass
class Bookkeeping:
    cash: float
    reserved_total: float = 0.0
    realized_pnl: float = 0.0
    liquidation_pnl: float = 0.0


# -----------------------------
# Helpers
# -----------------------------
def _safe_dump_pickle(obj, path: str):
    """Scrive un pickle in modo atomico per evitare file corrotti."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)  # atomico su piattaforme moderne


def _safe_load_pickle(path: str):
    """Carica un pickle con gestione di errori; se corrotto, solleva eccezione specifica."""
    with open(path, "rb") as f:
        return pickle.load(f)

def _choose_candidates(day_df: pd.DataFrame,
                       strategy: str,
                       sma_window: int,
                       lr_window: int,
                       confirm_both: bool,
                       dip: Optional[float] = None) -> pd.DataFrame:
    """
    Se dip è valorizzato → seleziona i titoli con pct_chg_1d <= -dip (buy-on-dip)
    MA (patch): richiede anche conferma dei segnali della strategia.
      - confirm_both=False: dip AND (signal_sma se strategy=='sma' altrimenti signal_lr)
      - confirm_both=True:  dip AND signal_sma AND signal_lr
    Se dip è None → usa i soli segnali come prima.
    """
    df = day_df.copy()

    # --- BUY-ON-DIP + conferma segnali (patch) ---
    if dip is not None:
        if "pct_chg_1d" not in df.columns:
            return df.iloc[0:0].copy()

        dip_mask = df["pct_chg_1d"] <= -float(dip)

        if confirm_both:
            sig_mask = df.get("signal_sma", False) & df.get("signal_lr", False)
        else:
            if strategy.lower() == "sma":
                sig_mask = df.get("signal_sma", False)
            elif strategy.lower() == "lr":
                sig_mask = df.get("signal_lr", False)
            else:
                sig_mask = False

        cand = df[dip_mask & sig_mask].copy()
        # priorità: prima chi è sceso di più (più negativo = prima)
        cand["priority"] = cand["pct_chg_1d"]
        return cand.sort_values("priority")

    # --- SOLO SEGNALI (comportamento invariato) ---
    if confirm_both:
        df = df[(df.get("signal_sma", False)) & (df.get("signal_lr", False))].copy()
    else:
        if strategy.lower() == "sma":
            df = df[df.get("signal_sma", False)].copy()
        elif strategy.lower() == "lr":
            df = df[df.get("signal_lr", False)].copy()
        else:
            df = df.iloc[0:0].copy()

    if strategy.lower() == "sma" and "sma_gap" in df.columns:
        df = df.sort_values("sma_gap")      # più sconto prima
    elif strategy.lower() == "lr" and "lr_gap" in df.columns:
        df = df.sort_values("lr_gap")       # più sotto-trend prima
    return df



# === BEGIN PATCH A: cached _day_iterator_from_signals ===
CACHE_DIR = os.path.join(os.path.dirname(__file__), "signal_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

def _signals_cache_path(db_path: str, start: str, end: str, sma_w: int, lr_w: int) -> str:
    key = f"{os.path.abspath(db_path)}|{start}|{end}|sma{int(sma_w)}|lr{int(lr_w)}"
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return os.path.join(CACHE_DIR, f"signals_{h}.pkl")

def _day_iterator_from_signals(cfg, sma_w: int, lr_w: int):
    """
    Yield (day, df_for_day) usando cache su disco per build_signals.
    NOVITÀ: supporto 'signals_cache_scope' = "global" (default: "window").
      - "window": cache dipende da (start,end,sma,lr) [comportamento attuale]
      - "global": cache una volta per (sma,lr) su (cfg.global_start,cfg.global_end),
                  poi qui filtriamo sul range (cfg.start,cfg.end) della finestra.
    """
    scope = getattr(cfg, "signals_cache_scope", "window")
    if scope == "global":
        build_start = getattr(cfg, "global_start", cfg.start)
        build_end   = getattr(cfg, "global_end",   cfg.end)
        cache_path  = _signals_cache_path(cfg.db_path, "__GLOBAL__", "__GLOBAL__", sma_w, lr_w)
    else:
        build_start = cfg.start
        build_end   = cfg.end
        cache_path  = _signals_cache_path(cfg.db_path, cfg.start, cfg.end, sma_w, lr_w)

    use_cache = not bool(getattr(cfg, "force_rebuild_signals", False))
    df = None

    # Prova cache
    if use_cache and os.path.exists(cache_path):
        try:
            if getattr(cfg, "debug", False):
                print(f"[SIG] Cache FOUND → {cache_path}")
            df = _safe_load_pickle(cache_path)
        except Exception as e:
            try:
                os.remove(cache_path)
                if getattr(cfg, "debug", False):
                    print(f"[SIG][WARN] Cache corrotta rimossa: {cache_path} ({e})")
            except Exception:
                pass
            df = None

    # Build se cache mancante
    if df is None:
        t0 = datetime.datetime.now()
        if getattr(cfg, "debug", False):
            msg_scope = f"{build_start}→{build_end}" + (" [GLOBAL]" if scope == "global" else "")
            print(f"[SIG] Build signals START (sma={sma_w}, lr={lr_w}) {msg_scope} | cache={os.path.basename(cache_path)}")
        conn = sqlite3.connect(cfg.db_path)
        try:
            if sma_w == lr_w:
                df = build_signals_unified(conn, build_start, build_end, window=sma_w)
            else:
                df = build_signals(conn, build_start, build_end, sma_window=sma_w, lr_window=lr_w)
        finally:
            conn.close()
        t1 = datetime.datetime.now()
        if getattr(cfg, "debug", False):
            dt = (t1 - t0).total_seconds()
            print(f"[SIG] Build signals END   (elapsed {dt:.2f}s) rows={len(df)}")

        # salva cache (se non forzato)
        try:
            if not bool(getattr(cfg, "force_rebuild_signals", False)):
                _safe_dump_pickle(df, cache_path)
                if getattr(cfg, "debug", False):
                    print(f"[SIG] Cache SAVED → {cache_path}")
        except Exception as e:
            if getattr(cfg, "debug", False):
                print(f"[SIG][WARN] Cache save failed: {e}")

    if getattr(cfg, "debug", False):
        print(f"[SIG] build_signals(sma={sma_w}, lr={lr_w}) -> shape={df.shape}")

    # Normalizza date e filtra sul range FINESTRA (sempre)
    df = df.copy()
    df["dataD"] = pd.to_datetime(df["dataD"]).dt.date
    s_date = pd.to_datetime(cfg.start).date()
    e_date = pd.to_datetime(cfg.end).date()
    df = df[(df["dataD"] >= s_date) & (df["dataD"] < e_date)]

    # Colonna prezzo + pct_chg_1d se assente
    price_col = None
    for cand in ("adj_close", "close", "prezzo", "px"):
        if cand in df.columns:
            price_col = cand
            break
    if price_col is None:
        raise RuntimeError("Nessuna colonna prezzo trovata (es. adj_close/close)")

    if "pct_chg_1d" not in df.columns or df["pct_chg_1d"].isna().all():
        grp_key = "idTitolo" if "idTitolo" in df.columns else ("acronimo" if "acronimo" in df.columns else None)
        sort_keys = [k for k in (grp_key, "dataD") if k]
        if sort_keys:
            df = df.sort_values(sort_keys).reset_index(drop=True)
        if grp_key:
            df["__prev_px"] = df.groupby(grp_key)[price_col].shift(1)
        else:
            df["__prev_px"] = df[price_col].shift(1)
        df["pct_chg_1d"] = (df[price_col] / df["__prev_px"] - 1.0)
        df.drop(columns=["__prev_px"], inplace=True)

    if getattr(cfg, "tickers", None):
        col = "acronimo" if "acronimo" in df.columns else ("idTitolo" if "idTitolo" in df.columns else None)
        if col is not None:
            df = df[df[col].isin(cfg.tickers)].copy()

    for day, g in df.groupby("dataD", sort=True):
        yield day, g


# === END PATCH A ===
# -----------------------------
# Core backtest
# -----------------------------
def _simulate_serial_orig(cfg):
    """
    Esegue la simulazione su tutte le combinazioni:
      (sma_window, lr_window) × strategy ∈ {sma, lr} × tp_list × stop_loss_list × buy_on_dip
    Ritorna (trades_df, summary_df).
    """
    sl_list = (cfg.stop_loss_list if cfg.stop_loss_list else [cfg.stop_loss])
    dip_list = (cfg.buy_on_dip if cfg.buy_on_dip else [None])

    sma_list = (cfg.sma_windows_list if cfg.sma_windows_list else [cfg.sma_window])
    lr_list  = (cfg.lr_windows_list  if cfg.lr_windows_list  else [cfg.lr_window])

    same_window_mode = (
        sma_list is not None and lr_list is not None and
        len(sma_list) == len(lr_list) and all(a == b for a, b in zip(sma_list, lr_list))
    )

    set_aside_list = (cfg.set_aside_pct_list if cfg.set_aside_pct_list else [0.5])
    buy_list = (cfg.buy_amount_list if cfg.buy_amount_list else [None])

    if same_window_mode:
        # usa (w, w) e NON il prodotto cartesiano
        window_pairs = [(w, w) for w in sma_list]
    else:
        # comportamento precedente: prodotto cartesiano
        window_pairs = [(s, l) for s in sma_list for l in lr_list]

    trades_log: List[dict] = []
    rows: List[dict] = []

    for sma_w, lr_w in window_pairs:
        if cfg.debug:
            print(f"[DEBUG] Avvio blocco: SMA={sma_w}, LR={lr_w}", flush=True)

        # Portafogli/Books SOLO per questa coppia
        portfolios: Dict[Tuple[str, float, float, Optional[float]], Dict[int, Position]] = {}
        books: Dict[Tuple[str, float, float, Optional[float]], Bookkeeping] = {}

        for strategy in ("sma", "lr"):
            for tp in cfg.tp_list:
                for sl in sl_list:
                    for dip in dip_list:
                        for set_aside in set_aside_list:
                            for buy_amt in buy_list:
                                key = (strategy, tp, sl, dip, set_aside, buy_amt)
                                portfolios[key] = {}
                                books[key] = Bookkeeping(cash=cfg.start_cash)

        # 🔒 Lock globali per evitare duplicazioni cross-combinazione (per questa coppia)
        global_open = set()  # idTitolo attualmente aperti in QUALSIASI combinazione

        day_iterator = _day_iterator_from_signals(cfg, sma_w, lr_w)
        last_day: Optional[datetime.date] = None

        for day, day_df in day_iterator:
            last_day = day

            # 🔒 Per non comprare lo stesso ticker più volte nello stesso giorno (across combinazioni)
            bought_today = set()

            # ==========================
            # 1) TP/SL update (SELL)
            # ==========================
            for key, port in list(portfolios.items()):
                strategy, tp, sl, dip, set_aside, buy_amt = key
                book = books[key]

                for idT, pos in list(port.items()):
                    row = day_df[day_df["idTitolo"] == idT]
                    if row.empty:
                        continue
                    px = float(row["adj_close"].iloc[0]) if "adj_close" in row.columns else float(row["close"].iloc[0])

                    tp_px = pos.entry_price * (1.0 + tp)
                    sl_px = pos.entry_price * (1.0 - sl) if (sl is not None and sl > 0) else -np.inf

                    hit_tp = px >= tp_px
                    hit_sl = px <= sl_px

                    if hit_tp or hit_sl:
                        # Profitti/proceeds della chiusura
                        proceeds = pos.qty * px
                        commission = cfg.commission
                        gross = (px - pos.entry_price) * pos.qty
                        net_profit = gross - commission

                        # 🔹 Accantona SOLO su TP e SOLO se il NET è positivo: 50% del net
                        reserve_add = 0.0
                        if hit_tp and net_profit > 0:
                            reserve_add = float(set_aside) * net_profit
                            book.reserved_total += reserve_add

                        # Cassa: incassa i proceeds meno commissione e meno la quota accantonata
                        book.cash += proceeds - commission - reserve_add
                        # PnL contabile: resta il net completo (indipendente dalla riserva)
                        book.realized_pnl += net_profit

                        # Chiudi posizione
                        del port[idT]

                        # ✅ libera il lock globale per questo ticker
                        # ✅ libera il lock globale per questo ticker (solo se il lock è abilitato)
                        if cfg.exclusive_per_ticker and idT in global_open:
                            global_open.discard(idT)

                        holding_days = int((day - pos.entry_time).days) if isinstance(day, datetime.date) else 0
                        # Log trade
                        trades_log.append({
                            "time": day,
                            "side": "SELL" if hit_tp else "SELL_SL",
                            "strategy": strategy.upper(),
                            "tp": tp,
                            "stop_loss": sl,
                            "dip": dip,
                            "sma_window": sma_w,
                            "window": sma_w if sma_w == lr_w else None,
                            "lr_window": lr_w,
                            "idTitolo": idT,
                            "acronimo": pos.acronimo,
                            "price": px,
                            "qty": pos.qty,
                            "commission": commission,
                            "net_profit": net_profit,
                            "reserved_add": reserve_add,
                            "set_aside_pct": set_aside,
                            "buy_amount": buy_amt,
                            "holding_days": holding_days,
                        })

            # ==========================
            # 2) BUY
            # ==========================
            for strategy in ("sma", "lr"):
                for dip in dip_list:
                    cand = _choose_candidates(day_df, strategy, sma_w, lr_w, cfg.confirm_both, dip)

                    for tp in cfg.tp_list:
                        for sl in sl_list:
                            for set_aside in set_aside_list:
                                for buy_amt in buy_list:  # <<< AGGIUNTO
                                    key = (strategy, tp, sl, dip, set_aside, buy_amt)
                                    port = portfolios[key]
                                    book = books[key]

                                    # 🔒 Limite posizioni aperte per combinazione
                                    if len(port) >= cfg.max_positions:
                                        continue

                                    for _, r in cand.iterrows():
                                        if len(port) >= cfg.max_positions:
                                            break

                                        px = float(r["adj_close"]) if "adj_close" in r.index else float(r["close"])
                                        if not np.isfinite(px) or px < cfg.min_price:
                                            continue

                                        idT = int(r["idTitolo"])

                                        # Lock per ticker
                                        if cfg.exclusive_per_ticker:
                                            if idT in bought_today or idT in global_open:
                                                continue
                                        if idT in port:
                                            continue

                                        # --- budget ---
                                        if buy_amt is not None:
                                            budget = min(book.cash, float(buy_amt))
                                        else:
                                            per_trade_cap = cfg.alloc_pct * cfg.start_cash
                                            per_slot_cap = book.cash / max(1, cfg.max_positions - len(port))
                                            budget = min(book.cash, per_trade_cap, per_slot_cap)

                                        budget = max(0.0, budget)
                                        if budget < max(cfg.min_spend, px + cfg.commission):
                                            continue

                                        qty = int((budget - cfg.commission) // px)
                                        if qty <= 0:
                                            continue

                                        MAX_QTY = 1000
                                        if qty > MAX_QTY:
                                            qty = MAX_QTY

                                        cost = qty * px + cfg.commission
                                        if cost > book.cash:
                                            continue

                                        # BUY
                                        book.cash -= cost
                                        port[idT] = Position(
                                            idTitolo=idT,
                                            acronimo=str(r.get("acronimo", f"ID{int(idT)}")),
                                            qty=qty,
                                            entry_price=px,
                                            entry_time=day,
                                            entry_commission=cfg.commission,
                                            tp=tp,
                                            strategy=strategy
                                        )

                                        if cfg.exclusive_per_ticker:
                                            bought_today.add(idT)
                                            global_open.add(idT)

                                        trades_log.append({
                                            "time": day,
                                            "side": "BUY",
                                            "strategy": strategy.upper(),
                                            "tp": tp,
                                            "stop_loss": sl,
                                            "dip": dip,
                                            "sma_window": sma_w,
                                            "lr_window": lr_w,
                                            "window": sma_w if sma_w == lr_w else None,
                                            "idTitolo": idT,
                                            "acronimo": str(r.get("acronimo", f"ID{int(idT)}")),
                                            "price": px,
                                            "qty": float(qty),
                                            "commission": cfg.commission,
                                            "set_aside_pct": set_aside,
                                            "buy_amount": buy_amt,
                                        })

        # ==========================
        # 3) Liquidazione EOD (fallback neutro, nessuna riserva)
        # ==========================
        if last_day is not None:
            for key, port in list(portfolios.items()):
                strategy, tp, sl, dip, set_aside, buy_amt = key
                book = books[key]
                if not port:
                    continue
                for idT, pos in list(port.items()):
                    px = pos.entry_price  # fallback neutro
                    gross = (px - pos.entry_price) * pos.qty
                    commission = cfg.commission
                    net_profit = gross - commission
                    book.cash += pos.qty * px - commission
                    book.liquidation_pnl += net_profit

                    holding_days = int((last_day - pos.entry_time).days) if isinstance(last_day, datetime.date) else 0

                    trades_log.append({
                        "time": last_day,
                        "side": "SELL_EOD",
                        "strategy": strategy.upper(),
                        "tp": tp,
                        "stop_loss": sl,
                        "dip": dip,
                        "sma_window": sma_w,
                        "lr_window": lr_w,
                        "window": sma_w if sma_w == lr_w else None,
                        "idTitolo": idT,
                        "acronimo": pos.acronimo,
                        "price": px,
                        "qty": pos.qty,
                        "commission": commission,
                        "net_profit": net_profit,
                        "set_aside_pct": set_aside,
                        "buy_amount": buy_amt,
                        "holding_days": holding_days,
                    })
                    del port[idT]

        # ==========================
        # 4) Summary per combinazione
        # ==========================
        for key, bk in books.items():
            strategy, tp, sl, dip, set_aside, buy_amt = key
            final_cash = bk.cash
            total_pnl = bk.realized_pnl + bk.liquidation_pnl
            roi_pct = (final_cash - cfg.start_cash) / cfg.start_cash * 100.0

            yld = (final_cash - cfg.start_cash) / cfg.start_cash if cfg.start_cash else np.nan
            total_yld = (final_cash + bk.reserved_total - cfg.start_cash) / cfg.start_cash if cfg.start_cash else np.nan
            rows.append({
                "strategy": strategy.upper(),
                "tp": tp,
                "stop_loss": sl,
                "dip": dip,
                "set_aside_pct": set_aside,
                "sma_window": sma_w,
                "lr_window": lr_w,
                "period": f"{cfg.start}→{cfg.end}",
                "start_cash": cfg.start_cash,
                "final_cash": final_cash,
                "window": sma_w if sma_w == lr_w else None,
                "yield": yld,                            
                "total_yield": total_yld,
                "final_to_start_ratio": final_cash / cfg.start_cash if cfg.start_cash else np.nan,
                "roi_pct": roi_pct,
                "guadagno_totale_finale": (final_cash - cfg.start_cash),
                "reserved_total": bk.reserved_total,
                "realized_pnl": bk.realized_pnl,
                "liquidation_pnl": bk.liquidation_pnl,
                "total_pnl": total_pnl,
                "buy_amount": buy_amt,
            })

    trades = pd.DataFrame(trades_log)
    summary = pd.DataFrame(rows)
    summary = _compute_portfolio_metrics(trades, summary)
    return trades, summary


def _compute_portfolio_metrics(trades: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """
    Calcola metriche di portafoglio per ogni combinazione di parametri.
    Raggruppa in modo robusto usando tutte le chiavi disponibili tra:
      - base: strategy, tp, stop_loss, dip, set_aside_pct (se presente)
      - extra: window, sma_window, lr_window (se presenti)
    Evita collisioni tra gruppi diversi e normalizza i float chiave.
    """
    if trades is None or summary is None or trades.empty or summary.empty:
        return summary

    # Copie di lavoro
    t = trades.copy()
    s = summary.copy()

    # Normalizza i float-chiave per evitare mismatch (es. 0.1 vs 0.1000000003)
    for col in ("tp", "stop_loss", "dip", "set_aside_pct", "buy_amount"):
        if col in t.columns:
            t[col] = t[col].astype(float).round(8)
        if col in s.columns:
            s[col] = s[col].astype(float).round(8)

    # Flag di chiusura
    t["is_close"] = t["side"].isin(["SELL", "SELL_SL", "SELL_EOD"])

    # Chiavi di grouping
   # _compute_portfolio_metrics
    base_keys = [k for k in ["strategy","tp","stop_loss","dip","set_aside_pct","buy_amount"] if k in s.columns]

    extra_keys = [k for k in ("window", "sma_window", "lr_window") if k in s.columns]
    group_keys = base_keys + extra_keys

    # Helper: filtra i trade corrispondenti a una riga di summary (match su TUTTE le chiavi)
    def _filter_trades_for_row(row):
        mask = (
            (t["strategy"] == row["strategy"]) &
            (t["tp"] == row["tp"]) &
            (t["stop_loss"] == row["stop_loss"]) &
            (t["dip"] == row["dip"])
        )
        if "set_aside_pct" in base_keys:
            mask &= (t["set_aside_pct"] == row.get("set_aside_pct"))
        if "buy_amount" in base_keys:
            val = row.get("buy_amount")
            if pd.isna(val):
                mask &= t["buy_amount"].isna()
            else:
                mask &= (t["buy_amount"] == val)
        if "window" in extra_keys:
            mask &= (t["window"] == row.get("window"))
        if "sma_window" in extra_keys:
            mask &= (t["sma_window"] == row.get("sma_window"))
        if "lr_window" in extra_keys:
            mask &= (t["lr_window"] == row.get("lr_window"))
        return t[mask].sort_values(["time", "idTitolo"], na_position="last")


    metrics_rows = []
    # Gruppo robusto senza perdere combinazioni
    for keys, group_df in s.groupby(group_keys, dropna=False):
        # keys può essere un tuple o un singolo valore; normalizziamo in dict
        if isinstance(keys, tuple):
            keymap = dict(zip(group_keys, keys))
        else:
            keymap = {group_keys[0]: keys}

        # prendi una riga "template" per estrarre i valori delle chiavi extra
        row0 = group_df.iloc[0]

        gf = _filter_trades_for_row(row0)
        closes = gf[gf["is_close"] & gf["net_profit"].notna()]
        wins = closes[closes["net_profit"] > 0]
        losses = closes[closes["net_profit"] < 0]

        gross_profit = wins["net_profit"].sum() if not wins.empty else 0.0
        gross_loss = -losses["net_profit"].sum() if not losses.empty else 0.0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.inf
        win_rate = (len(wins) / len(closes) * 100.0) if len(closes) > 0 else np.nan
        avg_trade_pnl = closes["net_profit"].mean() if not closes.empty else np.nan
        median_trade_pnl = closes["net_profit"].median() if not closes.empty else np.nan

        tp_hits = int((gf["side"] == "SELL").sum())
        sl_hits = int((gf["side"] == "SELL_SL").sum())
        eod_liquidations = int((gf["side"] == "SELL_EOD").sum())

        avg_holding_days = closes["holding_days"].mean() if ("holding_days" in closes.columns and not closes.empty) else np.nan

        # NEW: numero di BUY eseguiti
        buys_executed = int((gf["side"] == "BUY").sum())

        # NEW: commissioni (su tutti i trade del gruppo)
        commission_total = gf["commission"].sum() if "commission" in gf.columns else np.nan
        commission_avg = gf["commission"].mean() if "commission" in gf.columns else np.nan

        row_out = {
            "strategy": row0["strategy"],
            "tp": row0["tp"],
            "stop_loss": row0["stop_loss"],
            "dip": row0["dip"],
            "trades_total": int(len(gf)),
            "closed_trades": int(len(closes)),
            "win_rate_pct": win_rate,
            "avg_trade_pnl": avg_trade_pnl,
            "median_trade_pnl": median_trade_pnl,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "profit_factor": profit_factor,
            "tp_hits": tp_hits,
            "sl_hits": sl_hits,
            "eod_liquidations": eod_liquidations,
            "avg_holding_days": avg_holding_days,
            "buys_executed": buys_executed,
            "commission_total": commission_total,
            "commission_avg": commission_avg
        }

        # reinserisci le chiavi base/extra per garantire il merge 1:1
        if "set_aside_pct" in base_keys:
            row_out["set_aside_pct"] = row0["set_aside_pct"]
        if "buy_amount" in base_keys:
            row_out["buy_amount"] = row0["buy_amount"]

        for k in extra_keys:
            row_out[k] = row0[k]

        metrics_rows.append(row_out)
        

    metrics = pd.DataFrame(metrics_rows)

    # Merge 1:1 con le stesse chiavi usate per il grouping
    out = s.merge(metrics, on=group_keys, how="left")
    if {"final_cash","start_cash","reserved_total","commission_total"}.issubset(out.columns):
            out["yield_with_commissions"] = out["yield"] if "yield" in out.columns else np.nan
            out["total_yield_with_commissions"] = out["total_yield"] if "total_yield" in out.columns else np.nan

            out["yield_no_commissions"] = (
                (out["final_cash"] + out["commission_total"] - out["start_cash"]) / out["start_cash"]
            )
            out["total_yield_no_commissions"] = (
                (out["final_cash"] + out["commission_total"] + out["reserved_total"] - out["start_cash"]) / out["start_cash"]
            )
    ordered = [
        "strategy", "tp", "stop_loss", "dip", "set_aside_pct",
        "window", "sma_window", "lr_window", "buy_amount",
        "period",
        "start_cash", "final_cash", "final_to_start_ratio", "roi_pct",
        "guadagno_totale_finale", "reserved_total",
        "realized_pnl", "liquidation_pnl", "total_pnl",
        "yield","total_yield","yield_with_commissions","total_yield_with_commissions",
        "yield_no_commissions","total_yield_no_commissions",
        "trades_total","closed_trades","buys_executed",
        "commission_total","commission_avg",
        "win_rate_pct","avg_trade_pnl","median_trade_pnl",
        "gross_profit","gross_loss","profit_factor",
        "tp_hits","sl_hits","eod_liquidations","avg_holding_days",
    ]
    final_cols = [c for c in ordered if c in out.columns] + [c for c in out.columns if c not in ordered]
    return out[final_cols]

# -----------------------------
# Rolling 1 anno
# -----------------------------
def run_rolling_years(cfg: Config, max_windows: Optional[int] = None,
                      write_detail: bool = True, write_avg: bool = True,
                      roll_every: str = "month", rolling_workers: int = 0):
    """
    Esegue simulate(cfg) su finestre rolling [start_i, start_i + 1 anno).
    Novità:
      - roll_every: "day" (come prima), "week", "month" per scegliere la frequenza degli start.
      - rolling_workers: processi per parallelizzare le finestre (0=seriale). Per evitare over-subscription,
        dentro ogni finestra viene forzata l'esecuzione seriale delle coppie (cfg.no_parallel=True).
      - write_detail/write_avg: controllo esplicito dei CSV di uscita.
    Restituisce (avg_df, detail_df).
    """
    # 1) Elenco giorni disponibili dal DB
    conn = sqlite3.connect(cfg.db_path)
    days_df = pd.read_sql(
        """
        SELECT DISTINCT date(dataD) AS d
        FROM dato
        WHERE date(dataD) >= date(?)
          AND date(dataD) <  date(?)
        ORDER BY d
        """,
        conn, params=(cfg.start, cfg.end)
    )
    conn.close()

    if days_df.empty:
        raise RuntimeError("Nessuna data disponibile nel DB nel range indicato.")

    days = pd.to_datetime(days_df["d"])

    # 1b) Seleziona gli start in base a roll_every
    roll_every = (roll_every or "day").lower()
    if roll_every == "month":
        starts = days.groupby(days.dt.to_period("M")).head(1).dt.date.tolist()
    elif roll_every == "week":
        # Settimana ancorata al lunedì
        starts = days.groupby(days.dt.to_period("W-MON")).head(1).dt.date.tolist()
    else:  # "day"
        starts = days.dt.date.tolist()

    if cfg.debug:
        print(f"[DEBUG] Date disponibili: {len(days_df)} (prime 3: {days_df['d'].head(3).tolist()})")
        print(f"[DEBUG] Rolling ogni: {roll_every}  -> finestre candidate: {len(starts)}")

    # 2) Costruisci la lista di config per ciascuna finestra [start_i, start_i+365)
    cfg_list: List[Config] = []
    for d in starts:
        start_i = pd.to_datetime(d).date()
        end_i = (start_i + datetime.timedelta(days=365)).isoformat()
        if end_i > cfg.end:
            break
        cfg_i = dataclasses.replace(cfg, start=str(start_i), end=str(end_i))
        # usa cache GLOBAL dei segnali e filtra in ogni finestra
        setattr(cfg_i, "signals_cache_scope", "global")
        setattr(cfg_i, "global_start", cfg.start)
        setattr(cfg_i, "global_end",   cfg.end)

        # Evita parallelismo annidato dentro simulate()
        setattr(cfg_i, "no_parallel", True)
        # Evita che eventuali limiti interni taglino le coppie
        try:
            setattr(cfg_i, "rolling_max_windows", None)
        except Exception:
            pass
        cfg_list.append(cfg_i)

    if max_windows:
        cfg_list = cfg_list[: int(max_windows)]

    if not cfg_list:
        raise RuntimeError("Nessuna finestra rolling prodotta.")

    # 3) Esegui le finestre in parallelo (opzionale)
    results: List[Tuple["pd.DataFrame","pd.DataFrame"]] = []
    if rolling_workers and rolling_workers > 0 and len(cfg_list) > 1:
        ctx = get_context("spawn")
        nproc = int(rolling_workers)
        if cfg.debug:
            print(f"[DEBUG] Avvio Pool rolling con {nproc} processi per {len(cfg_list)} finestre...")
        try:
            with ctx.Pool(processes=nproc) as pool:
                results = pool.map(simulate, cfg_list)
        except Exception as e:
            if cfg.debug:
                print("[DEBUG] Pool rolling fallito, eseguo in seriale. Motivo:", e)
            results = [simulate(c) for c in cfg_list]
    else:
        results = [simulate(c) for c in cfg_list]

    # 4) Costruisci dettaglio e calcola medie/var/std
    all_summaries: List["pd.DataFrame"] = []
    all_trades: List["pd.DataFrame"] = []

    for (cfg_i, (trades_i, summary_i)) in zip(cfg_list, results):
        if summary_i is None or len(summary_i) == 0:
            continue
        summary_i = summary_i.copy()
        summary_i["roll_start"] = cfg_i.start
        summary_i["roll_end"]   = cfg_i.end
        all_summaries.append(summary_i)
        if trades_i is not None and len(trades_i) > 0:
            all_trades.append(trades_i)

    if not all_summaries:
        raise RuntimeError("Nessuna finestra rolling prodotta (nessun summary).")

    detail_df = pd.concat(all_summaries, ignore_index=True)

    # run_rolling_years
    group_keys = ["strategy","tp","stop_loss","dip","sma_window","lr_window"]
    if "set_aside_pct" in detail_df.columns: 
        group_keys = ["strategy","tp","stop_loss","dip","set_aside_pct","sma_window","lr_window"]
    if "buy_amount" in detail_df.columns:
        group_keys = ["strategy","tp","stop_loss","dip","set_aside_pct","buy_amount","sma_window","lr_window"]

    missing_keys = [k for k in group_keys if k not in detail_df.columns]
    if missing_keys:
        raise RuntimeError(f"Mancano colonne chiave nel detail_df: {missing_keys}")

    candidate_metrics = [
    "final_to_start_ratio", "roi_pct", "yield", "total_yield", 
    "guadagno_totale_finale", "reserved_total", "realized_pnl", "liquidation_pnl", "total_pnl",
    "trades_total", "closed_trades", "win_rate_pct", "avg_trade_pnl", "median_trade_pnl",
    "gross_profit", "gross_loss", "profit_factor",
    "tp_hits", "sl_hits", "eod_liquidations", "avg_holding_days"
    ]
    metrics_to_avg = [c for c in candidate_metrics if c in detail_df.columns]

    avg_df = (detail_df
              .groupby(group_keys, dropna=False)[metrics_to_avg]
              .mean().reset_index()
              .sort_values(group_keys).reset_index(drop=True))

    # 4b) Varianza e std su alcune metriche chiave
    extra_cols = [c for c in ["final_to_start_ratio", "roi_pct", "guadagno_totale_finale", "yield", "total_yield"]
                  if c in detail_df.columns]
    if extra_cols:
        named_aggs = {}
        for c in extra_cols:
            named_aggs[f"{c}_var"] = (c, "var")
            named_aggs[f"{c}_std"] = (c, "std")
        extra_stats = (detail_df
                       .groupby(group_keys, dropna=False)
                       .agg(**named_aggs)
                       .reset_index())
        missing_after = [k for k in group_keys if k not in extra_stats.columns]
        if missing_after:
            raise RuntimeError(f"Extra stats senza chiavi attese: {missing_after}")
        avg_df = avg_df.merge(extra_stats, on=group_keys, how="left")
    # === PARETO (dopo var/std) ===
    _emit_pareto_files(avg_df)

    # 5) Salvataggi CSV opzionali
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    detail_path = f"rolling_windows_detail_{ts}.csv"
    avg_path    = f"rolling_windows_avg_{ts}.csv"
    if write_detail:
        detail_df.to_csv(detail_path, index=False)
    if write_avg:
        avg_df.to_csv(avg_path, index=False)

    print(f"[OK] Rolling windows: {len(detail_df)} righe (detail), {len(avg_df)} righe (avg)")
    if write_detail:
        print(f"[OK] Salvato: {detail_path}")
    if write_avg:
        print(f"[OK] Salvato: {avg_path}")

    return avg_df, detail_df

# -----------------------------
# Export singola run
# -----------------------------
def _export_results(trades: pd.DataFrame, summary: pd.DataFrame, cfg: Config):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = f"results_summary_{ts}.csv"
    trades_path = f"results_trades_{ts}.csv"

    summary.to_csv(summary_path, index=False)
    trades.to_csv(trades_path, index=False)

    print(f"[OK] Salvato: {summary_path}")
    print(f"[OK] Salvato: {trades_path}")

    return {"summary_csv": summary_path, "trades_csv": trades_path}, summary

# ==== PARETO: -total_yield (X) vs total_yield_stddev (Y) ====
def _compute_pareto_front(df, x_col: str, y_col: str, tol: float = 1e-12):
    # Ordina per X crescente, poi Y crescente
    d = df.sort_values([x_col, y_col], kind="mergesort").reset_index(drop=True).copy()
    pareto_mask = np.zeros(len(d), dtype=bool)
    best_y = float("inf")
    for i, row in d.iterrows():
        y = row[y_col]
        if y <= best_y + tol:
            pareto_mask[i] = True
            best_y = min(best_y, y)
    return d, pareto_mask

def _emit_pareto_files(avg_df: "pd.DataFrame"):
    """
    Genera i file della curva di Pareto usando:
      X = -total_yield
      Y = std(total_yield)  [colonna 'total_yield_stddev' o 'total_yield_std']
    Crea: pareto_points_*.csv, pareto_front_*.csv, pareto_*.png
    Se le colonne non ci sono, esce senza fare nulla.
    """
    import numpy as np
    import pandas as pd
    import datetime
    import matplotlib.pyplot as plt

    if avg_df is None or avg_df.empty:
        return None
    if "total_yield" not in avg_df.columns:
        return None

    # Nome robusto per la deviazione standard
    std_col = ("total_yield_stddev" if "total_yield_stddev" in avg_df.columns
               else ("total_yield_std" if "total_yield_std" in avg_df.columns else None))
    if std_col is None:
        return None  # non abbiamo la std, niente Pareto

    pts = avg_df.copy()

    # ID esperimento deterministico sulle chiavi presenti
    key_cols = [c for c in ["strategy","tp","stop_loss","dip","set_aside_pct","sma_window","lr_window"]
                if c in pts.columns]
    if key_cols:
        pts = pts.sort_values(key_cols).reset_index(drop=True)
    else:
        pts = pts.reset_index(drop=True)
    pts["experiment_id"] = np.arange(1, len(pts) + 1)

    # Coordinate
    pts["X"] = -pts["total_yield"]
    pts["Y"] = pts[std_col]

    # Fronte Pareto (usa la funzione già presente nel file)
    ordered, mask = _compute_pareto_front(pts, "X", "Y")
    ordered["pareto_optimal"] = mask

    # Salvataggi
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    pareto_points_csv = f"pareto_points_{ts}.csv"
    pareto_front_csv  = f"pareto_front_{ts}.csv"

    ordered.to_csv(pareto_points_csv, index=False)
    ordered[ordered["pareto_optimal"]].to_csv(pareto_front_csv, index=False)

    # Grafico PNG
    plt.figure()
    plt.scatter(ordered["X"], ordered["Y"], alpha=0.6, label="Esperimenti")
    pf = ordered[ordered["pareto_optimal"]]
    if not pf.empty:
        plt.scatter(pf["X"], pf["Y"], marker="x", s=80, label="Pareto", zorder=3)
        pf_sorted = pf.sort_values("X")
        plt.plot(pf_sorted["X"], pf_sorted["Y"])
    plt.xlabel("-total_yield")
    plt.ylabel(std_col)
    plt.title("Pareto: -total_yield vs stddev(total_yield)")
    plt.legend()
    pareto_png = f"pareto_{ts}.png"
    plt.savefig(pareto_png, bbox_inches="tight", dpi=140)
    plt.close()

    print(f"[OK] Pareto: punti={pareto_points_csv} | fronte={pareto_front_csv} | figura={pareto_png}")
    return {"points_csv": pareto_points_csv, "front_csv": pareto_front_csv, "png": pareto_png}



# -----------------------------
# Main CLI
# -----------------------------# === BEGIN PATCH B: parallel simulate() wrapper ===
# === BEGIN PATCH B: parallel simulate() wrapper ===
from typing import Tuple, List, Dict, Any

def _simulate_one_pair(cfg, sma_w: int, lr_w: int) -> Tuple["pd.DataFrame", "pd.DataFrame"]:
    try:
        cfg_local = dataclasses.replace(cfg)
    except Exception:
        import copy
        cfg_local = copy.copy(cfg)

    try:
        cfg_local.sma_windows_list = [sma_w]
    except Exception:
        pass
    try:
        cfg_local.lr_windows_list = [lr_w]
    except Exception:
        pass
    try:
        cfg_local.same_window = False
    except Exception:
        pass
    try:
        cfg_local.no_parallel = True
    except Exception:
        pass
    try:
        cfg_local.rolling_max_windows = None
    except Exception:
        pass

    trades_df, summary_df = _simulate_serial_orig(cfg_local)
    return trades_df, summary_df

def simulate(cfg):
    # Build window pairs honoring 'same-window' behavior if detectable
    window_pairs = []
    sma_list = list(getattr(cfg, "sma_windows_list", []))
    lr_list  = list(getattr(cfg, "lr_windows_list", []))

    same_flag = getattr(cfg, "same_window", None)
    if same_flag is None:
        same = (len(sma_list) > 0 and sma_list == lr_list)
    else:
        same = bool(same_flag)

    if same:
        for w in sma_list:
            window_pairs.append((w, w))
    else:
        for sma_w in sma_list:
            for lr_w in lr_list:
                window_pairs.append((sma_w, lr_w))

    maxw = getattr(cfg, "rolling_max_windows", None)
    if maxw:
        try:
            window_pairs = window_pairs[: int(maxw)]
        except Exception:
            pass

    tasks = window_pairs[:]

    results: List[Tuple["pd.DataFrame","pd.DataFrame"]] = []
    if len(tasks) <= 1 or bool(getattr(cfg, "no_parallel", False)):
        for sma_w, lr_w in tasks:
            results.append(_simulate_one_pair(cfg, sma_w, lr_w))
    else:
        ctx = get_context("spawn")
        nproc = min(len(tasks), max(1, (os.cpu_count() or 2) - 1))
        if bool(getattr(cfg, "debug", False)):
            print(f"[DEBUG] Avvio Pool con {nproc} processi per {len(tasks)} coppie...")
        try:
            with ctx.Pool(processes=nproc) as pool:
                results = pool.starmap(_simulate_one_pair, [(cfg, sma_w, lr_w) for sma_w, lr_w in tasks])
        except Exception as e:
            if bool(getattr(cfg, "debug", False)):
                print("[DEBUG] Parallel fallback to serial due to:", e)
            results = []
            for sma_w, lr_w in tasks:
                results.append(_simulate_one_pair(cfg, sma_w, lr_w))

    import pandas as pd
    trades_list = []
    summary_list = []
    for tr, sm in results:
        if tr is not None and len(tr) > 0:
            trades_list.append(tr)
        if sm is not None and len(sm) > 0:
            summary_list.append(sm)

    trades_df = pd.concat(trades_list, ignore_index=True) if trades_list else None
    summary_df = pd.concat(summary_list, ignore_index=True) if summary_list else None

    return trades_df, summary_df
# === END PATCH B ===


def main():
    ap = argparse.ArgumentParser(description="Trading Agent Backtester")

    # core IO
    ap.add_argument("--db", required=True, help="Path al DB SQLite")
    ap.add_argument("--start", required=True, help="Data inizio (YYYY-MM-DD)")
    ap.add_argument("--end", required=True, help="Data fine (YYYY-MM-DD)")

    # capitale & costi
    ap.add_argument("--start-cash", type=float, default=10_000.0)
    ap.add_argument("--commission", type=float, default=1.0)
    ap.add_argument("--min-spend", type=float, default=1_000.0)
    ap.add_argument("--min-price", type=float, default=1.0)

    # segnali
    ap.add_argument("--confirm-both", action="store_true", help="Richiede entrambi i segnali (SMA & LR)")
    ap.add_argument("--tickers", default="", help="Lista ticker (acronimi) separati da virgola")

    # griglie parametri
    ap.add_argument("--tp-list", default="0.01,0.02,0.03,0.04,0.05", help="Esempio: 0.02,0.04")
    ap.add_argument("--stop-loss", type=float, default=0.03)
    ap.add_argument("--stop-loss-list", default="", help="Esempio: 0,0.10,0.20")
    ap.add_argument("--buy-on-dip", default="", help="Esempio: 0.05,0.10,0.15 (vuoto = usa segnali)")

    # sliding windows
    ap.add_argument("--sma-windows", default="50,100,200", help="Esempio: 50,100,200")
    ap.add_argument("--lr-windows", default="50,100,200", help="Esempio: 50,100,200")
    ap.add_argument("--same-window", action="store_true", default=True, help="Usa la stessa finestra per SMA e LR.")
    ap.add_argument("--windows", default="", help="Lista unica di finestre quando --same-window è attivo, es. 50,100,200.")

    # rolling
    ap.add_argument("--rolling", action="store_true",
                    help="Esegue finestre rolling (~1 anno) e produce le medie.")
    ap.add_argument("--no-rolling", action="store_true", help="Forza il backtest singolo (disattiva rolling).")
    ap.add_argument("--rolling-max-windows", type=int, default=0, help="Limita il numero di finestre (test veloce).")
    ap.add_argument("--rolling-every", choices=["day","week","month"], default="month",
                    help="Passo tra gli start delle finestre rolling.")
    ap.add_argument("--rolling-workers", type=int, default=0,
                    help="Processi per parallelizzare le finestre rolling (0=seriale).")
    ap.add_argument("--rolling-write-detail", action="store_true",
                    help="Scrivi CSV di dettaglio del rolling.")
    ap.add_argument("--rolling-write-avg", action="store_true",
                    help="Scrivi CSV delle medie del rolling.")

    # debug / realismo esecuzione
    ap.add_argument("--debug", action="store_true", help="Stampe diagnostiche")
    ap.add_argument("--min-holding-days", type=int, default=0, help="Giorni minimi di holding prima di poter chiudere (lo SL resta valido).")
    ap.add_argument("--slippage-bps", type=float, default=0.0, help="Slippage in basis points (10 = 0.10%).")
    ap.add_argument("--set-aside-list", default="0.5", help="Esempio: 0.1,0.5,0.9 (quota di net profit accantonata ai TP)")


        # --- nel parser ---
    ap.add_argument("--buy-amount-list", default="", 
        help="Importo fisso da investire per ogni BUY (es. 10000,5000,1000).")
    ap.add_argument("--exclusive-per-ticker", action="store_true", default=False,
        help="Se attivo, vieta lo stesso ticker su combinazioni diverse nello stesso giorno.")





    args = ap.parse_args()
    if args.no_rolling:
        args.rolling = False

    # parsing liste
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()] or None
    tp_list = [float(x) for x in args.tp_list.split(",") if x.strip()]
    sl_list = [float(x) for x in args.stop_loss_list.split(",") if x.strip()] if args.stop_loss_list else None
    dip_list = [float(x) for x in args.buy_on_dip.split(",") if x.strip()] if args.buy_on_dip else None

    sma_list = [int(x) for x in args.sma_windows.split(",") if x.strip()] if args.sma_windows else []
    lr_list  = [int(x) for x in args.lr_windows.split(",") if x.strip()] if args.lr_windows else []
    win_list = [int(x) for x in args.windows.split(",") if x.strip()] if args.windows else []
    set_aside_list = [float(x) for x in args.set_aside_list.split(",") if x.strip()]
    # --- parsing ---
    buy_amount_list = [float(x) for x in args.buy_amount_list.split(",") if x.strip()] if args.buy_amount_list else None


    if args.same_window:
        windows_list = win_list or sma_list or lr_list or [100]
        sma_windows_list = windows_list
        lr_windows_list  = windows_list
    else:
        sma_windows_list = sma_list or [100]
        lr_windows_list  = lr_list or [100]

    cfg = Config(
        db_path=args.db,
        start=args.start,
        end=args.end,
        start_cash=args.start_cash,
        commission=args.commission,
        min_spend=args.min_spend,
        min_price=args.min_price,
        sma_window=sma_windows_list[0],
        lr_window=lr_windows_list[0],
        confirm_both=args.confirm_both,
        auto_sync=False,
        tickers=tickers,
        tp_list=tp_list,
        stop_loss=args.stop_loss,
        stop_loss_list=sl_list,
        buy_on_dip=dip_list,
        sma_windows_list=sma_windows_list,
        lr_windows_list=lr_windows_list,
        set_aside_pct_list=set_aside_list,
        alloc_pct=0.2,
        max_positions=100,
      
        buy_amount_list=buy_amount_list,
        exclusive_per_ticker=args.exclusive_per_ticker,
        min_holding_days=args.min_holding_days,
        slippage_bps=args.slippage_bps,
        debug=args.debug,
    )

    if args.rolling:
        avg_df, detail_df = run_rolling_years(
            cfg,
            max_windows=(args.rolling_max_windows or None),
            write_detail=args.rolling_write_detail,
            write_avg=args.rolling_write_avg,
            roll_every=args.rolling_every,
            rolling_workers=int(args.rolling_workers or 0),
        )
        # stampa riassunto
        with pd.option_context('display.float_format', '{:,.4f}'.format):
            print("\n=== MEDIE SU FINESTRE ROLLING (per strategy,tp,stop_loss,dip,sma,lr) ===")
            print(avg_df.to_string(index=False))
    else:
        trades, summary = simulate(cfg)
        _export_results(trades, summary, cfg)


if __name__ == "__main__":
    main()




