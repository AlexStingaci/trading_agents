"""
Trading Agent modulare (refactor, leggibile e commentato)
=========================================================

Panoramica
----------
- **Valutatore generico (Backtester)** separato dalle **Strategie** (plug‑in via interfaccia `Strategy`).
- Il Backtester gestisce cassa, posizioni, esecuzioni e logging delle operazioni; le strategie emettono solo **ordini**.
- Strategia di esempio: **MAUndervalueTakeProfit** (compra se `close < media100`, vende a take‑profit).
- Feature: calcolo e persistenza di media/deviazione a 100 giorni; salvataggio di operazioni e riepilogo run.
- CLI per parametri: finestra, budget/commissioni, size per BUY, soglie TP.

⚠️ Note metodologiche (importanti):
- Esecuzione **al close della stessa barra**: è ottimistica (potenziale look‑ahead). Per test più realistici usare T+1 (next open). 
- La colonna `pnl_abs` sui SELL sottrae **entrambe** le commissioni (BUY+SELL) per semplicità: in caso di **chiusure parziali**, ciò può sovra/sotto‑allocare i costi di BUY.
- Assicurarsi che `dato.close` siano **prezzi** (non log‑rendimenti o valori normalizzati) e che ci sia **una sola barra per (titolo, giorno)**.
"""

from __future__ import annotations

# ============
# Dipendenze
# ============
import argparse
import math
import sqlite3
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Tuple

import pandas as pd

# ============
# Costanti
# ============
DB_PATH: str = "./trading.db"  # <-- Modifica questo percorso se preferisci
WINDOW: int = 100
DEFAULT_TAKE_PROFITS: List[float] = [0.01, 0.02, 0.03, 0.04, 0.05]
INITIAL_BUDGET: float = 10_000.0
DEFAULT_BUY_AMOUNT: float = 1_000.0  # capitale destinato all'acquisto (commissione esclusa)
COMMISSION: float = 1.0             # costo fisso per BUY/SELL

# ============
# Caricamento dati & feature
# ============

def load_prices(conn: sqlite3.Connection) -> pd.DataFrame:
    """Carica prezzi da SQLite unendo `dato` + `titolo`.

    Restituisce un DataFrame **ordinato** per (idTitolo, dataD) con colonne:
    - idTitolo: int
    - titolo: str (acronimo)
    - dataD: pandas.Timestamp
    - close: float (prezzo!)
    """
    query = (
        """
        SELECT d.idTitolo, t.acronimo AS titolo, d.dataD, d.close
        FROM dato d
        JOIN titolo t ON t.id = d.idTitolo
        WHERE d.close IS NOT NULL AND d.dataD IS NOT NULL
        ORDER BY d.idTitolo, d.dataD
        """
    )
    df = pd.read_sql_query(query, conn)
    df["dataD"] = pd.to_datetime(df["dataD"])  # gestisce anche stringhe YYYY-MM-DD
    df = df.sort_values(["idTitolo", "dataD"]).reset_index(drop=True)
    return df


def add_rolling_stats(df: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """Aggiunge media/std rolling (finestra `window`, min_periods=window) per ciascun titolo."""
    g = df.groupby("idTitolo")["close"]
    df["mean100"] = g.transform(lambda s: s.rolling(window, min_periods=window).mean())
    df["std100"] = g.transform(lambda s: s.rolling(window, min_periods=window).std())
    return df


def persist_rolling_stats(conn: sqlite3.Connection, df: pd.DataFrame) -> None:
    """Persistenza tabella `rolling_stats_100` (idTitolo, dataD, mean100, std100)."""
    stats = df[["idTitolo", "dataD", "mean100", "std100"]].dropna().copy()
    stats["dataD"] = stats["dataD"].dt.strftime("%Y-%m-%d")
    stats.to_sql("rolling_stats_100", conn, if_exists="replace", index=False)

# ============
# Dominio: ordini, posizioni, interfaccia strategia
# ============

@dataclass
class Position:
    """Posizione long su un titolo."""
    shares: int
    buy_price: float
    buy_date: pd.Timestamp


@dataclass
class Order:
    """Ordine di mercato generico.

    - `side`: 'BUY' | 'SELL'
    - `idTitolo`: identificativo del titolo
    - dimensione: specificare **uno** tra `amount` (in €) o `shares` (pezzi)
    - `note`: appunti utili per audit trail
    """
    side: str  # 'BUY' | 'SELL'
    idTitolo: int
    amount: Optional[float] = None
    shares: Optional[int] = None
    note: str = ""


class Strategy(Protocol):
    """Interfaccia che ogni strategia deve implementare."""

    @property
    def name(self) -> str:  # nome leggibile per logging/report
        ...

    def on_bar(self, row: pd.Series, portfolio: Dict[int, Position], cash: float) -> List[Order]:
        """Dato il bar corrente e lo stato, restituisce gli ordini da eseguire **a mercato** su questo bar.
        Deve essere **side‑effect free** (niente mutazioni di `portfolio` o `cash`).
        """
        ...

# ============
# Strategia di esempio: mean-under-value + take-profit
# ============

class MAUndervalueTakeProfit(Strategy):
    """Compra se `close < mean100` e chiude a take‑profit percentuale sul prezzo di carico."""

    def __init__(self, buy_amount: float, take_profit: float):
        self._buy_amount = float(buy_amount)
        self._tp = float(take_profit)
        self._name = f"MAUndervalueTP_{int(self._tp * 100)}pct"

    @property
    def name(self) -> str:
        return self._name

    def on_bar(self, row: pd.Series, portfolio: Dict[int, Position], cash: float) -> List[Order]:
        orders: List[Order] = []
        tid = int(row["idTitolo"])
        close = float(row["close"]) if pd.notna(row["close"]) else None
        mean100 = row.get("mean100", None)

        # se la rolling non è disponibile, nessun segnale
        if close is None or pd.isna(mean100):
            return orders

        has_pos = tid in portfolio

        # SELL: take‑profit raggiunto
        if has_pos:
            pos = portfolio[tid]
            target = pos.buy_price * (1.0 + self._tp)
            if close >= target:
                orders.append(Order(side="SELL", idTitolo=tid, note="TP hit"))
                return orders  # priorità a chiudere

        # BUY: prezzo inferiore alla media
        if (not has_pos) and (close < float(mean100)):
            orders.append(Order(side="BUY", idTitolo=tid, amount=self._buy_amount, note="close<mean100"))

        return orders

# ============
# Backtester generico
# ============

class Backtester:
    """Esegue un run di backtest su tutti i bar, applicando una strategia plug‑in.

    Gestisce:
    - cassa (cash), posizioni e commissioni,
    - esecuzione a mercato **al close** del bar,
    - registrazione trade su lista di dict (poi DataFrame),
    - liquidazione forzata a fine serie.
    """

    def __init__(self, commission: float, initial_budget: float):
        self.commission = float(commission)
        self.initial_budget = float(initial_budget)

    def run(self, df: pd.DataFrame, strategy: Strategy) -> Tuple[pd.DataFrame, pd.DataFrame, float, float]:
        """Ritorna: (trades_df, equity_df, final_budget, return_ratio)."""
        data_iter = df.sort_values(["dataD", "idTitolo"]).reset_index(drop=True)

        cash: float = self.initial_budget
        portfolio: Dict[int, Position] = {}
        last_close: Dict[int, float] = {}

        trades: List[Dict] = []
        equity_track: List[Dict] = []  # solo cassa; per mark‑to‑market serve calcolo extra

        for _, row in data_iter.iterrows():
            tid = int(row["idTitolo"])
            date = row["dataD"]
            close = float(row["close"])  # presente per definizione
            last_close[tid] = close

            # Tracciamo la cassa nel tempo (equity mark‑to‑market opzionale)
            equity_track.append({"dataD": date, "cash": cash})

            # Chiedi ordini alla strategia
            orders = strategy.on_bar(row, portfolio, cash)
            if not orders:
                continue

            # Esecuzione in sequenza (mercato al close)
            for od in orders:
                if od.side == "BUY":
                    # dimensionamento da `shares` espliciti o da `amount` in €
                    shares = 0
                    if od.shares is not None:
                        shares = int(max(0, od.shares))
                    else:
                        if od.amount is None:
                            continue
                        shares = int(math.floor(float(od.amount) / close))

                    if shares < 1:
                        continue  # prezzo troppo alto per la size richiesta

                    # Verifica cassa (pezzi*prezzo + commissione)
                    cost = shares * close + self.commission
                    if cost > cash:
                        # ridimensiona alla cassa disponibile
                        shares = int(math.floor((cash - self.commission) / close))
                        if shares < 1:
                            continue
                        cost = shares * close + self.commission

                    # BUY
                    cash -= cost
                    portfolio[tid] = Position(shares=shares, buy_price=close, buy_date=date)

                    trades.append({
                        "strategy": strategy.name,
                        "idTitolo": tid,
                        "data_buy": date.strftime("%Y-%m-%d"),
                        "price_buy": round(close, 6),
                        "shares": shares,
                        "commission_buy": self.commission,
                        "data_sell": None,
                        "price_sell": None,
                        "commission_sell": None,
                        "pnl_abs": None,
                        "pnl_pct": None,
                        "note": od.note,
                    })

                elif od.side == "SELL":
                    if tid not in portfolio:
                        continue  # nessuna posizione da chiudere

                    pos = portfolio[tid]
                    shares_to_sell = pos.shares if od.shares is None else int(min(pos.shares, max(0, od.shares)))
                    if shares_to_sell < 1:
                        continue

                    proceeds = shares_to_sell * close
                    cash += proceeds
                    cash -= self.commission  # commissione SELL

                    # Aggiorna posizione residua
                    remaining = pos.shares - shares_to_sell

                    # P&L informativo (⚠️ vede entrambe le commissioni per semplicità)
                    pnl_abs = proceeds - (shares_to_sell * pos.buy_price) - self.commission - self.commission
                    pnl_pct = (close - pos.buy_price) / pos.buy_price if pos.buy_price else float("nan")

                    trades.append({
                        "strategy": strategy.name,
                        "idTitolo": tid,
                        "data_buy": pos.buy_date.strftime("%Y-%m-%d"),
                        "price_buy": round(pos.buy_price, 6),
                        "shares": shares_to_sell,
                        "commission_buy": self.commission,  # vedi nota in testa file
                        "data_sell": date.strftime("%Y-%m-%d"),
                        "price_sell": round(close, 6),
                        "commission_sell": self.commission,
                        "pnl_abs": round(pnl_abs, 6),
                        "pnl_pct": round(pnl_pct, 6),
                        "note": od.note or "sell",
                    })

                    if remaining > 0:
                        portfolio[tid] = Position(shares=remaining, buy_price=pos.buy_price, buy_date=pos.buy_date)
                    else:
                        del portfolio[tid]

        # Liquidazione forzata a fine serie
        last_date = data_iter["dataD"].max() if not data_iter.empty else None
        if last_date is not None:
            for tid, pos in list(portfolio.items()):
                close = last_close.get(tid, pos.buy_price)
                proceeds = pos.shares * close
                cash += proceeds
                cash -= self.commission

                pnl_abs = proceeds - (pos.shares * pos.buy_price) - self.commission - self.commission
                pnl_pct = (close - pos.buy_price) / pos.buy_price if pos.buy_price else float("nan")

                trades.append({
                    "strategy": strategy.name,
                    "idTitolo": tid,
                    "data_buy": pos.buy_date.strftime("%Y-%m-%d"),
                    "price_buy": round(pos.buy_price, 6),
                    "shares": pos.shares,
                    "commission_buy": self.commission,
                    "data_sell": last_date.strftime("%Y-%m-%d"),
                    "price_sell": round(close, 6),
                    "commission_sell": self.commission,
                    "pnl_abs": round(pnl_abs, 6),
                    "pnl_pct": round(pnl_pct, 6),
                    "note": "liquidazione finale",
                })
                del portfolio[tid]

        final_budget = cash
        return_ratio = final_budget / self.initial_budget if self.initial_budget else float("nan")

        trades_df = pd.DataFrame(trades)
        equity_df = pd.DataFrame(equity_track)
        return trades_df, equity_df, final_budget, return_ratio

# ============
# Persistenza risultati
# ============

def persist_trades_and_results(
    conn: sqlite3.Connection,
    trades_per_strat: List[pd.DataFrame],
    results_rows: List[Dict],
) -> None:
    """Scrive su SQLite le tabelle `trades` e `backtest_results`."""
    all_trades = pd.concat(trades_per_strat, ignore_index=True) if trades_per_strat else pd.DataFrame()
    if not all_trades.empty:
        all_trades.to_sql("trades", conn, if_exists="replace", index=False)

    results_df = pd.DataFrame(results_rows)
    if not results_df.empty:
        results_df.to_sql("backtest_results", conn, if_exists="replace", index=False)

# ============
# Entrypoint CLI
# ============

def main() -> None:
    parser = argparse.ArgumentParser(description="Valutatore generico con strategie plug‑in")
    parser.add_argument("--db", dest="db_path", default=DB_PATH, help="Percorso al DB SQLite")
    parser.add_argument("--window", type=int, default=WINDOW, help="Finestra rolling per mean/std (default 100)")
    parser.add_argument("--initial", dest="initial_budget", type=float, default=INITIAL_BUDGET, help="Budget iniziale")
    parser.add_argument("--commission", dest="commission", type=float, default=COMMISSION, help="Commissione per operazione")
    parser.add_argument("--buy", dest="buy_amount", type=float, default=DEFAULT_BUY_AMOUNT, help="Ammontare per BUY (se la strategia lo usa)")
    parser.add_argument(
        "--tp", dest="take_profits", nargs="*", type=float, default=DEFAULT_TAKE_PROFITS,
        help="Soglie TP per MAUndervalue (es.: --tp 0.01 0.03 0.05)",
    )

    args = parser.parse_args()

    conn = sqlite3.connect(args.db_path)
    try:
        print("Carico prezzi…")
        prices = load_prices(conn)
        if prices.empty:
            print("Nessun dato trovato in 'dato'/'titolo'.")
            return

        print("Calcolo mean/std rolling…")
        prices = add_rolling_stats(prices, window=args.window)
        print("Salvo rolling_stats_100 su SQLite…")
        persist_rolling_stats(conn, prices)

        # Costruisci le strategie da eseguire (qui: MAUndervalueTakeProfit per ciascun TP)
        strategies: List[Strategy] = [
            MAUndervalueTakeProfit(buy_amount=args.buy_amount, take_profit=tp) for tp in args.take_profits
        ]

        backtester = Backtester(commission=args.commission, initial_budget=args.initial_budget)

        results_rows: List[Dict] = []
        trades_dfs: List[pd.DataFrame] = []

        for strat in strategies:
            print(f"Eseguo strategia: {strat.name}")
            trades_df, equity_df, final_budget, ratio = backtester.run(prices, strat)
            trades_dfs.append(trades_df)

            # Riepilogo run (nota: num_buys/num_sells basati su presenza di data_sell)
            num_buys = int((trades_df["data_sell"].isna()).sum()) if ("data_sell" in trades_df) else 0
            num_sells = int((trades_df["data_sell"].notna()).sum()) if ("data_sell" in trades_df) else 0
            commissions_paid = (
                float(trades_df[["commission_buy", "commission_sell"]].fillna(0).sum().sum())
                if not trades_df.empty
                else 0.0
            )

            results_rows.append({
                "strategy": strat.name,
                "initial_budget": round(args.initial_budget, 2),
                "final_budget": round(final_budget, 2),
                "return_ratio": round(ratio, 6),
                "num_buys": num_buys,
                "num_sells": num_sells,
                "commissions_paid": round(commissions_paid, 2),
            })

        print("Salvo trades e risultati su SQLite…")
        persist_trades_and_results(conn, trades_dfs, results_rows)

        print("\n=== RISULTATI BACKTEST ===")
        for r in results_rows:
            print(
                f"{r['strategy']:<24} | Final: €{r['final_budget']:.2f} | "
                f"Ratio: {r['return_ratio']:.4f} | Buys: {r['num_buys']} | Sells: {r['num_sells']} | "
                f"Commissions: €{r['commissions_paid']:.2f}"
            )
        print("\nTabelle scritte/aggiornate: rolling_stats_100, trades, backtest_results")

    finally:
        conn.commit()
        conn.close()


if __name__ == "__main__":
    main()
