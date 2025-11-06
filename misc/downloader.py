import pandas as pd
import yfinance as yf
import requests
import os
import time

def get_nasdaq_tickers():
    url = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
    response = requests.get(url)
    lines = response.text.splitlines()
    data = [line.split("|") for line in lines[1:-1]]
    df = pd.DataFrame(data, columns=lines[0].split("|"))
    return df["Symbol"].tolist()
def remove_second_row(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # Rimuovi la seconda riga (indice 1)
        if len(lines) > 1:
            del lines[1]

        # Sovrascrivi il file senza la seconda riga
        with open(file_path, "w", encoding="utf-8") as f:
            f.writelines(lines)

    except Exception as e:
        print(f"Errore rimuovendo seconda riga da {file_path}: {e}")

def download_data_for_ticker(ticker, folder, error_log):
    try:
        data = yf.download(ticker, period="max", interval="1d", progress=False)
        if not data.empty:
            data.reset_index(inplace=True)  # Porta 'Date' come colonna

            # Rinomina colonne
            data.rename(columns={
                "Date": "data",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume"
            }, inplace=True)

            # Crea colonna 'Titolo' e seleziona solo le colonne desiderate
            data.insert(0, "Titolo", ticker)
            final_columns = ["Titolo", "data", "open", "high", "low", "close", "volume"]
            data = data[final_columns]

            # Salva senza indice e senza riga extra
            file_path = os.path.join(folder, f"{ticker}.csv")
            data.to_csv(file_path, index=False)

            remove_second_row(file_path)
            print(f"✓ Salvato {ticker}")
        else:
            print(f"✗ Nessun dato per {ticker}")
            error_log.append((ticker, "Nessun dato"))
    except Exception as e:
        print(f"Errore per {ticker}: {e}")
        error_log.append((ticker, str(e)))



if __name__ == "__main__":
    output_folder = "single_stocks/nasdaq_data"
    os.makedirs(output_folder, exist_ok=True)

    print("Scarico lista dei titoli NASDAQ...")
    tickers = get_nasdaq_tickers()
    print(f"{len(tickers)} titoli trovati.")

    error_log = []

    for i, ticker in enumerate(tickers):
        print(f"[{i+1}/{len(tickers)}] Elaboro {ticker}...")
        download_data_for_ticker(ticker, output_folder, error_log)
        time.sleep(1)

   
